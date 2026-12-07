"""Stream-quantize a BF16 Inkling-2-Mini checkpoint (e.g. models/ink-2-ablit) into an `inkling2-packed-v1` directory
that runs on a single 20 GB RTX A4500 GPU using e-means trellis codes (`ht2`/`ht3`/`rtr*`), Lloyd-Max (`lm6`/`lm8`),
and NVFP4.

Usage:
    # Fast delta mode (re-quantizes only tensors changed vs the base packed model; ~2 min on 1x A4500):
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python quantize_inkling.py \\
        --src models/ink-2-ablit \\
        --base models/Inkling-2-Mini-LookAtMyQuant-11.2GB \\
        --dst models/ink-2-ablit-LookAtMyQuant-11.2GB

    # Full from-scratch mode (re-quantizes every linear, expert, embed, and lm_head):
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python quantize_inkling.py \\
        --src models/ink-2-ablit \\
        --base models/Inkling-2-Mini-LookAtMyQuant-11.2GB \\
        --dst models/ink-2-ablit-LookAtMyQuant-11.2GB --full
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from opgraph.viterbi_cuda import pack_trellis_states, viterbi_cuda
from runtime_cuda.format_metadata import E2M1, FMT_PARAMS, NVFP4_FID, e4m3_table_np
from runtime_cuda.inkling.formats import ID_TO_FMT, rht_in
from runtime_cuda.inkling.schema import validate_packed_dir

FMT_TO_ID = {v: k for k, v in ID_TO_FMT.items()}

# Mapping from HF packed linear name -> raw Inkling-2-Mini BF16 safetensors suffix
LINEAR_TO_RAW = {
    "self_attn.q_proj.linear": "attn.wq_du.weight",
    "self_attn.k_proj.linear": "attn.wk_dv.weight",
    "self_attn.v_proj.linear": "attn.wv_dv.weight",
    "self_attn.o_proj.linear": "attn.wo_ud.weight",
    "self_attn.o_proj.gate_proj": "attn.gate_attn.weight",
    "self_attn.relative_position_bias.linear": "attn.wr_du.weight",
}


class ShardedSafetensors:
    """Memory-frugal streaming reader for sharded BF16 safetensors (keeps < 2 GB RAM)."""

    def __init__(self, src_dir: Path):
        self.src_dir = src_dir
        idx_path = src_dir / "model.safetensors.index.json"
        if idx_path.exists():
            self.wmap: dict[str, str] = json.loads(idx_path.read_text())["weight_map"]
        else:
            single = src_dir / "model.safetensors"
            with safe_open(single, framework="pt", device="cpu") as f:
                self.wmap = {k: single.name for k in f.keys()}

    def get(self, key: str, device: torch.device) -> torch.Tensor:
        shard = self.src_dir / self.wmap[key]
        with safe_open(shard, framework="pt", device="cpu") as f:
            return f.get_tensor(key).to(device=device, dtype=torch.float32)

    def get_slice(self, key: str, idx: slice | int, device: torch.device) -> torch.Tensor:
        shard = self.src_dir / self.wmap[key]
        with safe_open(shard, framework="pt", device="cpu") as f:
            return f.get_slice(key)[idx].to(device=device, dtype=torch.float32)


@torch.no_grad()
def quantize_trellis(
    W: torch.Tensor,
    fmt: str,
    lut: torch.Tensor,
    signs_in: torch.Tensor,
    signs_out: torch.Tensor | None = None,
    chunk: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize `[m, n]` float32 matrix to e-means trellis (`rtr1..4`, `ht2`, `ht3`). Returns `(codes_u32, scales_f16)`."""
    k, g, K, hm = FMT_PARAMS[fmt]
    m, n = W.shape
    dev = W.device
    W_rot = rht_in(W, signs_in)
    if signs_out is not None:
        W_rot = rht_in(W_rot.T, signs_out).T
    rms = W_rot.pow(2).mean(dim=-1).sqrt().clamp(min=1e-8)
    X = W_rot / rms[:, None]
    start0 = torch.zeros(m, dtype=torch.long, device=dev)
    states = viterbi_cuda(X, lut, 12, k, g=g, hash_mult=hm, start=start0, chunk=chunk)
    # Optimal least-squares row scale refinement in float32
    logk = K.bit_length() - 1
    if hm:
        idx = ((states.to(torch.int64) * hm) & 0xFFFFFFFF) >> (32 - logk)
    else:
        idx = states
    Q = lut[idx].float().reshape(m, n)
    s_opt = (W_rot * Q).sum(dim=-1) / Q.pow(2).sum(dim=-1).clamp(min=1e-12)
    codes = pack_trellis_states(states, k, g)
    return codes.cpu().numpy(), s_opt.to(torch.float16).cpu().numpy()


@torch.no_grad()
def quantize_lm(
    W: torch.Tensor,
    k: int,
    levels: torch.Tensor,
    signs_in: torch.Tensor,
    signs_out: torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize `[m, n]` float32 matrix to Lloyd-Max (`lm6` or `lm8`). Returns `(codes_u8_flat, scales_f16)`."""
    m, n = W.shape
    W_rot = rht_in(W, signs_in)
    if signs_out is not None:
        W_rot = rht_in(W_rot.T, signs_out).T
    rms = W_rot.pow(2).mean(dim=-1).sqrt().clamp(min=1e-8)
    X = W_rot / rms[:, None]
    lev = levels.to(W.device, torch.float32)
    mids = 0.5 * (lev[:-1] + lev[1:])
    idx = torch.bucketize(X.contiguous(), mids)  # [m, n] in [0, 2^k - 1]
    Q = lev[idx]
    s_opt = (W_rot * Q).sum(dim=-1) / Q.pow(2).sum(dim=-1).clamp(min=1e-12)
    if k == 8:
        codes = idx.to(torch.uint8).reshape(-1).cpu().numpy()
    elif k == 6:
        # Pack groups of 4 x 6-bit indices -> 3 bytes LSB-first (matches dequant_lm_f32 / decode_lm)
        g4 = idx.reshape(-1, 4).to(torch.int32)
        b0 = (g4[:, 0] | ((g4[:, 1] & 0x3) << 6)) & 0xFF
        b1 = ((g4[:, 1] >> 2) | ((g4[:, 2] & 0xF) << 4)) & 0xFF
        b2 = ((g4[:, 2] >> 4) | (g4[:, 3] << 2)) & 0xFF
        codes = torch.stack((b0, b1, b2), dim=-1).to(torch.uint8).reshape(-1).cpu().numpy()
    else:
        raise ValueError(f"Unsupported LM bit-width: {k}")
    return codes, s_opt.to(torch.float16).cpu().numpy()


@torch.no_grad()
def quantize_nvfp4(W: torch.Tensor, e2m1_dev: torch.Tensor, e4m3_dev: torch.Tensor) -> tuple[np.ndarray, np.ndarray, float]:
    """Quantize unrotated `[m, n]` float32 matrix to NVFP4. Returns `(codes_u8 [m, n/2], bscales_u8 [m, n/16], outer_f32)`."""
    m, n = W.shape
    amax = float(W.abs().max().item())
    outer = float(np.float32(amax / (6.0 * 448.0))) if amax > 0 else 1.0
    Ws = (W / outer).reshape(m, n // 16, 16)
    # Block scale: amax / 6 snapped to nearest positive E4M3 entry (indices 1..126 are positive; 0 is 0, >=128 negative)
    pos_e4m3 = e4m3_dev[1:127]  # strictly positive monotonic values (2^-9 .. 448)
    bs_raw = Ws.abs().amax(dim=-1) / 6.0
    mids_e4 = 0.5 * (pos_e4m3[:-1] + pos_e4m3[1:])
    bs_idx = torch.bucketize(bs_raw.contiguous(), mids_e4) + 1  # [m, n/16] in [1, 126]
    bs_val = e4m3_dev[bs_idx]
    Wn = Ws / bs_val.unsqueeze(-1)
    # Snap magnitude to nearest positive E2M1 (0..7) and set sign bit (bit 3) for negatives
    pos_e2 = e2m1_dev[:8]  # [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    mids_e2 = 0.5 * (pos_e2[:-1] + pos_e2[1:])
    mag = torch.bucketize(Wn.abs().contiguous(), mids_e2)  # 0..7
    sign = (Wn < 0).to(torch.long) & (mag > 0).to(torch.long)
    nib = (mag | (sign << 3)).reshape(m, n // 2, 2).to(torch.uint8)
    codes = (nib[:, :, 0] | (nib[:, :, 1] << 4)).cpu().numpy()
    return codes, bs_idx.to(torch.uint8).cpu().numpy(), outer


def quantize_buckets(
    W_cpu: torch.Tensor,
    base_npz: np.lib.npyio.NpzFile,
    meta: list[dict],
    luts: dict[str, torch.Tensor],
    device: torch.device,
    label: str,
) -> dict[str, np.ndarray]:
    """Quantize a vocab-bucketed matrix (`embed` or `lm_head`) preserving base bucket ordering and signs."""
    order = np.asarray(base_npz["order"], dtype=np.int32)
    out: dict[str, np.ndarray] = {"order": order}
    row_off = 0
    for bm in meta:
        kb, n_rows, fmt = bm["kb"], int(bm["rows"]), bm["opt"]
        signs_in = torch.from_numpy(np.asarray(base_npz[f"b{kb}_signs_in"]).astype(np.float32)).to(device)
        out[f"b{kb}_signs_in"] = np.asarray(base_npz[f"b{kb}_signs_in"])
        idx_rows = torch.from_numpy(order[row_off : row_off + n_rows].astype(np.int64))
        row_off += n_rows
        if fmt.startswith("lm"):
            levels = np.asarray(base_npz[f"b{kb}_levels"], dtype=np.float32)
            out[f"b{kb}_levels"] = levels
            lev_dev = torch.from_numpy(levels).to(device)
            k = int(bm["k"])
            codes_parts, scales_parts = [], []
            for s in range(0, n_rows, 16384):
                e = min(n_rows, s + 16384)
                Wb = W_cpu[idx_rows[s:e]].to(device=device, dtype=torch.float32)
                c, sc = quantize_lm(Wb, k, lev_dev, signs_in)
                codes_parts.append(c)
                scales_parts.append(sc)
            out[f"b{kb}_codes"] = np.concatenate(codes_parts, axis=0)
            out[f"b{kb}_scales"] = np.concatenate(scales_parts, axis=0)
        else:
            codes_parts, scales_parts = [], []
            for s in range(0, n_rows, 8192):
                e = min(n_rows, s + 8192)
                Wb = W_cpu[idx_rows[s:e]].to(device=device, dtype=torch.float32)
                c, sc = quantize_trellis(Wb, fmt, luts[fmt], signs_in, chunk=4096)
                codes_parts.append(c)
                scales_parts.append(sc)
            out[f"b{kb}_codes"] = np.concatenate(codes_parts, axis=0)
            out[f"b{kb}_scales"] = np.concatenate(scales_parts, axis=0)
        print(f"  [{label}] bucket {kb} ({fmt}, {n_rows} rows) done", flush=True)
    return out


def quantize_layer(
    layer_idx: int,
    reader: ShardedSafetensors,
    base_dir: Path,
    dst_dir: Path,
    luts: dict[str, torch.Tensor],
    e2m1_dev: torch.Tensor,
    e4m3_dev: torch.Tensor,
    device: torch.device,
    full: bool,
) -> None:
    meta_path = base_dir / f"layer_{layer_idx:02d}_meta.json"
    npz_path = base_dir / f"layer_{layer_idx:02d}_packed.npz"
    meta = json.loads(meta_path.read_text())
    base = np.load(npz_path)
    out = {k: np.asarray(base[k]) for k in base.files}

    # 1. Attention linears: delta mode re-quantizes o_proj (only linear changed by abliteration); --full does all 6
    lin_names = list(meta["linears"].keys()) if full else ["self_attn.o_proj.linear"]
    for lname in lin_names:
        lm = meta["linears"][lname]
        safe, fmt, out_rot = lm["safe"], lm["fmt"], bool(lm.get("out_rot", False))
        raw_key = f"model.llm.layers.{layer_idx}.{LINEAR_TO_RAW[lname]}"
        W = reader.get(raw_key, device)
        signs_in = torch.from_numpy(out[f"lin_{safe}_signs_in"].astype(np.float32)).to(device)
        signs_out = torch.from_numpy(out[f"lin_{safe}_signs_out"].astype(np.float32)).to(device) if out_rot else None
        if fmt.startswith("lm"):
            lev = torch.from_numpy(out[f"lin_{safe}_levels"].astype(np.float32)).to(device)
            c, sc = quantize_lm(W, int(fmt[2:]), lev, signs_in, signs_out)
        else:
            c, sc = quantize_trellis(W, fmt, luts[fmt], signs_in, signs_out)
        out[f"lin_{safe}_codes"] = c
        out[f"lin_{safe}_scales"] = sc

    # 2. MoE experts: delta mode re-quantizes dn (w2_weight); --full also re-quantizes gu (w13_weight)
    sides = [("dn", "mlp.experts.w2_weight")]
    if full:
        sides.insert(0, ("gu", "mlp.experts.w13_weight"))
    for side, raw_suf in sides:
        emap = out[f"{side}_map"]  # [E, 2] -> (fid, local_idx)
        signs_in = torch.from_numpy(out[f"{side}_signs_in"].astype(np.float32)).to(device)
        raw_key = f"model.llm.layers.{layer_idx}.{raw_suf}"
        E = emap.shape[0]
        # Stream per-expert slices directly from safetensors to keep host RAM tiny
        shard = reader.src_dir / reader.wmap[raw_key]
        with safe_open(shard, framework="pt", device="cpu") as f:
            sl = f.get_slice(raw_key)
            for eid in range(E):
                fid, loc = int(emap[eid, 0]), int(emap[eid, 1])
                W = sl[eid].to(device=device, dtype=torch.float32)
                if side == "gu":
                    # Raw w13_weight interleaves gate/up rows vs HF chunk(2) layout: de-interleave to [gate; up]
                    rows, cols = W.shape
                    W = W.reshape(rows // 2, 2, cols).transpose(0, 1).reshape(rows, cols).contiguous()
                if fid == NVFP4_FID:
                    c, bs, outer = quantize_nvfp4(W, e2m1_dev, e4m3_dev)
                    out[f"{side}_nvfp4_codes"][loc] = c
                    out[f"{side}_nvfp4_scales"][loc] = bs
                    out[f"{side}_nvfp4_outer"][loc] = outer
                else:
                    fmt = ID_TO_FMT[fid]
                    c, sc = quantize_trellis(W, fmt, luts[fmt], signs_in)
                    out[f"{side}_{fmt}_codes"][loc] = c
                    out[f"{side}_{fmt}_scales"][loc] = sc

    shutil.copy2(meta_path, dst_dir / meta_path.name)
    np.savez(dst_dir / npz_path.name, **out)


def main():
    ap = argparse.ArgumentParser(description="Quantize BF16 Inkling-2-Mini to inkling2-packed-v1 for a single RTX A4500.")
    ap.add_argument("--src", type=Path, required=True, help="Source BF16 Inkling-2-Mini directory (e.g. models/ink-2-ablit)")
    ap.add_argument("--base", type=Path, required=True, help="Base packed Inkling-2-Mini dir for allocation plan & luts")
    ap.add_argument("--dst", type=Path, required=True, help="Destination packed directory")
    ap.add_argument("--full", action="store_true", help="Re-quantize all matrices (default: delta mode for abliterated weights)")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t_start = time.perf_counter()
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    args.dst.mkdir(parents=True, exist_ok=True)

    # 1. Copy static metadata, tokenizer, chat template, normalized config.json, luts.npz, steering.safetensors
    copy_files = [
        "config.json", "generation_config.json", "luts.npz", "manifest.json",
        "steering.safetensors", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "chat_template.jinja", "embed_meta.json", "head_meta.json",
    ]
    for fname in copy_files:
        src_f = args.base / fname
        if src_f.exists():
            shutil.copy2(src_f, args.dst / fname)
    # Preserve max_position_embeddings from source config when the base packed config omits it
    dst_cfg_p, src_cfg_p = args.dst / "config.json", args.src / "config.json"
    if dst_cfg_p.exists() and src_cfg_p.exists():
        dst_cfg = json.loads(dst_cfg_p.read_text())
        src_cfg = json.loads(src_cfg_p.read_text())
        dst_tc = dst_cfg.get("text_config", dst_cfg)
        src_tc = src_cfg.get("text_config", src_cfg)
        if not dst_tc.get("max_position_embeddings") and src_tc.get("max_position_embeddings"):
            dst_tc["max_position_embeddings"] = int(src_tc["max_position_embeddings"])
            dst_cfg_p.write_text(json.dumps(dst_cfg, indent=2) + "\n")

    luts_np = np.load(args.base / "luts.npz")
    luts = {k: torch.from_numpy(luts_np[k]).to(dev) for k in luts_np.files if k in FMT_PARAMS}
    e2m1_dev = torch.tensor(E2M1, dtype=torch.float32, device=dev)
    e4m3_dev = torch.tensor(e4m3_table_np(), dtype=torch.float32, device=dev)
    reader = ShardedSafetensors(args.src)

    # 2. Quantize embed_packed.npz and head_packed.npz (stream one tensor at a time on CPU -> GPU chunks)
    print("Quantizing embed_packed.npz...", flush=True)
    with safe_open(args.src / reader.wmap["model.llm.embed.weight"], framework="pt", device="cpu") as f:
        W_emb = f.get_tensor("model.llm.embed.weight")
    emb_out = quantize_buckets(
        W_emb, np.load(args.base / "embed_packed.npz"),
        json.loads((args.base / "embed_meta.json").read_text()), luts, dev, "embed",
    )
    np.savez(args.dst / "embed_packed.npz", **emb_out)
    del W_emb, emb_out

    print("Quantizing head_packed.npz...", flush=True)
    with safe_open(args.src / reader.wmap["model.llm.unembed.weight"], framework="pt", device="cpu") as f:
        W_head = f.get_tensor("model.llm.unembed.weight")
    head_out = quantize_buckets(
        W_head, np.load(args.base / "head_packed.npz"),
        json.loads((args.base / "head_meta.json").read_text()), luts, dev, "lm_head",
    )
    np.savez(args.dst / "head_packed.npz", **head_out)
    del W_head, head_out

    # 3. Quantize all 24 layers
    mode_str = "FULL" if args.full else "DELTA (o_proj + dn)"
    print(f"Quantizing 24 layers ({mode_str}) on {dev}...", flush=True)
    for i in range(24):
        t0 = time.perf_counter()
        quantize_layer(i, reader, args.base, args.dst, luts, e2m1_dev, e4m3_dev, dev, args.full)
        print(f"  layer {i:02d}/23 done ({time.perf_counter() - t0:.2f}s)", flush=True)

    # 4. Validate packed schema
    summary = validate_packed_dir(args.dst, deep=True)
    dt = time.perf_counter() - t_start
    print(f"\nDONE in {dt:.1f}s! Validated {args.dst} -> {summary}", flush=True)


if __name__ == "__main__":
    main()
