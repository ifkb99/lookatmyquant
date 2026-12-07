"""End-to-end parity tests for LookAtMyQuant Qwen4-35B-A3B runtimes (`runtime_cuda.qwen4` & `runtime_mlx.qwen4`).

Builds a miniature self-contained 4-layer `qwen4-packed-1` checkpoint (3 Gated DeltaNet layers with
Layer-1 PLE n-gram lookup + 1 Full Attention layer with QSA Indexer, 4-stream Hyper-Connections,
8 routed experts + shared expert, bucketed embed & lm_head, rank-4 LoRA residuals, RAM+Flash split
`qwen4-packed-1-split` with 4096B-aligned `layer_XX_cold.bin` + mode-switched routers, and 4-bit
`nvfp4r` speculative drafter), and verifies:
  1. Single-pass prefill vs step-by-step cached autoregressive decode parity
     (GDN recurrent state + conv1d, FullAttn KV + QSA indexer groups/tail, PLE n-gram history + dilated conv)
  2. Exact equivalence between whole-RAM (`qwen4-packed-1`) and RAM+Flash split (`qwen4-packed-1-split`)
     across router mode switching (`stock` vs `sweetspot`)
  3. Exact greedy output parity between plain autoregressive decode and speculative drafting
  4. Cross-engine parity between PyTorch (`runtime_cuda.qwen4`) and Apple Silicon MLX (`runtime_mlx.qwen4`)
  5. Bit-exact parity across serial pread, parallel pread, and hot-bucket RAM pinning in `PLETableReader`
  6. Zero-replay O(1) speculative verify rollback (`rollback_verify`) for `n_keep` in 1..3
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file as st_load_pt, save_file as st_save_pt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime_cuda.qwen4.codec import ID_TO_FMT

FMT_TO_ID = {v: k for k, v in ID_TO_FMT.items()}
PLE_BLOCK_ROWS = 4096


def _signs_from_seed(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    return np.where(rng.random(n) < 0.5, np.int8(-1), np.int8(1))


def _pack_signs(signs: np.ndarray) -> np.ndarray:
    s = np.asarray(signs)
    assert s.shape[-1] % 8 == 0, s.shape
    return np.packbits((s > 0).astype(np.uint8), axis=-1, bitorder="little")


def _pack_lm_codes(q: np.ndarray, bits: int) -> np.ndarray:
    orig_shape = q.shape[:-1]
    n = q.shape[-1]
    u = np.asarray(q, dtype=np.uint32)
    if bits == 8:
        return u.astype(np.uint8)
    if bits == 4:
        assert n % 2 == 0, n
        g = u.reshape(*orig_shape, n // 2, 2)
        return (g[..., 0] | (g[..., 1] << 4)).astype(np.uint8)
    if bits == 6:
        assert n % 4 == 0, n
        g = u.reshape(*orig_shape, n // 4, 4)
        v = g[..., 0] | (g[..., 1] << 6) | (g[..., 2] << 12) | (g[..., 3] << 18)
        out = np.stack([v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF], axis=-1)
        return out.reshape(*orig_shape, (3 * n) // 4).astype(np.uint8)
    if bits == 5:
        assert (n * 5) % 32 == 0, n
        n_words = (n * 5) // 32
        flat = u.reshape(-1, n)
        out = np.zeros((flat.shape[0], n_words), dtype=np.uint32)
        for j in range(n):
            bp = j * 5
            wi, off = bp >> 5, bp & 31
            out[:, wi] |= (flat[:, j] & 31) << off
            if off > 27:
                out[:, wi + 1] |= (flat[:, j] & 31) >> (32 - off)
        return out.view(np.int32).reshape(*orig_shape, n_words)
    raise ValueError(f"Unsupported lm bits: {bits}")


def _pack_ple_index(bucket_ids: np.ndarray, n_buckets: int) -> tuple[np.ndarray, np.ndarray]:
    b = np.asarray(bucket_ids, dtype=np.uint8)
    n = len(b)
    n_blk = (n + PLE_BLOCK_ROWS - 1) // PLE_BLOCK_ROWS
    prefix = np.zeros((n_blk, n_buckets), dtype=np.uint32)
    running = np.zeros(n_buckets, dtype=np.uint64)
    for bi in range(n_blk):
        prefix[bi] = running.astype(np.uint32)
        chunk = b[bi * PLE_BLOCK_ROWS : min(n, (bi + 1) * PLE_BLOCK_ROWS)]
        running += np.bincount(chunk, minlength=n_buckets).astype(np.uint64)
    return b, prefix


def _ple_row_nbytes(fmt: str, dim: int) -> int:
    if fmt == "fp16":
        return dim * 2
    if fmt == "mean":
        return 0
    if fmt == "lm6":
        return (3 * dim) // 4 + 2
    if fmt == "lm4":
        return dim // 2 + 2
    if fmt == "lm5":
        return (5 * dim) // 8 + 2
    if fmt == "lm8":
        return dim + 2
    if fmt.startswith("rtr"):
        k = int(fmt[-1])
        return (dim * k) // 8 + 2
    raise ValueError(fmt)


def _make_mini_qwen4_fixture(
    base_dir: Path, *,
    expert_formats: tuple[str, ...] = ("rtr3", "rtr2", "rtr4", "lm6", "lm5", "lm4", "lm8", "nvfp4r"),
) -> tuple[Path, Path, Path]:
    """Create tiny valid `qwen4-packed-1`, `qwen4-packed-1-split`, and `qwen4-drafter-nvfp4r-1` dirs."""
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)

    whole_dir = base_dir / "qwen4_whole"
    split_dir = base_dir / "qwen4_split"
    drafter_dir = base_dir / "qwen4_drafter"
    whole_dir.mkdir(parents=True)
    split_dir.mkdir(parents=True)
    drafter_dir.mkdir(parents=True)

    V = 256
    H = 64
    HC = 4
    HC_LR = 32
    N_LAYERS = 4
    E = 8
    TOP_K = 2
    I_MOE = 32
    I_SH = 32
    LIN_KH, LIN_VH, LIN_DK, LIN_DV = 2, 4, 32, 32
    FA_QH, FA_KVH, FA_HD = 4, 2, 64
    IDX_NH, IDX_KVH, IDX_HD = 2, 1, 32
    PLE_HEADS_PER_NG = 2
    PLE_DIM = 32
    PLE_EMBED_DIM = 4 * PLE_DIM
    PLE_NROWS = 512

    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "vocab_size": V,
            "hidden_size": H,
            "num_hidden_layers": N_LAYERS,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "hc_count": HC,
            "hc_lowrank": HC_LR,
            "num_attention_heads": FA_QH,
            "num_key_value_heads": FA_KVH,
            "head_dim": FA_HD,
            "partial_rotary_factor": 0.5,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-6,
            "linear_num_key_heads": LIN_KH,
            "linear_num_value_heads": LIN_VH,
            "linear_key_head_dim": LIN_DK,
            "linear_value_head_dim": LIN_DV,
            "linear_conv_kernel_dim": 4,
            "output_gate_type": "sigmoid",
            "indexer_n_heads": IDX_NH,
            "indexer_kv_heads": IDX_KVH,
            "indexer_head_dim": IDX_HD,
            "indexer_budget": 8,
            "indexer_compress_ratio": 4,
            "num_experts": E,
            "num_experts_per_tok": TOP_K,
            "moe_intermediate_size": I_MOE,
            "shared_expert_intermediate_size": I_SH,
            "ple_layer_ids": [2],
            "ngram_size": 3,
            "heads_per_ngram": PLE_HEADS_PER_NG,
            "ple_embed_dim": PLE_EMBED_DIM,
            "ple_conv_kernel_size": 4,
            "eos_token_id": 248,
            "max_position_embeddings": 1024,
        },
    }
    (whole_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    (split_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    luts: dict[str, torch.Tensor] = {}
    for k in (1, 2, 3, 4):
        luts[f"rtr{k}"] = torch.linspace(-1.5, 1.5, 1 << 12, dtype=torch.float32)
    for k in (4, 5, 6, 8):
        luts[f"lm{k}"] = torch.linspace(-1.5, 1.5, 1 << k, dtype=torch.float32)
    st_save_pt(luts, str(whole_dir / "luts.safetensors"))
    st_save_pt(luts, str(split_dir / "luts.safetensors"))

    def _quant_pack(m: int, n: int, fmt: str, seed: int, in_seed: int, out_rot: bool = False) -> dict[str, torch.Tensor]:
        r = np.random.default_rng(seed)
        if fmt == "fp16":
            return {"dense": torch.from_numpy((r.standard_normal((m, n)) * 0.04).astype(np.float32)).to(torch.bfloat16)}
        if fmt == "nvfp4r":
            codes = r.integers(0, 256, size=(m, n // 2), dtype=np.uint8)
            bscales = r.integers(48, 64, size=(m, n // 16), dtype=np.uint8)
            outer = np.array([0.015], dtype=np.float32)
            s_blk = _signs_from_seed(16, seed)
            return {
                "codes": torch.from_numpy(codes),
                "block_scales": torch.from_numpy(bscales),
                "outer": torch.from_numpy(outer),
                "s_blk": torch.from_numpy(s_blk),
            }
        if fmt.startswith("rtr"):
            b = int(fmt[-1])
            n_words = (n * b) // 32
            codes = r.integers(0, 1 << 32, size=(m, n_words), dtype=np.uint32).view(np.int32)
            scales = (0.02 + 0.02 * r.random(m)).astype(np.float16)
            pd: dict[str, torch.Tensor] = {
                "codes": torch.from_numpy(np.ascontiguousarray(codes)),
                "scales": torch.from_numpy(scales),
                "s_in": torch.from_numpy(_signs_from_seed(n, in_seed)),
            }
            if out_rot:
                pd["s_out"] = torch.from_numpy(_signs_from_seed(m, seed))
            return pd
        if fmt.startswith("lm"):
            b = int(fmt[2:])
            q = r.integers(0, 1 << b, size=(m, n), dtype=np.uint32)
            codes = _pack_lm_codes(q, b)
            scales = (0.02 + 0.02 * r.random(m)).astype(np.float16)
            pd = {
                "codes": torch.from_numpy(np.ascontiguousarray(codes)),
                "scales": torch.from_numpy(scales),
                "s_in": torch.from_numpy(_signs_from_seed(n, in_seed)),
            }
            if out_rot:
                pd["s_out"] = torch.from_numpy(_signs_from_seed(m, seed))
            return pd
        raise ValueError(fmt)

    for stem, bfmts in (("embed", ("fp16", "lm8", "rtr3")), ("head", ("fp16", "lm6", "rtr2"))):
        bsizes = (32, 96, 128)
        perm = torch.randperm(V)
        r2b = np.zeros(V, dtype=np.uint8)
        r2l = np.zeros(V, dtype=np.int32)
        tdict: dict[str, torch.Tensor] = {}
        bmeta = []
        lo = 0
        for kb, (sz, fm) in enumerate(zip(bsizes, bfmts)):
            rows = perm[lo : lo + sz]
            lo += sz
            r2b[rows.numpy()] = kb
            r2l[rows.numpy()] = np.arange(sz, dtype=np.int32)
            tdict[f"b{kb}.rows"] = rows.to(torch.int32)
            pd = _quant_pack(sz, H, fm, seed=700 + kb, in_seed=700 + kb, out_rot=False)
            for k, v in pd.items():
                tdict[f"b{kb}.{k}"] = v
            bmeta.append({"bucket": kb, "fmt": fm, "rows": sz})
        tdict["row_to_bucket"] = torch.from_numpy(r2b)
        tdict["row_to_local"] = torch.from_numpy(r2l)
        st_save_pt(tdict, str(whole_dir / f"{stem}_packed.safetensors"))
        st_save_pt(tdict, str(split_dir / f"{stem}_packed.safetensors"))
        meta = {"shape": [V, H], "buckets": bmeta}
        (whole_dir / f"{stem}_meta.json").write_text(json.dumps(meta, indent=2))
        (split_dir / f"{stem}_meta.json").write_text(json.dumps(meta, indent=2))

    # PLE n-gram table (512 x 32 across 4 buckets: fp16, lm6, rtr2, mean)
    ple_fmts = ("fp16", "lm6", "rtr2", "mean")
    ple_sizes = (64, 128, 192, 128)
    ple_perm = rng.permutation(PLE_NROWS)
    ple_bids = np.empty(PLE_NROWS, dtype=np.uint8)
    lo = 0
    for kb, sz in enumerate(ple_sizes):
        ple_bids[ple_perm[lo : lo + sz]] = kb
        lo += sz
    b_arr, b_pref = _pack_ple_index(ple_bids, len(ple_fmts))
    for d_out in (whole_dir, split_dir):
        with (d_out / "ple_ngram_index.bin").open("wb") as f:
            f.write(b_arr.tobytes())
            f.write(b_pref.tobytes())

    ple_meta_t: dict[str, torch.Tensor] = {}
    ple_bmeta = []
    byte_off = 0
    with (whole_dir / "ple_ngram.bin").open("wb") as f_bin:
        for kb, (sz, fm) in enumerate(zip(ple_sizes, ple_fmts)):
            rb = _ple_row_nbytes(fm, PLE_DIM)
            ple_bmeta.append({"bucket": kb, "fmt": fm, "rows": sz, "row_bytes": rb, "byte_offset": byte_off})
            if fm == "mean":
                ple_meta_t[f"b{kb}.mean"] = (torch.randn(PLE_DIM) * 0.03).to(torch.bfloat16)
            elif fm == "fp16":
                w_b = (torch.randn(sz, PLE_DIM) * 0.03).to(torch.bfloat16)
                raw = w_b.contiguous().view(torch.uint8).numpy().tobytes()
                f_bin.write(raw)
                byte_off += len(raw)
            else:
                pd = _quant_pack(sz, PLE_DIM, fm, seed=900 + kb, in_seed=900 + kb, out_rot=False)
                ple_meta_t[f"b{kb}.s_in"] = pd["s_in"]
                c_bytes = np.ascontiguousarray(pd["codes"].numpy()).view(np.uint8).reshape(sz, -1)
                s_bytes = np.ascontiguousarray(pd["scales"].numpy()).view(np.uint8).reshape(sz, 2)
                buf = np.ascontiguousarray(np.concatenate([c_bytes, s_bytes], axis=1)).tobytes()
                f_bin.write(buf)
                byte_off += len(buf)
    shutil.copy2(whole_dir / "ple_ngram.bin", split_dir / "ple_ngram.bin")
    st_save_pt(ple_meta_t, str(whole_dir / "ple_ngram_meta.safetensors"))
    st_save_pt(ple_meta_t, str(split_dir / "ple_ngram_meta.safetensors"))
    ple_meta = {
        "num_rows": PLE_NROWS, "dim": PLE_DIM, "block_rows": PLE_BLOCK_ROWS,
        "n_buckets": len(ple_fmts), "buckets": ple_bmeta, "bin_bytes": byte_off,
    }
    (whole_dir / "ple_ngram_meta.json").write_text(json.dumps(ple_meta, indent=2))
    (split_dir / "ple_ngram_meta.json").write_text(json.dumps(ple_meta, indent=2))

    steering: dict[str, torch.Tensor] = {
        "model.language_model.hyper_connection_mixer.hc_norm.weight": torch.randn(HC * H, dtype=torch.bfloat16) * 0.05,
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": torch.randn(HC_LR, HC * H, dtype=torch.bfloat16) * 0.04,
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": torch.randn(HC * H, HC_LR, dtype=torch.bfloat16) * 0.04,
    }
    split_steering = dict(steering)
    ram_mask = np.zeros((N_LAYERS, E), dtype=bool)
    ram_mask[:, :4] = True
    split_steering["split.ram_mask"] = torch.from_numpy(ram_mask.astype(np.uint8))

    lin_fmts = ["lm8", "lm6", "lm5", "lm4", "rtr4", "rtr3", "rtr2", "nvfp4r"]
    fmt_i = 0

    for li in range(N_LAYERS):
        pref = f"model.language_model.layers.{li}"
        lt: dict[str, torch.Tensor] = {}
        lmeta: dict[str, Any] = {"layer_idx": li, "linears": {}, "experts": {}}

        def _add_lin(sub: str, m: int, n: int, add_lora: bool = False):
            nonlocal fmt_i
            fm = lin_fmts[fmt_i % len(lin_fmts)]
            fmt_i += 1
            pd = _quant_pack(m, n, fm, seed=100 * li + fmt_i, in_seed=100 * li + 7, out_rot=False)
            for k, v in pd.items():
                lt[f"lin.{sub}.{k}"] = v
            info: dict[str, Any] = {"fmt": fm, "shape": [m, n], "out_rot": False}
            if add_lora:
                l_a = (torch.randn(4, n) * 0.02).to(torch.float16)
                l_b = (torch.randn(m, 4) * 0.02).to(torch.float16)
                steering[f"lora.{li}.{sub}.A"] = l_a
                steering[f"lora.{li}.{sub}.B"] = l_b
                split_steering[f"lora.{li}.{sub}.A"] = l_a
                split_steering[f"lora.{li}.{sub}.B"] = l_b
                info["lora_rank"] = 4
            lmeta["linears"][sub] = info

        for hc_nm in ("attn_hyper_connection", "mlp_hyper_connection"):
            steering[f"{pref}.{hc_nm}.hc_norm.weight"] = torch.randn(HC * H, dtype=torch.bfloat16) * 0.05
            steering[f"{pref}.{hc_nm}.block_inject_weight.weight"] = torch.randn(HC, HC * H, dtype=torch.bfloat16) * 0.04
            _add_lin(f"{hc_nm}.input_mix_weight_down", HC_LR, HC * H)
            _add_lin(f"{hc_nm}.input_mix_weight_up", HC * H, HC_LR)

        if li == 1:
            _add_lin("ple.key_proj", HC * H, PLE_EMBED_DIM)
            _add_lin("ple.value_proj", H, PLE_EMBED_DIM)
            steering[f"{pref}.ple.norm_key.weight"] = torch.randn(HC * H, dtype=torch.bfloat16) * 0.05
            steering[f"{pref}.ple.norm_query.weight"] = torch.randn(HC * H, dtype=torch.bfloat16) * 0.05
            steering[f"{pref}.ple.norm_conv.weight"] = torch.randn(HC * H, dtype=torch.bfloat16) * 0.05
            steering[f"{pref}.ple.conv1d.weight"] = torch.randn(HC * H, 1, 4, dtype=torch.bfloat16) * 0.05
            steering[f"{pref}.ple.ple_embedding.layer_multipliers"] = torch.tensor([1000003, 2000003, 3000017], dtype=torch.int64)
            steering[f"{pref}.ple.ple_embedding.ngram_heads_vocab_sizes"] = torch.tensor([127, 127, 127, 127], dtype=torch.int64)
            steering[f"{pref}.ple.ple_embedding.ngram_heads_offsets"] = torch.tensor([0, 128, 256, 384], dtype=torch.int64)

        if li < 3:
            conv_dim = LIN_KH * LIN_DK * 2 + LIN_VH * LIN_DV
            _add_lin("linear_attn.in_proj_qkv", conv_dim, H)
            _add_lin("linear_attn.in_proj_z", LIN_VH * LIN_DV, H, add_lora=True)
            _add_lin("linear_attn.out_proj", H, LIN_VH * LIN_DV, add_lora=True)
            steering[f"{pref}.linear_attn.in_proj_a.weight"] = torch.randn(LIN_VH, H, dtype=torch.bfloat16) * 0.04
            steering[f"{pref}.linear_attn.in_proj_b.weight"] = torch.randn(LIN_VH, H, dtype=torch.bfloat16) * 0.04
            steering[f"{pref}.linear_attn.conv1d.weight"] = torch.randn(conv_dim, 1, 4, dtype=torch.bfloat16) * 0.05
            steering[f"{pref}.linear_attn.A_log"] = torch.randn(LIN_VH, dtype=torch.float32) * 0.2
            steering[f"{pref}.linear_attn.dt_bias"] = torch.ones(LIN_VH, dtype=torch.float32)
            steering[f"{pref}.linear_attn.norm.weight"] = torch.ones(LIN_DV, dtype=torch.bfloat16)
        else:
            _add_lin("self_attn.q_proj", FA_QH * FA_HD * 2, H, add_lora=True)
            _add_lin("self_attn.k_proj", FA_KVH * FA_HD, H)
            _add_lin("self_attn.v_proj", FA_KVH * FA_HD, H)
            _add_lin("self_attn.o_proj", H, FA_QH * FA_HD, add_lora=True)
            steering[f"{pref}.self_attn.q_norm.weight"] = torch.randn(FA_HD, dtype=torch.bfloat16) * 0.05
            steering[f"{pref}.self_attn.k_norm.weight"] = torch.randn(FA_HD, dtype=torch.bfloat16) * 0.05
            steering[f"{pref}.self_attn.indexer.index_qk_proj.weight"] = torch.randn((IDX_NH + IDX_KVH) * IDX_HD, H, dtype=torch.bfloat16) * 0.04
            steering[f"{pref}.self_attn.indexer.q_layernorm.weight"] = torch.randn(IDX_HD, dtype=torch.bfloat16) * 0.05
            steering[f"{pref}.self_attn.indexer.k_layernorm.weight"] = torch.randn(IDX_HD, dtype=torch.bfloat16) * 0.05

        _add_lin("mlp.shared_expert.gate_proj", I_SH, H, add_lora=True)
        _add_lin("mlp.shared_expert.up_proj", I_SH, H)
        _add_lin("mlp.shared_expert.down_proj", H, I_SH)
        steering[f"{pref}.mlp.shared_expert_gate.weight"] = torch.randn(1, H, dtype=torch.bfloat16) * 0.04
        r_stock = torch.randn(E, H, dtype=torch.bfloat16) * 0.05
        r_sweet = r_stock + torch.randn(E, H, dtype=torch.bfloat16) * 0.02
        steering[f"{pref}.mlp.gate.weight"] = r_stock
        for k_s, v_s in steering.items():
            if k_s.startswith(pref):
                split_steering[k_s] = v_s
        split_steering[f"split.routers.stock.layer_{li:02d}"] = r_stock.clone()
        split_steering[f"split.routers.sweetspot.layer_{li:02d}"] = r_sweet.clone()
        split_steering[f"{pref}.mlp.gate.weight"] = r_stock.clone()

        gu_seed_in = 1000 * li + 500
        lt["exp.gu.s_in"] = torch.from_numpy(_signs_from_seed(H, gu_seed_in))
        gu_fmt_arr = np.zeros(E, dtype=np.uint8)
        gu_slot_arr = np.zeros(E, dtype=np.int32)
        dn_fmt_arr = np.zeros(E, dtype=np.uint8)
        dn_slot_arr = np.zeros(E, dtype=np.int32)
        gu_bkts: dict[str, list] = {}
        dn_bkts: dict[str, list] = {}

        for e in range(E):
            gf = expert_formats[e % len(expert_formats)]
            df = expert_formats[(e + 3) % len(expert_formats)]
            gpd = _quant_pack(2 * I_MOE, H, gf, seed=gu_seed_in + 2 * e, in_seed=gu_seed_in, out_rot=(gf != "nvfp4r"))
            dpd = _quant_pack(H, I_MOE, df, seed=gu_seed_in + 2 * e + 1, in_seed=gu_seed_in + 2 * e + 2, out_rot=(df != "nvfp4r"))
            gu_fmt_arr[e] = FMT_TO_ID[gf]
            gu_slot_arr[e] = len(gu_bkts.setdefault(gf, []))
            gu_bkts[gf].append((e, gpd))
            dn_fmt_arr[e] = FMT_TO_ID[df]
            dn_slot_arr[e] = len(dn_bkts.setdefault(df, []))
            dn_bkts[df].append((e, dpd))

        lt["exp.gu.fmt"] = torch.from_numpy(gu_fmt_arr)
        lt["exp.gu.slot"] = torch.from_numpy(gu_slot_arr)
        lt["exp.dn.fmt"] = torch.from_numpy(dn_fmt_arr)
        lt["exp.dn.slot"] = torch.from_numpy(dn_slot_arr)

        gu_meta_f, dn_meta_f = {}, {}
        for fm, items in sorted(gu_bkts.items()):
            lt[f"exp.gu.{fm}.eids"] = torch.tensor([e for e, _ in items], dtype=torch.int32)
            lt[f"exp.gu.{fm}.codes"] = torch.stack([d["codes"] for _, d in items])
            if fm == "nvfp4r":
                lt[f"exp.gu.{fm}.block_scales"] = torch.stack([d["block_scales"] for _, d in items])
                lt[f"exp.gu.{fm}.outer"] = torch.cat([d["outer"] for _, d in items])
                lt[f"exp.gu.{fm}.s_blk"] = torch.stack([d["s_blk"] for _, d in items])
            else:
                lt[f"exp.gu.{fm}.scales"] = torch.stack([d["scales"] for _, d in items])
                lt[f"exp.gu.{fm}.s_out_bits"] = torch.from_numpy(
                    np.ascontiguousarray(_pack_signs(np.stack([d["s_out"].numpy() for _, d in items])))
                )
            gu_meta_f[fm] = {"count": len(items), "out_rot": fm != "nvfp4r"}
        for fm, items in sorted(dn_bkts.items()):
            lt[f"exp.dn.{fm}.eids"] = torch.tensor([e for e, _ in items], dtype=torch.int32)
            lt[f"exp.dn.{fm}.codes"] = torch.stack([d["codes"] for _, d in items])
            if fm == "nvfp4r":
                lt[f"exp.dn.{fm}.block_scales"] = torch.stack([d["block_scales"] for _, d in items])
                lt[f"exp.dn.{fm}.outer"] = torch.cat([d["outer"] for _, d in items])
                lt[f"exp.dn.{fm}.s_blk"] = torch.stack([d["s_blk"] for _, d in items])
            else:
                lt[f"exp.dn.{fm}.scales"] = torch.stack([d["scales"] for _, d in items])
                lt[f"exp.dn.{fm}.s_in_bits"] = torch.from_numpy(
                    np.ascontiguousarray(_pack_signs(np.stack([d["s_in"].numpy() for _, d in items])))
                )
                lt[f"exp.dn.{fm}.s_out_bits"] = torch.from_numpy(
                    np.ascontiguousarray(_pack_signs(np.stack([d["s_out"].numpy() for _, d in items])))
                )
            dn_meta_f[fm] = {"count": len(items), "out_rot": fm != "nvfp4r"}

        lmeta["experts"] = {
            "num_experts": E, "hidden_size": H, "intermediate_size": I_MOE,
            "gu_formats": gu_meta_f, "dn_formats": dn_meta_f,
        }
        st_save_pt({k: v.contiguous() for k, v in lt.items()}, str(whole_dir / f"layer_{li:02d}_packed.safetensors"))
        (whole_dir / f"layer_{li:02d}_meta.json").write_text(json.dumps(lmeta, indent=2))

        hot_t = {k: v for k, v in lt.items() if k.startswith("lin.") or k == "exp.gu.s_in"}
        hot_t["exp.gu.fmt"] = lt["exp.gu.fmt"]
        hot_t["exp.dn.fmt"] = lt["exp.dn.fmt"]
        hot_gu_slot = np.full(E, -1, dtype=np.int32)
        hot_dn_slot = np.full(E, -1, dtype=np.int32)
        hgu_b, hdn_b = {}, {}
        for e in range(4):
            gf, df = ID_TO_FMT[int(gu_fmt_arr[e])], ID_TO_FMT[int(dn_fmt_arr[e])]
            hot_gu_slot[e] = len(hgu_b.setdefault(gf, []))
            hgu_b[gf].append((e, int(gu_slot_arr[e])))
            hot_dn_slot[e] = len(hdn_b.setdefault(df, []))
            hdn_b[df].append((e, int(dn_slot_arr[e])))
        hot_t["exp.gu.hot_slot"] = torch.from_numpy(hot_gu_slot)
        hot_t["exp.dn.hot_slot"] = torch.from_numpy(hot_dn_slot)
        hgu_m, hdn_m = {}, {}
        for pref_s, bkts_s, meta_s in (("exp.gu", hgu_b, hgu_m), ("exp.dn", hdn_b, hdn_m)):
            for fm, pairs in sorted(bkts_s.items()):
                slots = torch.tensor([sl for _, sl in pairs], dtype=torch.long)
                hot_t[f"{pref_s}.{fm}.eids"] = torch.tensor([e for e, _ in pairs], dtype=torch.int32)
                for suf in ("codes", "scales", "s_in_bits", "s_out_bits", "block_scales", "outer", "s_blk"):
                    fk = f"{pref_s}.{fm}.{suf}"
                    if fk in lt:
                        hot_t[fk] = lt[fk][slots].contiguous()
                meta_s[fm] = {"count": len(pairs), "out_rot": fm != "nvfp4r"}
        cold_idx = {}
        off = 0
        with (split_dir / f"layer_{li:02d}_cold.bin").open("wb") as fc:
            for e in range(4, E):
                gf, df = ID_TO_FMT[int(gu_fmt_arr[e])], ID_TO_FMT[int(dn_fmt_arr[e])]
                gs, ds = int(gu_slot_arr[e]), int(dn_slot_arr[e])
                parts_spec, bufs = [], []
                for side, fm, sl in (("gu", gf, gs), ("dn", df, ds)):
                    ks = (
                        ("codes", "block_scales", "outer", "s_blk")
                        if fm == "nvfp4r"
                        else (("codes", "scales", "s_out_bits") if side == "gu" else ("codes", "scales", "s_in_bits", "s_out_bits"))
                    )
                    for suf in ks:
                        ten = lt[f"exp.{side}.{fm}.{suf}"][sl].contiguous()
                        raw = ten.reshape(-1).view(torch.uint8).numpy().tobytes() if ten.dtype != torch.uint8 else ten.numpy().tobytes()
                        parts_spec.append({"side": side, "name": suf, "dtype": str(ten.dtype).replace("torch.", ""), "shape": list(ten.shape), "nbytes": len(raw)})
                        bufs.append(raw)
                blob = b"".join(bufs)
                pad = (-len(blob)) % 4096
                fc.write(blob + b"\x00" * pad)
                cold_idx[str(e)] = {"offset": off, "nbytes": len(blob), "gu_fmt": gf, "dn_fmt": df, "parts": parts_spec}
                off += len(blob) + pad
        st_save_pt({k: v.contiguous() for k, v in hot_t.items()}, str(split_dir / f"layer_{li:02d}_packed.safetensors"))
        sp_meta = {
            "layer_idx": li,
            "is_split": True,
            "linears": lmeta["linears"],
            "experts": {
                **lmeta["experts"],
                "hot_count": 4,
                "cold_count": 4,
                "gu_formats": hgu_m,
                "dn_formats": hdn_m,
                "cold_file": f"layer_{li:02d}_cold.bin",
                "cold_index": cold_idx,
            },
        }
        (split_dir / f"layer_{li:02d}_meta.json").write_text(json.dumps(sp_meta, indent=2))

    st_save_pt({k: v.contiguous() for k, v in steering.items()}, str(whole_dir / "steering.safetensors"))
    st_save_pt({k: v.contiguous() for k, v in split_steering.items()}, str(split_dir / "steering.safetensors"))
    (whole_dir / "manifest.json").write_text(json.dumps({"format": "qwen4-packed-1", "num_layers": N_LAYERS}, indent=2))
    (split_dir / "manifest.json").write_text(
        json.dumps({"format": "qwen4-packed-1-split", "num_layers": N_LAYERS, "router_modes": ["stock", "sweetspot"], "default_router_mode": "stock"}, indent=2)
    )

    d_st: dict[str, torch.Tensor] = {"norm_out.weight": torch.ones(H, dtype=torch.bfloat16)}
    d_lins = {}
    for nm, (m, n) in [
        ("fc_fuse", (H, 2 * H)),
        ("blocks.0.q_proj", (H, H)),
        ("blocks.0.k_proj", (H // 2, H)),
        ("blocks.0.v_proj", (H // 2, H)),
        ("blocks.0.o_proj", (H, H)),
        ("blocks.0.gate_proj", (2 * H, H)),
        ("blocks.0.up_proj", (2 * H, H)),
        ("blocks.0.down_proj", (H, 2 * H)),
    ]:
        pd = _quant_pack(m, n, "nvfp4r", seed=9000 + len(d_lins), in_seed=0, out_rot=False)
        for k, v in pd.items():
            d_st[f"{nm}.{k}"] = v
        d_lins[nm] = {"fmt": "nvfp4r", "shape": [m, n]}
    d_st["blocks.0.norm1.weight"] = torch.ones(H, dtype=torch.bfloat16)
    d_st["blocks.0.norm2.weight"] = torch.ones(H, dtype=torch.bfloat16)
    st_save_pt(d_st, str(drafter_dir / "drafter_4bit.safetensors"))
    (drafter_dir / "config.json").write_text(json.dumps({
        "architecture": "CompactEagleDrafter", "d_model": H, "n_heads": 4, "n_kv_heads": 2,
        "d_ff": 2 * H, "n_layers": 1, "quant_format": "nvfp4r", "linears": d_lins,
    }, indent=2))
    (drafter_dir / "manifest.json").write_text(json.dumps({"format": "qwen4-drafter-nvfp4r-1"}, indent=2))

    return whole_dir, split_dir, drafter_dir


class Qwen4GroupRankingTest(unittest.TestCase):
    def test_one_ulp_ties_and_incomplete_prefix(self):
        from runtime_cuda.qwen4.attention import select_qsa_groups

        # Scores after summing the two rectified head scores: 0, 1, 1, 1+ulp, 0, 1.
        # Both factors of the extra FP32 ULP are normal values even in FP16.
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                iq = torch.tensor([[1, 0], [0, 2**-11]], dtype=dtype).expand(1, 4, -1, -1)
                keys = torch.tensor([[0, -2], [-1, 2048], [1, -1], [1, 2**-12], [0, 0], [1, 0]],
                                    dtype=dtype).unsqueeze(0)
                pos = torch.tensor([0, 7, 15, 23])
                got = select_qsa_groups(iq, keys, pos, 16, 4)
                expected = torch.tensor([[[0, 1, 2, 3], [1, 0, 2, 3], [3, 1, 2, 0], [3, 1, 2, 5]]],
                                        dtype=torch.int32)
                torch.testing.assert_close(got, expected, rtol=0, atol=0)

    def test_empty_and_full_selection_width(self):
        from runtime_cuda.qwen4.attention import select_qsa_groups

        for groups, budget, keep in ((0, 16, 0), (6, 3, 0), (6, 40, 6)):
            with self.subTest(groups=groups, budget=budget):
                iq = torch.zeros(2, 3, 2, 5)
                keys = torch.ones(2, groups, 5)
                got = select_qsa_groups(iq, keys, torch.tensor([0, 7, 23]), budget, 4)
                expected = torch.arange(keep, dtype=torch.int32).expand(2, 3, -1)
                torch.testing.assert_close(got, expected, rtol=0, atol=0)


class Qwen4RuntimeParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # These small matrices spend more time scheduling CPU threads than multiplying.
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls._tmp = tempfile.TemporaryDirectory()
        cls.whole_dir, cls.split_dir, cls.drafter_dir = _make_mini_qwen4_fixture(Path(cls._tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _runtime(self, backend, mode="bf16"):
        if backend == "cpu":
            from runtime_cuda.qwen4 import Qwen4CUDAModel, Qwen4DrafterCUDA, stream_qwen4_cuda
            model = Qwen4CUDAModel(self.whole_dir, device="cpu", kv_mode=mode)
            drafter = Qwen4DrafterCUDA(self.drafter_dir, device="cpu")
            array, forward, stream = torch.tensor, model.forward, stream_qwen4_cuda
            def numpy(x):
                return x.detach().float().numpy()
        else:
            try:
                import mlx.core as mx
            except ImportError:
                self.skipTest("MLX is unavailable")
            from runtime_mlx.qwen4 import Qwen4MLXModel, Qwen4DrafterMLX, stream_qwen4
            model = Qwen4MLXModel(self.whole_dir, kv_mode=mode)
            drafter = Qwen4DrafterMLX(self.drafter_dir)
            array, forward, stream = mx.array, model, stream_qwen4
            def numpy(x):
                return np.array(x.astype(mx.float32))
        self.addCleanup(model.close)
        model.config.indexer_budget = 16
        return model, drafter, array, forward, stream, numpy

    def test_chunked_prefill_and_incremental_drafter(self):
        prompt = [(37 * i + 11) % 227 for i in range(45)]
        for backend in ("cpu", "mlx"):
            with self.subTest(backend=backend):
                model, drafter, array, forward, _, numpy = self._runtime(backend)
                inputs = array([prompt])
                full = model.make_cache(max_seq=64)
                logits, hidden = forward(inputs, cache=full, return_hidden=True)
                last = numpy(logits[:, -1:])
                all_uncached = forward(inputs)
                self.assertLess(float(np.abs(numpy(all_uncached[:, -1:]) - last).max()), 1e-3)
                with self.assertRaisesRegex(ValueError, "logits_mode"):
                    forward(inputs, logits_mode="invalid")
                draft_cache = drafter.make_cache(max_seq=64)
                draft_hidden = drafter.step(model.embed(inputs[:, 1:]), hidden[:, :-1], kv_cache=draft_cache)
                ref_draft = numpy(draft_hidden)
                draft_tokens = numpy(model.lm_head(draft_hidden)).argmax(axis=-1)

                def decode(cache, scores):
                    tokens = []
                    for _ in range(10):
                        token = int(scores.argmax())
                        tokens.append(token)
                        scores = numpy(forward(array([[token]]), cache=cache))
                    return tokens

                expected = decode(full, last)
                for chunk in (13, 16):
                    cache = model.make_cache(max_seq=64)
                    d_kv = drafter.make_cache(max_seq=64)
                    outputs = []
                    original_step = drafter.step
                    def recording_step(*args, **kwargs):
                        h = original_step(*args, **kwargs)
                        outputs.append(numpy(h))
                        return h
                    with patch.object(drafter, "step", side_effect=recording_step), \
                         patch.object(model, "lm_head", wraps=model.lm_head) as head:
                        lg, h = model.prefill(prompt, cache, chunk=chunk, drafter=drafter, d_kv=d_kv)
                        self.assertEqual(head.call_count, 1)
                        self.assertEqual(head.call_args.args[0].shape[1], 1)
                    self.assertEqual(lg.shape, (1, 1, model.config.vocab_size))
                    self.assertEqual(h.shape, (1, 1, model.config.hidden_size))
                    self.assertLess(float(np.abs(numpy(lg) - last).max()), 1e-3)
                    self.assertEqual(decode(cache, numpy(lg)), expected)
                    self.assertEqual(d_kv.seen, len(prompt) - 1)
                    lengths = [min(chunk, len(prompt) - i) for i in range(0, len(prompt), chunk)]
                    lengths[0] -= 1
                    self.assertEqual([out.shape[1] for out in outputs], lengths)
                    actual_draft = np.concatenate(outputs, axis=1)
                    np.testing.assert_array_equal(actual_draft, ref_draft)
                    # Compare IDs from the same dtype the actual draft head receives.
                    from_hidden = array(actual_draft)
                    from_hidden = (from_hidden.to(draft_hidden.dtype) if backend == "cpu"
                                   else from_hidden.astype(draft_hidden.dtype))
                    np.testing.assert_array_equal(numpy(model.lm_head(from_hidden)).argmax(-1), draft_tokens)

    def test_snapshot_suffix_and_served_prefix(self):
        prompt = [(19 * i + 5) % 223 for i in range(52)]
        for backend in ("cpu", "mlx"):
            for mode in (("bf16", "q8_0", "q4_0", "host_q8") if backend == "cpu" else ("bf16", "q8_0", "q4_0")):
                with self.subTest(backend=backend, mode=mode):
                    model, drafter, arr, forward, stream, numpy = self._runtime(backend, mode)
                    cache = model.make_cache(max_seq=64)
                    model.prefill(prompt[:37], cache, chunk=13)
                    self.assertEqual(next(iter(cache.qsa_k_raw.values())).shape[1], 8)
                    snapshot = cache.snapshot_cpu(37)
                    restored = model.make_cache(max_seq=64)
                    restored.restore_from_snapshot(snapshot)
                    self.assertEqual(restored.seen_tokens, 37)
                    logits, _ = model.prefill(prompt[37:], restored, chunk=13)
                    fresh = model.make_cache(max_seq=64)
                    ref, _ = model.prefill(prompt, fresh, chunk=13)
                    self.assertLess(float(np.abs(numpy(logits) - numpy(ref)).max()), 1e-3)
                    for _ in range(8):
                        token = int(numpy(ref).argmax())
                        self.assertEqual(int(numpy(logits).argmax()), token)
                        one = arr([[token]])
                        logits, ref = forward(one, cache=restored), forward(one, cache=fresh)
                    if mode != "q8_0":
                        continue
                    if backend == "cpu":
                        from runtime_mlx.prompt_cache_disk import CudaPromptCache
                        directory = tempfile.TemporaryDirectory()
                        self.addCleanup(directory.cleanup)
                        memo = CudaPromptCache(min_tokens=1, cache_dir=directory.name)
                    else:
                        from runtime_mlx.qwen4 import Qwen4PromptCache
                        memo = Qwen4PromptCache(min_tokens=1)
                    def tokens(ids, cache, stats):
                        return [t for batch in stream(model, ids, max_tokens=8, temp=0.0, eos_ids={999},
                                                      drafter=drafter, prompt_cache=cache,
                                                      prefill_chunk=13, stats_out=stats) for t in batch]
                    stats = {}
                    first = tokens(prompt[:38], memo, stats)
                    self.assertEqual(stats["prompt_cached_tokens"], 0)
                    if backend == "cpu":
                        memo = CudaPromptCache(min_tokens=1, cache_dir=directory.name)
                    with patch.object(model, "prefill", wraps=model.prefill) as prefill:
                        self.assertEqual(tokens(prompt[:38], memo, stats), first)
                        self.assertEqual([list(call.args[0]) for call in prefill.call_args_list], [prompt[37:38]])
                    self.assertEqual(stats["prompt_cached_tokens"], 37)
                    self.assertEqual(tokens(prompt, memo, stats), tokens(prompt, None, {}))
                    self.assertEqual(stats["prompt_cached_tokens"], 37)

    def test_kv_storage_and_quantized_logits(self):
        prompt = [(19 * i + 5) % 223 for i in range(45)]
        for backend in ("cpu", "mlx"):
            results = {}
            modes = ("bf16", "q8_0", "q4_0", "host_q8") if backend == "cpu" else ("bf16", "q8_0", "q4_0")
            for mode in modes:
                with self.subTest(backend=backend, mode=mode):
                    model, _, _, _, _, numpy = self._runtime(backend, mode)
                    c = model.make_cache(max_seq=64)
                    scores, _ = model.prefill(prompt, c, chunk=13)
                    results[mode] = numpy(scores).ravel()
                    size = sum(t.nbytes for name in ("k_cache", "v_cache", "k_scale", "v_scale", "k_bias", "v_bias")
                               for t in getattr(c, name, {}).values())
                    cfg = model.config
                    dims = 2 * len(c.k_cache) * cfg.num_key_value_heads * c.cap * cfg.head_dim
                    if mode == "bf16":
                        self.assertEqual(size, dims * 2)
                    else:
                        bits = 4 if mode == "q4_0" else 8
                        self.assertEqual(size, dims * bits // 8 + dims // 32 * (2 if backend == "cpu" else 4))
                        a, b = results[mode], results["bf16"]
                        cos = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
                        self.assertGreater(cos, 0.99 if bits == 4 else 0.999)
                    ring_size = next(iter(c.qsa_k_raw.values())).nbytes
                    c.ensure_capacity(73)
                    self.assertEqual(c.cap, 128)
                    self.assertEqual(next(iter(c.qsa_k_raw.values())).nbytes, ring_size)
                    if mode == "host_q8":
                        self.assertFalse(c.uses_uva_host)
                        self.assertIsNotNone(c.host_staging)
                        self.assertFalse(c.k_ring)
                        self.assertTrue(all(x.device.type == "cpu" for x in [*c.k_cache.values(), *c.v_cache.values()]))
                        np.testing.assert_array_equal(results[mode], results["q8_0"])

    def test_auto_kv(self):
        from runtime_cuda.qwen4 import Qwen4CUDAModel, Qwen4Config

        model = object.__new__(Qwen4CUDAModel)
        model.kv_mode, model.device = "auto", torch.device("cuda:0")
        model.config = Qwen4Config.from_dict({})
        n, gib = 65_535, 1 << 30
        for batch in (1, 2):
            # The final four-token group is allocated in full.
            tokens = 65_536 * batch
            bf16 = 21_120 * tokens + gib
            q8 = 11_520 * tokens + 3 * gib // 4
            q4 = 6_400 * tokens + 3 * gib // 4
            for available, mode in ((bf16, "bf16"), (bf16 - 1, "q8_0"),
                                    (q8, "q8_0"), (q8 - 1, "q4_0"),
                                    (q4, "q4_0"), (q4 - 1, "host_q8")):
                with (self.subTest(batch=batch, available=available),
                      patch("torch.cuda.mem_get_info", return_value=(available - 32, 8 * gib)),
                      patch("torch.cuda.memory_reserved", return_value=64),
                      patch("torch.cuda.memory_allocated", return_value=32),
                      redirect_stderr(StringIO()) as stderr):
                    self.assertEqual(model.resolve_kv_mode(n, batch_size=batch), mode)
                    expected = "" if mode == "bf16" else (
                        f"[qwen4] auto global_kv -> {mode} (free VRAM {available / gib:.2f} GiB for {n} ctx)\n"
                    )
                    self.assertEqual(stderr.getvalue(), expected)
        model.device = torch.device("cpu")
        self.assertEqual(model.resolve_kv_mode(n), "bf16")

    def test_kv_aliases_and_loader_precedence(self):
        from runtime_cuda import open_model
        from runtime_cuda.qwen4.codec import normalize_qwen4_kv
        from runtime_mlx.runtime import load

        cuda_modes = "auto, bf16, q8_0, q4_0, host_q8"
        for cuda in (True, False):
            for alias, expected in (("q8", "q8_0"), ("q4", "q4_0"), ("fp16", "bf16"), ("auto", "auto" if cuda else "bf16")):
                self.assertEqual(normalize_qwen4_kv(alias, cuda=cuda), expected)
            for invalid in (["lm4", "k2v1"] if cuda else ["lm4", "k2v1", "host_q8"]):
                with self.assertRaisesRegex(ValueError, cuda_modes if cuda else "bf16, q8_0, q4_0"):
                    normalize_qwen4_kv(invalid, cuda=cuda)
        for alias in ("host", "q8_host"):
            self.assertEqual(normalize_qwen4_kv(alias, cuda=True), "host_q8")

        with (patch("transformers.AutoTokenizer.from_pretrained"), patch("runtime_cuda.qwen4.Qwen4CUDAModel") as ctor,
              patch.dict(os.environ, {"LAMQ_CUDA_GLOBAL_KV": "host", "LAMQ_GLOBAL_KV": "q4"})):
            for explicit, expected in ((None, "host_q8"), ("q8", "q8_0")):
                with open_model(self.whole_dir, global_kv=explicit):
                    self.assertEqual(ctor.call_args.kwargs["kv_mode"], expected)
            del os.environ["LAMQ_CUDA_GLOBAL_KV"]
            with open_model(self.whole_dir):
                self.assertEqual(ctor.call_args.kwargs["kv_mode"], "q4_0")
            with self.assertRaisesRegex(ValueError, cuda_modes), open_model(self.whole_dir, global_kv="k2v1"):
                self.fail("invalid Qwen4 cache mode was accepted")
        try:
            import mlx.core
        except ImportError:
            return
        with patch("runtime_mlx.qwen4.load_qwen4") as loader, patch.dict(os.environ, {"LAMQ_GLOBAL_KV": "q4"}):
            load(self.whole_dir, global_kv="q8")
            self.assertEqual(loader.call_args.kwargs["kv_mode"], "q8")
            load(self.whole_dir)
            self.assertEqual(loader.call_args.kwargs["kv_mode"], "q4")

    def test_initial_allocation_and_bounded_growth(self):
        from runtime_cuda.qwen4 import Qwen4Cache, Qwen4Config

        model, draft, _, _, stream, _ = self._runtime("cpu")
        with (patch.object(model, "make_cache", wraps=model.make_cache) as target_alloc,
              patch.object(draft, "make_cache", wraps=draft.make_cache) as draft_alloc):
            tokens = stream(model, [1, 2, 3], max_tokens=8192, drafter=draft)
            try:
                next(tokens)
                self.assertEqual(target_alloc.call_args.kwargs, {"max_seq": 2048, "max_needed": 8259})
                self.assertEqual(draft_alloc.call_args.kwargs["max_seq"], 2048)
            finally:
                tokens.close()
        cfg = Qwen4Config.from_dict(dict(num_hidden_layers=1, layer_types=["full_attention"], head_dim=32,
                                          num_key_value_heads=1, indexer_head_dim=8, ple_layer_ids=[]))
        c = Qwen4Cache(cfg, max_seq=8192, kv_mode="q4_0")
        ring = c.qsa_k_raw[0]
        c.k_cache[0][0, 0, 8191, 0] = 123
        c.ensure_capacity(8193)
        self.assertEqual(c.cap, 12288)
        self.assertIs(c.qsa_k_raw[0], ring)
        self.assertEqual(int(c.k_cache[0][0, 0, 8191, 0]), 123)

    def test_sparse_attention_against_dense_mask(self):
        from runtime_cuda.qwen4.attention import attend

        rng = np.random.default_rng(408)
        b, heads, kv_heads, dim, capacity, gs, budget = 2, 4, 2, 64, 96, 4, 16
        k, v = [rng.normal(0, 0.4, (b, kv_heads, capacity, dim)).astype("f") for _ in range(2)]
        q = rng.normal(size=(b, heads, capacity, dim)).astype("f")
        iq = rng.normal(size=(b, capacity, 3, 16)).astype("f")
        cmp = rng.normal(size=(b, capacity // gs, 16)).astype("f")
        for backend in ("cpu", "mlx"):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(backend=backend, dtype=dtype):
                    # Round inputs first so both backends and the dense oracle see identical values.
                    rnd = lambda x: torch.tensor(x, dtype=dtype).float().numpy()
                    qr, kr, vr, ir, cr = map(rnd, (q, k, v, iq, cmp))
                    for start, length in ((0, 13), (12, 13), (95, 1), (92, 4), (0, 96)):
                        end = start + length
                        qq, ii = qr[:, :, start:end], ir[:, start:end]
                        # Independent dense token mask, one query at a time. Break score ties by group ID.
                        ref = np.empty_like(qq)
                        for t, pos in enumerate(range(start, end)):
                            completed = (pos + 1) // gs
                            ranks = np.maximum(ii[:, t] @ cr[:, :completed].transpose(0, 2, 1), 0).sum(axis=1)
                            chosen = np.argsort(-ranks, axis=-1, kind="stable")[:, :budget // gs]
                            mask = np.zeros((b, end), dtype=bool)
                            mask[np.arange(b)[:, None, None], chosen[:, :, None] * gs + np.arange(gs)] = True
                            mask[:, completed * gs:pos + 1] = True
                            scores = np.einsum("bhd,bhkd->bhk", qq[:, :, t], kr[:, :, :end].repeat(heads // kv_heads, axis=1)) / dim**0.5
                            scores = np.where(mask[:, None], scores, -np.inf)
                            probs = np.exp(scores - scores.max(-1, keepdims=True))
                            probs /= probs.sum(-1, keepdims=True)
                            ref[:, :, t] = np.einsum("bhk,bhkd->bhd", probs, vr[:, :, :end].repeat(heads // kv_heads, axis=1))
                        if backend == "cpu":
                            a = lambda x: torch.tensor(x, dtype=dtype)
                            actual = attend(a(qq), a(ii), a(cr[:, :end // gs]), (a(kr), a(vr), None, None),
                                            torch.arange(start, end), budget, gs, 0, None,
                                            end=end, dynamic=False, sparse=end > budget).float().numpy()
                        else:
                            try:
                                import mlx.core as mx
                            except ImportError:
                                self.skipTest("MLX is unavailable")
                            from runtime_mlx.qwen4.model import _qsa_attention
                            dt = mx.float32 if dtype == torch.float32 else mx.bfloat16
                            a = lambda x: mx.array(x, dtype=dt)
                            out = _qsa_attention(a(qq), a(ii), a(cr[:, :end // gs]), (a(kr),), (a(vr),),
                                                 start=start, gs=gs, budget=budget, bits=0)
                            actual = np.array(out.astype(mx.float32))
                        error = float(np.abs(actual - rnd(ref)).max())
                        self.assertLess(error, 1e-4 if dtype == torch.float32 else 2e-3, (start, length, error))

    def test_mlx_dequantizes_only_selected_rows(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("MLX is unavailable")
        import runtime_mlx.qwen4.model as mlx_model

        mx.random.seed(431)
        length, budget, gs = 4096, 2048, 4
        q = mx.random.normal((1, 16, 17, 256)).astype(mx.bfloat16)
        k, v = (mx.random.normal((1, 2, length, 256)).astype(mx.bfloat16) for _ in range(2))
        iq = mx.random.normal((1, 17, 4, 128))
        groups = mx.random.normal((1, length // gs, 128))
        for bits in (4, 8):
            kq, vq = (mx.quantize(x, group_size=32, bits=bits) for x in (k, v))
            widths = []
            def unpack(parts, width):
                batch, kv_heads, tokens, _ = parts[0].shape
                self.assertLessEqual(tokens, budget + gs)
                self.assertLessEqual(batch * kv_heads * tokens * 256 * 2 * 2, 16 << 20)
                widths.append(tokens)
                return mx.dequantize(*parts, group_size=32, bits=width)
            with patch.object(mlx_model, "_unpack_kv", side_effect=unpack):
                out = mlx_model._qsa_attention(q, iq, groups, kq, vq, start=length - 17,
                                               gs=gs, budget=budget, bits=bits)
                self.assertTrue(mx.all(mx.isfinite(out)).item())
            self.assertTrue(widths and max(widths) == budget + gs)

    def test_verify_ring_at_every_group_offset(self):
        seq = [(29 * t + 3) % 239 for t in range(32)]
        for backend in ("cpu", "mlx"):
            with self.subTest(backend=backend):
                model, _, arr, forward, _, numpy = self._runtime(backend)
                for offset in range(4):
                    start = 20 + offset
                    base = model.make_cache(max_seq=64)
                    model.prefill(seq[:start], base, chunk=13)
                    snapshot = base.snapshot_cpu()
                    for keep in (1, 2, 3, 4):
                        with self.subTest(offset=offset, keep=keep):
                            ref = model.make_cache(max_seq=64)
                            ref.restore_from_snapshot(snapshot)
                            c = model.make_cache(max_seq=64)
                            c.restore_from_snapshot(snapshot)
                            before = numpy(c.qsa_k_raw[3]).copy()
                            prev = {k: v.copy() for k, v in c.ple_ctx.items()}
                            forward(arr([seq[start:start + 4]]), cache=c, record_hist=True)
                            c.rollback_verify(keep, start, prev, seq[start:start + keep])
                            untouched = sorted(set(range(8)) - {p % 8 for p in range(start, start + keep)})
                            np.testing.assert_array_equal(numpy(c.qsa_k_raw[3])[:, untouched], before[:, untouched])
                            for token in seq[start:start + keep]:
                                forward(arr([[token]]), cache=ref)
                            # Overwrite rejected proposals and complete the next two compressed groups.
                            follow = [193, 97, 31, 79, 34, 11, 33, 2]
                            a = forward(arr([follow]), cache=c)
                            expected = forward(arr([follow]), cache=ref)
                            np.testing.assert_array_equal(numpy(a).argmax(-1), numpy(expected).argmax(-1))
                            self.assertLess(float(np.abs(numpy(a) - numpy(expected)).max()), 1e-3)
                            self.assertEqual(c.seen_tokens, start + keep + len(follow))
                            self.assertEqual(c.qsa_k_raw[3].shape, (1, 8, model.config.indexer_head_dim))

    def test_drafter_attention_across_key_tiles(self):
        from runtime_cuda.qwen4.model import _drafter_attention

        gen = torch.Generator().manual_seed(555)
        q = torch.randn(1, 4, 37, 32, generator=gen)
        k, v = [torch.randn(1, 2, 4101, 32, generator=gen) for _ in range(2)]
        start = k.shape[2] - q.shape[2]
        mask = torch.arange(k.shape[2]) <= torch.arange(start, k.shape[2])[:, None]
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        torch.testing.assert_close(_drafter_attention(q, k, v, start), ref, atol=1e-5, rtol=1e-5)
        try:
            import mlx.core as mx
            from runtime_mlx.qwen4.model import _drafter_attention as mlx_attention
        except ImportError:
            return
        inputs = [x.bfloat16().float() for x in (q, k, v)]
        ref = torch.nn.functional.scaled_dot_product_attention(*inputs, attn_mask=mask, enable_gqa=True)
        original_device = mx.default_device()
        try:
            for device in (mx.cpu, original_device):
                mx.set_default_device(device)
                arrays = [mx.array(x.numpy()).astype(mx.bfloat16) for x in inputs]
                result = mlx_attention(*arrays, q.shape[-1]**-0.5)
                self.assertLess(float(np.abs(np.array(result.astype(mx.float32)) - ref.numpy()).max()), 2e-3)
        finally:
            mx.set_default_device(original_device)

    def test_detect_format_and_inspect_model(self):
        from runtime_mlx.runtime import detect_format, inspect_model

        self.assertEqual(detect_format(self.whole_dir), "qwen4-packed-1")
        self.assertEqual(detect_format(self.split_dir), "qwen4-packed-1")
        info = inspect_model(self.split_dir)
        self.assertEqual(info["format"], "qwen4-packed-1")
        self.assertEqual(info["manifest_format"], "qwen4-packed-1-split")
        self.assertEqual(info["router_modes"], ["stock", "sweetspot"])
        self.assertEqual(info["default_router_mode"], "stock")

    def test_cuda_prefill_vs_cached_decode_and_split_and_drafter(self):
        from runtime_cuda.qwen4 import Qwen4CUDAModel, Qwen4DrafterCUDA, stream_qwen4_cuda

        model = Qwen4CUDAModel(self.whole_dir, device="cpu")
        split = Qwen4CUDAModel(self.split_dir, device="cpu", router_mode="stock")
        drafter = Qwen4DrafterCUDA(self.drafter_dir, device="cpu")

        seq = [10, 42, 7, 2, 19, 88, 101, 5, 13, 27, 64, 99, 3, 12]
        ids_t = torch.tensor([seq], dtype=torch.long)

        lg_full = model.forward(ids_t, cache=None)
        cache = model.make_cache(1)
        lg_pf = model.forward(ids_t[:, :9], cache=cache)
        lg_steps = [lg_pf]
        for t in range(9, len(seq)):
            lg_steps.append(model.forward(ids_t[:, t : t + 1], cache=cache))
        lg_inc = torch.cat(lg_steps, dim=1)
        diff_cache = float((lg_full - lg_inc).abs().max().item())
        self.assertLess(diff_cache, 2e-2, f"Prefill vs cached decode mismatch: {diff_cache}")

        lg_split = split.forward(ids_t, cache=None)
        diff_split = float((lg_full - lg_split).abs().max().item())
        self.assertLess(diff_split, 1e-4, f"Whole vs split mismatch: {diff_split}")
        self.assertGreater(split.cold_store.misses, 0, "Expected cold flash reads to exercise layer_XX_cold.bin")

        split.set_router_mode("sweetspot")
        lg_sweet = split.forward(ids_t, cache=None)
        self.assertGreater(float((lg_split - lg_sweet).abs().max().item()), 1e-5)

        plain = [t for ch in stream_qwen4_cuda(model, seq[:6], max_tokens=10, temp=0.0, eos_ids={999}) for t in ch]
        drafted = [t for ch in stream_qwen4_cuda(model, seq[:6], max_tokens=10, temp=0.0, eos_ids={999}, drafter=drafter, draft_steps=3) for t in ch]
        self.assertEqual(plain, drafted, f"Speculative greedy mismatch: {plain} vs {drafted}")

        model.close()
        split.close()

    def test_mlx_vs_pytorch_and_split_and_drafter(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("MLX not installed on this platform")
        from runtime_cuda.qwen4 import Qwen4CUDAModel
        from runtime_mlx.qwen4 import Qwen4DrafterMLX, Qwen4MLXModel, stream_qwen4

        pt_model = Qwen4CUDAModel(self.whole_dir, device="cpu")
        mx_model = Qwen4MLXModel(self.whole_dir)
        mx_split = Qwen4MLXModel(self.split_dir, router_mode="stock")
        mx_drafter = Qwen4DrafterMLX(self.drafter_dir)

        seq = [10, 42, 7, 2, 19, 88, 101, 5, 13, 27, 64, 99]
        lg_pt = pt_model.forward(torch.tensor([seq], dtype=torch.long), cache=None).numpy()

        lg_mx_full = mx_model(mx.array([seq], dtype=mx.int32), cache=None)
        mx.eval(lg_mx_full)
        diff_pt_mx = float(np.abs(lg_pt - np.array(lg_mx_full, dtype=np.float32)).max())
        self.assertLess(diff_pt_mx, 2.5e-2, f"PyTorch vs MLX logit mismatch: {diff_pt_mx}")

        cache = mx_model.make_cache()
        p0 = mx_model(mx.array([seq[:9]], dtype=mx.int32), cache=cache)
        parts = [p0]
        for t in range(9, len(seq)):
            parts.append(mx_model(mx.array([[seq[t]]], dtype=mx.int32), cache=cache))
        lg_mx_inc = mx.concatenate(parts, axis=1)
        mx.eval(lg_mx_inc)
        diff_mx_cache = float(np.abs(np.array(lg_mx_full, dtype=np.float32) - np.array(lg_mx_inc, dtype=np.float32)).max())
        self.assertLess(diff_mx_cache, 2.5e-2, f"MLX prefill vs cached decode mismatch: {diff_mx_cache}")

        lg_mx_split = mx_split(mx.array([seq], dtype=mx.int32), cache=None)
        mx.eval(lg_mx_split)
        diff_mx_split = float(np.abs(np.array(lg_mx_full, dtype=np.float32) - np.array(lg_mx_split, dtype=np.float32)).max())
        self.assertLess(diff_mx_split, 1e-3, f"MLX whole vs split mismatch: {diff_mx_split}")

        plain = [t for ch in stream_qwen4(mx_model, seq[:6], max_tokens=10, temp=0.0, eos_ids={999}) for t in ch]
        drafted = [t for ch in stream_qwen4(mx_model, seq[:6], max_tokens=10, temp=0.0, eos_ids={999}, drafter=mx_drafter, draft_steps=3) for t in ch]
        self.assertEqual(plain, drafted, f"MLX speculative greedy mismatch: {plain} vs {drafted}")

        pt_model.close()
        mx_model.close()
        mx_split.close()

    def test_ple_parallel_pread_and_ram_pinning(self):
        """Bit-exact parity (`max_abs_diff == 0.0`) across serial pread, QD=16 parallel pread, partial & full hot-bucket RAM pinning."""
        from runtime_cuda.qwen4.codec import PLETableReader
        from runtime_cuda.qwen4.model import Qwen4CUDAModel

        luts_np = {k: v.cpu().numpy() for k, v in st_load_pt(str(self.whole_dir / "luts.safetensors")).items()}
        r_serial = PLETableReader(self.whole_dir, luts_np, ple_ram_mb=0.0, io_workers=1)
        r_par = PLETableReader(self.whole_dir, luts_np, ple_ram_mb=0.0, io_workers=16)

        b0 = r_serial.buckets[0]
        b0_bytes = int(b0.get("nbytes", int(b0["rows"]) * int(b0["row_bytes"])))
        r_partial = PLETableReader(self.whole_dir, luts_np, ple_ram_mb=(b0_bytes + 64) / 1e6, io_workers=16)
        r_full = PLETableReader(self.whole_dir, luts_np, ple_ram_mb=64.0, io_workers=16)

        try:
            self.assertEqual(r_serial.pinned_buckets, [])
            self.assertEqual(r_par.pinned_buckets, [])
            self.assertIn(0, r_partial.pinned_buckets)
            self.assertGreater(len(r_full.pinned_buckets), len(r_partial.pinned_buckets))

            rng = np.random.default_rng(12345)
            row_ids = rng.integers(0, r_serial.num_rows, size=(3, 16), dtype=np.int64)
            all_ids = np.arange(r_serial.num_rows, dtype=np.int64)

            ref_batch = r_serial.lookup_rows(row_ids)
            par_batch = r_par.lookup_rows(row_ids)
            part_batch = r_partial.lookup_rows(row_ids)
            full_batch = r_full.lookup_rows(row_ids)

            self.assertEqual(float(np.abs(ref_batch - par_batch).max()), 0.0)
            self.assertEqual(float(np.abs(ref_batch - part_batch).max()), 0.0)
            self.assertEqual(float(np.abs(ref_batch - full_batch).max()), 0.0)

            ref_all = r_serial.lookup_rows(all_ids)
            part_all = r_partial.lookup_rows(all_ids)
            full_all = r_full.lookup_rows(all_ids)
            self.assertEqual(float(np.abs(ref_all - part_all).max()), 0.0)
            self.assertEqual(float(np.abs(ref_all - full_all).max()), 0.0)

            self.assertEqual(r_par.ram_hits, 0)
            self.assertGreater(r_par.disk_reads, 0)
            self.assertGreater(r_partial.ram_hits, 0)
            self.assertGreater(r_partial.disk_reads, 0)
            self.assertGreater(r_full.ram_hits, r_partial.ram_hits)
            self.assertEqual(r_full.disk_reads, 0)

            m0 = Qwen4CUDAModel(self.whole_dir, device="cpu", ple_ram_mb=0.0)
            m1 = Qwen4CUDAModel(self.whole_dir, device="cpu", ple_ram_mb=64.0)
            try:
                inp = torch.tensor([[1, 7, 13, 42, 99, 5]], dtype=torch.long)
                with torch.no_grad():
                    y0 = m0.forward(inp)
                    y1 = m1.forward(inp)
                self.assertEqual(float((y0 - y1).abs().max().item()), 0.0)
            finally:
                m0.close()
                m1.close()
            try:
                import mlx.core as mx
                from runtime_mlx.qwen4.model import Qwen4MLXModel

                mx0 = Qwen4MLXModel(self.whole_dir, ple_ram_mb=0.0)
                mx1 = Qwen4MLXModel(self.whole_dir, ple_ram_mb=64.0)
                try:
                    x_mx = mx.array([[1, 7, 13, 42, 99, 5]], dtype=mx.int32)
                    ym0 = mx0(x_mx)
                    ym1 = mx1(x_mx)
                    mx.eval(ym0, ym1)
                    self.assertEqual(
                        float(np.abs(np.array(ym0, dtype=np.float32) - np.array(ym1, dtype=np.float32)).max()),
                        0.0,
                    )
                finally:
                    mx0.close()
                    mx1.close()
            except ImportError:
                pass
        finally:
            r_serial.close()
            r_par.close()
            r_partial.close()
            r_full.close()

    def test_zero_replay_verify_rollback(self):
        """Verify zero-replay T=4 verify rollback for `n_keep` in 1..3 and causal drafter KV parity on PyTorch and MLX."""
        from runtime_cuda.qwen4 import Qwen4CUDAModel, Qwen4DrafterCUDA

        torch.manual_seed(123)
        H = 64
        model = Qwen4CUDAModel(self.whole_dir, device="cpu")
        drafter = Qwen4DrafterCUDA(self.drafter_dir, device="cpu")
        try:
            emb_seq = torch.randn(1, 7, H, dtype=torch.bfloat16) * 0.2
            h_seq = torch.randn(1, 7, H, dtype=torch.bfloat16) * 0.2
            full_d = drafter.step(emb_seq, h_seq, kv_cache=None)
            d_kv = drafter.make_cache(max_seq=32)
            p1 = drafter.step(emb_seq[:, :4, :], h_seq[:, :4, :], kv_cache=d_kv)
            p2 = drafter.step(emb_seq[:, 4:5, :], h_seq[:, 4:5, :], kv_cache=d_kv)
            p3 = drafter.step(emb_seq[:, 5:7, :], h_seq[:, 5:7, :], kv_cache=d_kv)
            inc_d = torch.cat([p1, p2, p3], dim=1)
            self.assertLess(float((full_d - inc_d).abs().max().item()), 1e-2)

            prompt = [10, 42, 7, 2, 19, 88]
            verify4 = [101, 5, 13, 27]
            follow = [64, 99]
            for n_keep in (1, 2, 3):
                ref_seq = prompt + verify4[:n_keep] + follow
                lg_ref = model.forward(torch.tensor([ref_seq], dtype=torch.long), cache=None)

                c = model.make_cache(1, max_seq=64)
                c.ensure_verify_buffers(4)
                _ = model.forward(torch.tensor([prompt], dtype=torch.long), cache=c)
                start_pos = c.seen_tokens
                prev_ple = {li: ctx.copy() for li, ctx in c.ple_ctx.items()}
                _ = model.forward(torch.tensor([verify4], dtype=torch.long), cache=c, record_hist=True)
                c.rollback_verify(n_keep, start_pos, prev_ple, verify4[:n_keep])
                lg_fol = model.forward(torch.tensor([follow], dtype=torch.long), cache=c)
                diff = float((lg_ref[:, -len(follow) :] - lg_fol).abs().max().item())
                self.assertLess(diff, 2e-2, f"PyTorch rollback_verify(n_keep={n_keep}) mismatch: {diff}")

            try:
                import mlx.core as mx
                from runtime_mlx.qwen4 import Qwen4DrafterMLX, Qwen4MLXModel

                mx_model = Qwen4MLXModel(self.whole_dir)
                mx_drafter = Qwen4DrafterMLX(self.drafter_dir)
                try:
                    em_mx = mx.array(emb_seq.float().numpy(), dtype=mx.bfloat16)
                    hm_mx = mx.array(h_seq.float().numpy(), dtype=mx.bfloat16)
                    fd_mx = mx_drafter.step(em_mx, hm_mx, kv_cache=None)
                    dkv_mx = mx_drafter.make_cache(max_seq=32)
                    q1 = mx_drafter.step(em_mx[:, :4, :], hm_mx[:, :4, :], kv_cache=dkv_mx)
                    q2 = mx_drafter.step(em_mx[:, 4:5, :], hm_mx[:, 4:5, :], kv_cache=dkv_mx)
                    q3 = mx_drafter.step(em_mx[:, 5:7, :], hm_mx[:, 5:7, :], kv_cache=dkv_mx)
                    inc_mx = mx.concatenate([q1, q2, q3], axis=1)
                    mx.eval(fd_mx, inc_mx)
                    self.assertLess(
                        float(np.abs(np.array(fd_mx.astype(mx.float32)) - np.array(inc_mx.astype(mx.float32))).max()),
                        2e-2,
                    )

                    for n_keep in (1, 2, 3):
                        ref_seq = prompt + verify4[:n_keep] + follow
                        lg_r = mx_model(mx.array([ref_seq], dtype=mx.int32), cache=None)
                        cm = mx_model.make_cache(max_seq=64)
                        _ = mx_model(mx.array([prompt], dtype=mx.int32), cache=cm)
                        sp = cm.seen_tokens
                        pp = {li: ctx.copy() for li, ctx in cm.ple_ctx.items() if ctx is not None}
                        _ = mx_model(mx.array([verify4], dtype=mx.int32), cache=cm, record_hist=True)
                        cm.rollback_verify(n_keep, sp, pp, verify4[:n_keep])
                        lg_f = mx_model(mx.array([follow], dtype=mx.int32), cache=cm)
                        mx.eval(lg_r, lg_f)
                        diff_m = float(
                            np.abs(np.array(lg_r[:, -len(follow) :].astype(mx.float32)) - np.array(lg_f.astype(mx.float32))).max()
                        )
                        self.assertLess(diff_m, 2e-2, f"MLX rollback_verify(n_keep={n_keep}) mismatch: {diff_m}")
                finally:
                    mx_model.close()
            except ImportError:
                pass
        finally:
            model.close()


if __name__ == "__main__":
    unittest.main()
