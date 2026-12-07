"""Extract an abliteration (refusal-removal) edit of Qwen4-35B-A3B as a small runtime correction for a packed model.

OBLITERATUS-style abliterations of Qwen4 change only the projections that write a module's output (attention
`linear_attn.out_proj` / `self_attn.o_proj`, `mlp.shared_expert.down_proj`, routed `mlp.experts.down_proj`) and scale a
few `lm_head` rows. In each layer the weight change has the form

    W_ablit = W_base + U M U^T W_base        (U: [hidden, r] orthonormal, M: [r, r], r ~ 8)

with one U per layer, one M shared by the dense modules and one shared by every routed expert. A linear map of the
module's output commutes with everything downstream of the matrix (LoRA adapters, row scales, the router-weighted sum
over experts), so a packed (and distilled) model reproduces the edit by adding `U (M (U^T y))` to the output `y` of
each edited module, and scaling the edited tokens' logits. Nothing is re-quantized.

The base weights are read with HTTP range requests from the Hugging Face repo (only the tensors compared: ~1.5 GB with
the defaults), or from a local directory with `--base-dir`.

Usage:
    .venv/bin/python qwen4_abliteration.py --src ~/models/qwen4-35B-A3B-oblit \\
        --out models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB/abliteration.safetensors

The runtime (`runtime_cuda/qwen4`) loads `abliteration.safetensors` from the packed directory when present.
"""
from __future__ import annotations

import argparse
import json
import random
import struct
import time
import urllib.request
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

P = "model.language_model.layers"
FORMAT = "qwen4-abliteration-1"


class BaseWeights:
    """Tensors (or leading-dimension slices) of the base checkpoint: a local directory or HTTP range requests."""

    def __init__(self, repo: str, base_dir: str | None, cache_dir: Path | None):
        self.repo, self.dir, self.cache = repo, Path(base_dir) if base_dir else None, cache_dir
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)
        if self.dir:
            self.index = json.loads((self.dir / "model.safetensors.index.json").read_text())["weight_map"]
        else:
            self.index = json.loads(self._get(self._url("model.safetensors.index.json"), None))["weight_map"]
        self.headers: dict[str, tuple[int, dict]] = {}

    def _url(self, f):
        return f"https://huggingface.co/{self.repo}/resolve/main/{f}"

    @staticmethod
    def _get(url, rng, tries=6):
        for i in range(tries):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={rng[0]}-{rng[1] - 1}"} if rng else {})
                with urllib.request.urlopen(req, timeout=180) as r:
                    data = r.read()
                if rng and len(data) != rng[1] - rng[0]:
                    raise IOError(f"short read {len(data)} of {rng[1] - rng[0]}")
                return data
            except Exception as e:  # transient TLS / connection errors on long transfers
                if i == tries - 1:
                    raise
                print(f"  retry {i + 1}: {e}", flush=True)
                time.sleep(2 + 3 * i)

    def get(self, name: str, rows: tuple[int, int] | None = None) -> torch.Tensor:
        key = name + (f"#{rows[0]}-{rows[1]}" if rows else "")
        cpath = self.cache / f"{key}.pt" if self.cache else None
        if cpath and cpath.exists():
            return torch.load(cpath)
        shard = self.index[name]
        if self.dir:
            with safe_open(str(self.dir / shard), "pt") as f:
                t = f.get_slice(name)[rows[0]:rows[1]] if rows else f.get_tensor(name)
        else:
            url = self._url(shard)
            if shard not in self.headers:
                n = struct.unpack("<Q", self._get(url, (0, 8)))[0]
                self.headers[shard] = (8 + n, json.loads(self._get(url, (8, 8 + n))))
            base, h = self.headers[shard]
            meta = h[name]
            assert meta["dtype"] == "BF16", (name, meta["dtype"])
            a, b = meta["data_offsets"]
            shape = list(meta["shape"])
            if rows:
                row = 2 * int(torch.tensor(shape[1:]).prod().item())
                a, b, shape = a + rows[0] * row, a + rows[1] * row, [rows[1] - rows[0]] + shape[1:]
            t = torch.frombuffer(bytearray(self._get(url, (base + a, base + b))), dtype=torch.bfloat16).reshape(shape).clone()
        if cpath:
            torch.save(t, cpath)
        return t


class Ablit:
    def __init__(self, src: Path):
        self.src = src
        self.index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
        self.files: dict[str, object] = {}

    def get(self, name, rows=None):
        f = self.files.setdefault(self.index[name], safe_open(str(self.src / self.index[name]), "pt"))
        return f.get_slice(name)[rows[0]:rows[1]] if rows else f.get_tensor(name)


def fit_m(U, pairs):
    """Least-squares M with D ~= U M U^T B jointly over (D, B) pairs, each weighted by 1/|D|^2."""
    num = torch.zeros(U.shape[1], U.shape[1], dtype=torch.float64)
    den = torch.zeros_like(num)
    for D, B in pairs:
        w = 1.0 / float(D.norm()) ** 2
        Y = U.T @ B
        num += w * (U.T @ D) @ Y.T
        den += w * Y @ Y.T
    return num @ torch.linalg.inv(den)


def rel_err(U, M, D, B):
    return float((D - U @ M @ (U.T @ B)).norm() / D.norm())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="abliterated BF16 checkpoint (safetensors + index)")
    ap.add_argument("--out", required=True, help="output abliteration.safetensors")
    ap.add_argument("--base-repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--base-dir", default=None, help="local base checkpoint instead of HTTP range requests")
    ap.add_argument("--cache", default=None, help="cache fetched base tensors here (resumable)")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--experts", type=int, default=12, help="routed experts sampled a layer (half fit, half held out)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = Path(args.src).expanduser()
    cfg = json.loads((src / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    L, H, E = tc["num_hidden_layers"], tc["hidden_size"], tc["num_experts"]
    full = {i for i, t in enumerate(tc["layer_types"]) if t != "linear_attention"}
    base = BaseWeights(args.base_repo, args.base_dir, Path(args.cache) if args.cache else None)
    ab = Ablit(src)
    rng = random.Random(args.seed)
    r = args.rank

    out: dict[str, torch.Tensor] = {}
    report: dict[str, dict] = {}
    t0 = time.time()
    for l in range(L):
        attn = f"{P}.{l}.{'self_attn.o_proj' if l in full else 'linear_attn.out_proj'}.weight"
        shared = f"{P}.{l}.mlp.shared_expert.down_proj.weight"
        experts = f"{P}.{l}.mlp.experts.down_proj"
        # modules that must be untouched: the router and a gate_up expert (checked each layer, they're small)
        for name, rows in ((f"{P}.{l}.mlp.gate.weight", None), (f"{P}.{l}.mlp.experts.gate_up_proj", (0, 1))):
            if not torch.equal(base.get(name, rows), ab.get(name, rows)):
                raise SystemExit(f"{name} differs: this edit is not output-side only; the runtime correction can't express it")
        dense = {}
        for key, name in (("attn", attn), ("shared", shared)):
            Bw, Aw = base.get(name).double(), ab.get(name).double()
            if not torch.equal(Aw, Bw):
                dense[key] = (Aw - Bw, Bw)
        eids = rng.sample(range(E), args.experts)
        moe = []
        for e in eids:
            Bw, Aw = base.get(experts, (e, e + 1))[0].double(), ab.get(experts, (e, e + 1))[0].double()
            moe.append((e, Aw - Bw, Bw))
        moe_touched = [m for m in moe if bool(m[1].abs().max() > 0)]
        if moe_touched and len(moe_touched) != len(moe):
            raise SystemExit(f"layer {l}: only some sampled experts changed ({len(moe_touched)}/{len(moe)})")
        if not dense and not moe_touched:
            print(f"L{l:02d} untouched", flush=True)
            continue
        fit_moe, held_moe = moe_touched[: len(moe_touched) // 2], moe_touched[len(moe_touched) // 2:]
        cols = [D / D.norm() for D, _ in dense.values()] + [D / D.norm() for _, D, _ in fit_moe]
        U = torch.linalg.svd(torch.cat(cols, 1), full_matrices=False)[0][:, :r].contiguous()
        out[f"layer.{l}.U"] = U.float()
        rep = {}
        for key, (D, Bw) in dense.items():
            M = fit_m(U, [(D, Bw)])
            out[f"layer.{l}.M_{key}"] = M.float()
            rep[key] = round(rel_err(U, M, D, Bw), 4)
        if moe_touched:
            M = fit_m(U, [(D, Bw) for _, D, Bw in fit_moe])
            out[f"layer.{l}.M_moe"] = M.float()
            rep["moe_fit"] = round(max(rel_err(U, M, D, Bw) for _, D, Bw in fit_moe), 4)
            rep["moe_heldout"] = round(max(rel_err(U, M, D, Bw) for _, D, Bw in held_moe), 4)
        report[str(l)] = rep
        print(f"L{l:02d} {rep}  ({time.time() - t0:.0f}s)", flush=True)

    # lm_head: per-row scalings
    Bh, Ah = base.get("lm_head.weight"), ab.get("lm_head.weight")
    changed = torch.nonzero((Ah != Bh).any(dim=1)).flatten()
    scales, worst = [], 0.0
    for i in changed.tolist():
        a, b = Ah[i].double(), Bh[i].double()
        s = float(a @ b / (b @ b))
        worst = max(worst, float((a - s * b).norm() / b.norm()))
        scales.append(s)
    if worst > 0.01:
        raise SystemExit(f"lm_head edits are not row scalings (worst residual {worst:.3f})")
    out["head.rows"] = changed.to(torch.int64)
    out["head.scale"] = torch.tensor(scales, dtype=torch.float32)
    print(f"lm_head: {changed.numel()} rows scaled, worst non-scale residual {worst:.4f}")
    mixer = "model.language_model.hyper_connection_mixer"
    for name, rows in (("model.language_model.embed_tokens.weight", (0, 4096)), (f"{mixer}.hc_norm.weight", None),
                       (f"{mixer}.input_mix_weight_down.weight", None), (f"{mixer}.input_mix_weight_up.weight", None)):
        if not torch.equal(base.get(name, rows), ab.get(name, rows)):
            raise SystemExit(f"{name} differs")

    meta = {"format": FORMAT, "source": str(src.name), "base": args.base_repo, "rank": str(r),
            "hidden_size": str(H), "fit": json.dumps(report)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in out.items()}, args.out, metadata=meta)
    print(f"wrote {args.out}: {len(report)} edited layers, {sum(v.numel() * v.element_size() for v in out.values()) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
