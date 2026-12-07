"""Unit tests for the LookAtMyQuant 4-bit Turbo4 (`turbo4-packed-1`) MLX and CUDA runtimes."""
from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

import numpy as np

from runtime_mlx.runtime import detect_format, inspect_model
from runtime_mlx.turbo4.tree import preset_trees


def test_detect_and_inspect_turbo4_format():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "config.json").write_text(json.dumps({
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 2560,
                "num_hidden_layers": 32,
                "vocab_size": 248320,
            },
        }))
        (d / "manifest.json").write_text(json.dumps({
            "format": "turbo4-packed-1",
            "base_model": "Qwen/Qwen3.5-4B",
            "bits_per_weight": 4.125,
            "vocab_size": 248320,
            "default_mtp_mlx": "eagle3_v4",
            "default_mtp_cuda": "eagle3_v5",
            "default_mode_mlx": "autodyn16",
            "default_mode_cuda": "autospec32",
            "mtp_drafters": {
                "eagle3_v4": {"file": "mtp_eagle3_v4.safetensors", "prefix": "mtp_eagle3_v4"},
                "eagle3_v5": {"file": "mtp_eagle3_v5.safetensors", "prefix": "mtp_eagle3_v5"},
            },
        }))
        assert detect_format(d) == "turbo4-packed-1"
        info = inspect_model(d)
        assert info["format"] == "turbo4-packed-1"
        assert info["manifest_format"] == "turbo4-packed-1"
        assert info["base_model"] == "Qwen/Qwen3.5-4B"
        assert info["bits_per_weight"] == 4.125
        assert info["mtp_drafters"] == ["eagle3_v4", "eagle3_v5"]
        assert info["separate_lm_head"] is True


def test_suffix_lookup_and_tree_padding_contract():
    from runtime_mlx.turbo4.engine import _SuffixLookup, _tree_to_mx

    lk = _SuffixLookup()
    lk.reset([10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30, 40])
    assert lk.query(3) == [50, 60, 70]
    assert lk.query_long(min_len=4, max_len=31) == [50, 60, 70, 80, 10, 20, 30, 40]

    trees = preset_trees()
    for name in ("tree_12_4br_d3", "tree_16_4br", "tree_16_d6", "tree_16_d7", "tree_16_d9", "chain_L8", "chain_L15"):
        d = _tree_to_mx(trees[name])
        assert int(d["node_depth"].shape[0]) == 16
        assert int(d["anc_mask"].shape[0]) == 16
        assert int(d["node_anc3"].shape[0]) == 16
        assert d["M"] + d["pad"] == 16
    d31 = _tree_to_mx(trees["chain_L31"])
    assert d31["M"] == 32 and d31["pad"] == 0


def test_mlx_metal4_and_dynamic_tree_parity():
    try:
        import mlx.core as mx
    except ImportError:
        return
    from runtime_mlx.turbo4.metal import (
        has_metal4_mpp,
        m5_beam_expand_step,
        m5_build_dynamic_tree,
        m5_hw_i4_lm_argmax,
        m5_hw_i4_mm,
        m5_rmsnorm_rht128,
        m5_silu_mul_rht128_split,
        m5_topk4_logp_shortlist_f16,
        pack_mlx_qmv,
        tile_pack_hw_i4,
    )

    rng = np.random.default_rng(123)
    N, K = 320, 256
    q_u4 = rng.integers(0, 16, size=(N, K), dtype=np.int32)
    q_pack = (q_u4[:, 0::2] | (q_u4[:, 1::2] << 4)).astype(np.uint8)
    s_np = (rng.standard_normal((N, K // 128)) * 0.05).astype(np.float16)
    X_np = (rng.standard_normal((16, K)) * 0.4).astype(np.float16)

    W_ref = (q_u4 - 8).astype(np.float32) * np.repeat(s_np.astype(np.float32), 128, axis=1)
    Y_ref = X_np.astype(np.float32) @ W_ref.T

    # 1. Universal MLX QMV fallback path (M1-M5)
    qmv = pack_mlx_qmv(q_pack, s_np)
    X16 = mx.array(X_np)
    y_qmv = mx.quantized_matmul(X16, *qmv, transpose=True, group_size=128, bits=4)
    mx.eval(y_qmv)
    assert float(np.max(np.abs(np.array(y_qmv.astype(mx.float32)) - Y_ref))) < 1e-2

    # 2. Apple M5 Metal 4 HW-INT4 bitwise M=1 == M=16 == M=32 invariance
    if has_metal4_mpp():
        pk = tile_pack_hw_i4(q_pack, s_np, N_tile=32)
        X1 = mx.array(X_np[:1])
        X32_np = np.concatenate([X_np, (rng.standard_normal((16, K)) * 0.4).astype(np.float16)], axis=0)
        Y32_ref = X32_np.astype(np.float32) @ W_ref.T
        X32 = mx.array(X32_np)
        y1 = m5_hw_i4_mm(X1, pk, N_tile=32, sg=1, splits=1, T_tile=16)
        y16 = m5_hw_i4_mm(X16, pk, N_tile=32, sg=1, splits=1, T_tile=16)
        y32 = m5_hw_i4_mm(X32, pk, N_tile=32, sg=1, splits=1, T_tile=32)
        pk_lm = tile_pack_hw_i4(q_pack, s_np, N_tile=128)
        arg1 = m5_hw_i4_lm_argmax(X1, pk_lm, N_tile=128, sg=2, T_tile=16)
        arg16 = m5_hw_i4_lm_argmax(X16, pk_lm, N_tile=128, sg=2, T_tile=16)
        arg32 = m5_hw_i4_lm_argmax(X32, pk_lm, N_tile=128, sg=2, T_tile=32)
        mx.eval(y1, y16, y32, arg1, arg16, arg32)
        assert bool(mx.array_equal(y1[0], y16[0]).item())
        assert bool(mx.array_equal(y16, y32[:16]).item())
        assert int(arg1[0].item()) == int(arg16[0].item())
        assert list(np.array(arg16)) == list(np.argmax(Y_ref, axis=1))
        assert list(np.array(arg32)) == list(np.argmax(Y32_ref, axis=1))

    # 3. RMSNorm + RHT-128 & SiLU*up + RHT-128
    x_bf = mx.array(rng.standard_normal((2, 2560)).astype(np.float32)).astype(mx.bfloat16)
    h_rht = m5_rmsnorm_rht128(x_bf, mx.zeros((2560,), dtype=mx.bfloat16), mx.ones((2560,), dtype=mx.float32))
    act = m5_silu_mul_rht128_split(mx.ones((2, 18432), dtype=mx.float16), mx.ones((9216,), dtype=mx.float32), splits=1)
    mx.eval(h_rht, act)
    assert h_rht.shape == (2, 2560) and act.shape == (2, 9216)

    # 4. On-GPU dynamic beam tree builder invariants (M=16, B_max=5)
    V_sl = 16384
    lg_np = (rng.standard_normal((4, V_sl)) * 2.5).astype(np.float16)
    lg_np[0, 1234] = np.float16(18.0)
    sl_ids_np = np.arange(1000, 1000 + V_sl, dtype=np.int32)
    tk4_mx, lp4_mx = m5_topk4_logp_shortlist_f16(mx.array(lg_np), mx.array(sl_ids_np))
    pool_t = [tk4_mx[0]]
    pool_p = [mx.zeros((4,), dtype=mx.int32)]
    pool_l = [lp4_mx[0]]
    b_pid = mx.array([1, 2, 3, 4], dtype=mx.int32)
    b_lp = lp4_mx[0]
    b_msk = mx.array([1, 2, 4, 8], dtype=mx.uint32)
    for lv in range(5):
        lt, lp_p, ll, _, _, b_pid, b_lp, b_msk = m5_beam_expand_step(
            b_pid, b_lp, b_msk, tk4_mx, lp4_mx, pool_off=4 + lv * 16, slot_off=(lv + 1) * 4,
        )
        pool_t.append(lt)
        pool_p.append(lp_p)
        pool_l.append(ll)
    dtok, pnodes, pwr, anc3, ndepth, amask, tchild = m5_build_dynamic_tree(
        mx.array([999], dtype=mx.int32),
        mx.concatenate(pool_t, axis=0),
        mx.concatenate(pool_p, axis=0),
        mx.concatenate(pool_l, axis=0),
        M_tree=16, B_max=5, T_max=10, max_deg=8,
    )
    mx.eval(dtok, pnodes, pwr, anc3, ndepth, amask, tchild)
    pn_np, pw_np, ch_np, dp_np, am_np = np.array(pnodes), np.array(pwr), np.array(tchild), np.array(ndepth), np.array(amask)
    assert int(dtok[0].item()) == 999
    assert int(dp_np[0]) == 0 and int(am_np[0]) == 1
    owned = [int(pn_np[b, t]) for b in range(5) for t in range(10) if pw_np[b, t] == 1 and pn_np[b, t] >= 0]
    assert len(owned) == len(set(owned)) and owned[0] == 0 and len(owned) >= 12
    for u in range(16):
        for d in range(8):
            ch = int(ch_np[u, d])
            if ch >= 0:
                assert ch > u and int(dp_np[ch]) == int(dp_np[u]) + 1
                assert (int(am_np[ch]) & (1 << u)) != 0 and (int(am_np[ch]) & (1 << ch)) != 0


def test_linux_cuda_imports_without_mlx():
    """Verify runtime_mlx.turbo4.tree and runtime_mlx.cli never require mlx on Linux CUDA hosts."""
    import subprocess
    import sys

    root = str(Path(__file__).resolve().parents[1])
    code = (
        "import sys; sys.modules['mlx'] = None; sys.modules['mlx.core'] = None; "
        "from runtime_mlx.turbo4.tree import preset_trees; "
        "from runtime_mlx.cli import build_parser; "
        "assert 'chain_L31' in preset_trees(); "
        "build_parser()"
    )
    subprocess.check_call([sys.executable, "-B", "-c", code], env={"PYTHONPATH": root})


def test_cuda_nvrtc_static_guards():
    """Verify CUDA NVRTC kernels avoid undeclared <stdint.h> types and S_reg partial-unroll spills."""
    cuda_dir = Path(__file__).resolve().parents[1] / "runtime_cuda" / "turbo4"
    for fname in ("deltanet.py", "fullattn.py"):
        src = (cuda_dir / fname).read_text()
        m = re.search(r'_TURBO_\w+_SRC\s*=\s*r"""(.*?)"""', src, re.S)
        assert m, f"Missing CUDA source block in {fname}"
        cu = m.group(1)
        for bad_ty in ("uint8_t", "int8_t", "int16_t", "int32_t", "int64_t"):
            assert not re.search(rf"\b{bad_ty}\b", cu), f"{fname}: undeclared NVRTC type `{bad_ty}`"
        assert not re.search(r"#pragma\s+unroll\s+\d+\s*\n\s*for\s*\([^\n]*\)\s*\{[^}]*S_reg", cu), (
            f"{fname}: partial `#pragma unroll N` on `S_reg` forces local-memory spill"
        )


if __name__ == "__main__":
    import unittest

    suite = unittest.TestSuite(unittest.FunctionTestCase(fn) for name, fn in globals().items() if name.startswith("test_"))
    raise SystemExit(not unittest.TextTestRunner().run(suite).wasSuccessful())
