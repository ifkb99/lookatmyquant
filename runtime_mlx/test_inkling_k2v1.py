"""Unit and integration tests for Two-Tier K2V1 + Q8_0 KV caches (`k2v1`, `k2v1_disk`, `q8`, `lm2_1`) on MLX."""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime_mlx.inkling.drafter import TREE_TOPOLOGIES
from runtime_mlx.inkling.fast_kernels import (
    irht128_rows_f32,
    kv_rht128_lm_dequantize,
    kv_rht128_lm_quantize,
    make_tree_spec,
    rht128_rows_f32,
)
from runtime_mlx.inkling.k2v1_disk import DiskQ8LRUSlot
from runtime_mlx.inkling.k2v1_kernels import (
    gqa_flash_sdpa_q8_slab,
    gqa_k2v1_lru_sdpa_fast,
    gqa_k2v1_twotier_sdpa_fast,
    gqa_relpos_sdpa_q8,
    k2_lookahead_prob_score_fast,
    kv_q8_dequantize,
    kv_q8_quantize,
    merge_q8_prefill_slabs,
)
from runtime_mlx.inkling.model import Inkling2Cache, Inkling2Config
from runtime_mlx.prompt_cache_disk import DiskPromptCache


def _ref_attn_fp32(
    q_np: np.ndarray,       # [T, 24, 128]
    k_np: np.ndarray,       # [8, L, 128]
    v_np: np.ndarray,       # [8, L, 128]
    rel_st: np.ndarray,     # [T, 24, 16]
    rel_proj_t: np.ndarray, # [1024, 16]
    q_in: np.ndarray,       # [T, 2304]
    sink_w: np.ndarray,     # [24, 2304]
    q_pos0: int,
    tree_depth: np.ndarray | None = None,
    tree_mask: np.ndarray | None = None,
) -> np.ndarray:
    T = q_np.shape[0]
    L = k_np.shape[1]
    k_exp = np.repeat(k_np, 3, axis=0)
    v_exp = np.repeat(v_np, 3, axis=0)
    q_h = np.transpose(q_np, (1, 0, 2))
    scores = np.matmul(q_h, np.transpose(k_exp, (0, 2, 1))) / math.sqrt(128.0)  # [24, T, L]
    kv_base = L - T
    for t in range(T):
        qp = q_pos0 + (int(tree_depth[t]) if tree_depth is not None else t)
        for j in range(L):
            if tree_depth is not None and tree_mask is not None and j >= kv_base:
                u = j - kv_base
                if ((int(tree_mask[t]) >> u) & 1) == 0:
                    scores[:, t, j] = -1e30
                    continue
                dist = int(tree_depth[t]) - int(tree_depth[u])
            else:
                if j > qp:
                    scores[:, t, j] = -1e30
                    continue
                dist = qp - j
            if 0 <= dist < 1024:
                scores[:, t, j] += rel_st[t] @ rel_proj_t[dist]
    sinks = (q_in @ sink_w.T).T  # [24, T]
    m = np.maximum(sinks[:, :, None], np.max(scores, axis=-1, keepdims=True))
    p = np.where(scores > -1e20, np.exp(scores - m), 0.0)
    denom = np.exp(sinks - m[:, :, 0]) + np.sum(p, axis=-1)
    w = p / denom[:, :, None]
    out = np.matmul(w, v_exp)  # [24, T, 128]
    return np.transpose(out, (1, 0, 2)).reshape(T, 3072)


class TestInklingK2V1MLX(unittest.TestCase):
    def test_q8_and_lm1_quant_dequant_parity(self):
        rng = np.random.default_rng(42)
        x = rng.standard_normal((2, 8, 64, 128)).astype(np.float16)
        x_mx = mx.array(x)

        # Q8_0 parity vs numpy block-32 symmetric int8
        q_i8, sc = kv_q8_quantize(x_mx)
        xh = kv_q8_dequantize(q_i8, sc)
        mx.eval(q_i8, sc, xh)
        blk = x.astype(np.float32).reshape(-1, 32)
        sc_ref = np.maximum(np.max(np.abs(blk), axis=-1, keepdims=True) / 127.0, 1e-6).astype(np.float16)
        q_ref = np.clip(np.rint(blk / sc_ref.astype(np.float32)), -127, 127).astype(np.int8)
        xh_ref = (q_ref.astype(np.float32) * sc_ref.astype(np.float32)).astype(np.float16).reshape(x.shape)
        self.assertEqual(np.max(np.abs(np.array(sc) - sc_ref.reshape(2, 8, 64, 4))), 0.0)
        self.assertLessEqual(int(np.max(np.abs(np.array(q_i8).astype(np.int32) - q_ref.reshape(x.shape).astype(np.int32)))), 1)
        self.assertLess(float(np.max(np.abs(np.array(xh, dtype=np.float32) - xh_ref.astype(np.float32)))), 0.03)

        # LM1 L1-optimal 1-bit parity
        c1, sc1 = kv_rht128_lm_quantize(x_mx[1], 1)
        v1h = kv_rht128_lm_dequantize(c1, sc1, 1)
        mx.eval(c1, sc1, v1h)
        self.assertEqual(c1.shape, (8, 64, 16))
        self.assertEqual(sc1.shape, (8, 64, 1))
        hv_ref = np.array(rht128_rows_f32(x_mx[1].astype(mx.float32)), dtype=np.float32)
        sc1_ref = np.maximum(np.mean(np.abs(hv_ref), axis=-1, keepdims=True), 1e-6).astype(np.float16)
        hv_hat = np.where(hv_ref >= 0.0, sc1_ref.astype(np.float32), -sc1_ref.astype(np.float32))
        v1h_ref = np.array(irht128_rows_f32(mx.array(hv_hat)), dtype=np.float16)
        self.assertLess(float(np.max(np.abs(np.array(sc1, dtype=np.float32) - sc1_ref.astype(np.float32)))), 2e-3)
        self.assertLess(float(np.max(np.abs(np.array(v1h, dtype=np.float32) - v1h_ref.astype(np.float32)))), 3e-2)

    def test_q8_sdpa_and_slab_prefill_parity(self):
        rng = np.random.default_rng(7)
        L = 200
        kv_cap = 256
        kv_f16 = mx.array(rng.standard_normal((2, 8, L, 128)).astype(np.float16) * 0.5)
        q8_i8_raw, q8_sc_raw = kv_q8_quantize(kv_f16)
        q8_i8 = mx.zeros((2, 8, kv_cap, 128), dtype=mx.int8)
        q8_sc = mx.zeros((2, 8, kv_cap, 4), dtype=mx.float16)
        q8_i8[:, :, :L, :] = q8_i8_raw
        q8_sc[:, :, :L, :] = q8_sc_raw
        kv_deq = np.array(kv_q8_dequantize(q8_i8_raw, q8_sc_raw), dtype=np.float32)

        rel_proj_t = mx.array(rng.standard_normal((1024, 16)).astype(np.float16) * 0.1)
        sink_w = mx.array(rng.standard_normal((24, 2304)).astype(np.float16) * 0.02)

        # Prefill T=64 (full vs 2-slab online merge!)
        T = 64
        q_pos0 = L - T
        q = mx.array(rng.standard_normal((T, 24, 128)).astype(np.float32) * 0.5)
        rel_st = mx.array(rng.standard_normal((T, 24, 16)).astype(np.float32) * 0.2)
        q_in = mx.array(rng.standard_normal((T, 2304)).astype(np.float32) * 0.2)

        out_full = gqa_relpos_sdpa_q8(q, q8_i8, q8_sc, rel_st, rel_proj_t, q_in, sink_w, T, L, 0, q_pos0, kv_cap)
        slab0 = gqa_flash_sdpa_q8_slab(q, q8_i8_raw[:, :, :128, :], q8_sc_raw[:, :, :128, :], rel_st, rel_proj_t, T, 128, 0, q_pos0, 128)
        slab1 = gqa_flash_sdpa_q8_slab(q, q8_i8_raw[:, :, 128:L, :], q8_sc_raw[:, :, 128:L, :], rel_st, rel_proj_t, T, L - 128, 128, q_pos0, L - 128)
        out_slab = merge_q8_prefill_slabs([slab0, slab1], q_in, sink_w, T)
        ref = _ref_attn_fp32(
            np.array(q), kv_deq[0], kv_deq[1], np.array(rel_st), np.array(rel_proj_t, dtype=np.float32),
            np.array(q_in), np.array(sink_w, dtype=np.float32), q_pos0,
        )
        mx.eval(out_full, out_slab)
        self.assertLess(float(np.max(np.abs(np.array(out_full) - ref))), 4e-3)
        self.assertLess(float(np.max(np.abs(np.array(out_slab) - ref))), 4e-3)

        # Decode T=1 and tree verify T=5
        for T_d, use_tree in ((1, False), (5, True)):
            q_d = mx.array(rng.standard_normal((T_d, 24, 128)).astype(np.float32) * 0.5)
            rel_d = mx.array(rng.standard_normal((T_d, 24, 16)).astype(np.float32) * 0.2)
            qin_d = mx.array(rng.standard_normal((T_d, 2304)).astype(np.float32) * 0.2)
            if use_tree:
                ts = make_tree_spec(TREE_TOPOLOGIES["3-1"])
                td, tm = ts["depth_mx"], ts["mask_mx"]
                td_np, tm_np = np.array(td), np.array(tm)
            else:
                td = tm = td_np = tm_np = None
            out_d = gqa_relpos_sdpa_q8(q_d, q8_i8, q8_sc, rel_d, rel_proj_t, qin_d, sink_w, T_d, L, 0, L - T_d, kv_cap, tree_depth=td, tree_mask=tm)
            ref_d = _ref_attn_fp32(
                np.array(q_d), kv_deq[0], kv_deq[1], np.array(rel_d), np.array(rel_proj_t, dtype=np.float32),
                np.array(qin_d), np.array(sink_w, dtype=np.float32), L - T_d, tree_depth=td_np, tree_mask=tm_np,
            )
            mx.eval(out_d)
            self.assertLess(float(np.max(np.abs(np.array(out_d) - ref_d))), 3e-3)

    def test_k2v1_twotier_single_pass_captures_planted_peaks(self):
        rng = np.random.default_rng(123)
        L = 2048
        kv_cap = 2048
        # Build realistic peaked KV cache: random background + clustered needle tokens for every Q head
        k_np = rng.standard_normal((8, L, 128)).astype(np.float32) * 0.4
        v_np = rng.standard_normal((8, L, 128)).astype(np.float32) * 0.5
        q_np = rng.standard_normal((1, 24, 128)).astype(np.float32)
        q_np /= np.linalg.norm(q_np, axis=-1, keepdims=True) + 1e-6
        q_np *= 12.0
        for kvh in range(8):
            for g in range(3):
                for off in range(4):
                    pos = 700 + g * 8 + off
                    k_np[kvh, pos] = q_np[0, kvh * 3 + g] * 0.9
                    v_np[kvh, pos] = rng.standard_normal(128).astype(np.float32) * 2.0

        kv_f16 = mx.array(np.stack([k_np, v_np], axis=0).astype(np.float16))
        q8_i8, q8_sc = kv_q8_quantize(kv_f16)
        k2_u8, k2_sc = kv_rht128_lm_quantize(kv_f16[0], 2)
        v1_u8, v1_sc = kv_rht128_lm_quantize(kv_f16[1], 1)

        rel_st = mx.array(rng.standard_normal((1, 24, 16)).astype(np.float32) * 0.1)
        rel_proj_t = mx.array(rng.standard_normal((1024, 16)).astype(np.float16) * 0.05)
        q_in = mx.array(rng.standard_normal((1, 2304)).astype(np.float32) * 0.1)
        sink_w = mx.array(rng.standard_normal((24, 2304)).astype(np.float16) * 0.01)

        out_2t = gqa_k2v1_twotier_sdpa_fast(
            mx.array(q_np), k2_u8, k2_sc, v1_u8, v1_sc, q8_i8, q8_sc,
            rel_st, rel_proj_t, q_in, sink_w, 1, L, 0, L - 1, kv_cap, exact_threshold=512,
        )
        out_q8 = gqa_relpos_sdpa_q8(
            mx.array(q_np), q8_i8, q8_sc, rel_st, rel_proj_t, q_in, sink_w, 1, L, 0, L - 1, kv_cap,
        )
        mx.eval(out_2t, out_q8)
        a = np.array(out_2t)
        b = np.array(out_q8)
        rel_l2 = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-8))
        # Clustered needles across all 24 heads must be captured near-losslessly!
        self.assertLess(rel_l2, 5e-3, f"Two-tier K2V1 missed planted needles: rel_l2={rel_l2:.4f}")

        # Also test T=5 tree verify path!
        q5 = mx.array(np.repeat(q_np, 5, axis=0))
        rel5 = mx.array(np.repeat(np.array(rel_st), 5, axis=0))
        qin5 = mx.array(np.repeat(np.array(q_in), 5, axis=0))
        ts = make_tree_spec(TREE_TOPOLOGIES["3-1"])
        out_2t_5 = gqa_k2v1_twotier_sdpa_fast(
            q5, k2_u8, k2_sc, v1_u8, v1_sc, q8_i8, q8_sc,
            rel5, rel_proj_t, qin5, sink_w, 5, L, 0, L - 5, kv_cap,
            tree_depth=ts["depth_mx"], tree_mask=ts["mask_mx"], exact_threshold=512,
        )
        out_q8_5 = gqa_relpos_sdpa_q8(
            q5, q8_i8, q8_sc, rel5, rel_proj_t, qin5, sink_w, 5, L, 0, L - 5, kv_cap,
            tree_depth=ts["depth_mx"], tree_mask=ts["mask_mx"],
        )
        mx.eval(out_2t_5, out_q8_5)
        rel_l2_5 = float(np.linalg.norm(np.array(out_2t_5) - np.array(out_q8_5)) / (np.linalg.norm(np.array(out_q8_5)) + 1e-8))
        self.assertLess(rel_l2_5, 5e-3)

    def test_disk_lru_lookahead_rollback_tree_clone_and_prompt_cache(self):
        rng = np.random.default_rng(99)
        L = 1024
        kv_f16 = mx.array(rng.standard_normal((2, 8, L, 128)).astype(np.float16) * 0.4)
        q8_i8, q8_sc = kv_q8_quantize(kv_f16)
        k2_u8, k2_sc = kv_rht128_lm_quantize(kv_f16[0], 2)
        v1_u8, v1_sc = kv_rht128_lm_quantize(kv_f16[1], 1)

        dslot = DiskQ8LRUSlot(lru_slots=256, n_sinks=4, recent_protect=32)
        try:
            dslot.append_chunk(0, q8_i8, q8_sc, commit=True)
            self.assertEqual(dslot.disk_len, L)
            # Sinks 0..3 must be permanently pinned in slots 0..3
            self.assertEqual(list(dslot.lru_pos_np[:4]), [0, 1, 2, 3])
            self.assertEqual(list(dslot.pos_to_lru_np[:4]), [0, 1, 2, 3])

            # Lookahead prob scorer + async NVMe prefetch
            q_ap = mx.array(rng.standard_normal((24, 128)).astype(np.float32) * 0.8)
            probs = k2_lookahead_prob_score_fast(q_ap, k2_u8, k2_sc, L, L)
            mx.eval(probs)
            self.assertEqual(probs.shape, (L,))
            self.assertGreater(float(mx.max(probs)), 0.0)
            top64 = np.argpartition(-np.array(probs), 63)[:64].astype(np.int32)
            dslot.start_prefetch(top64, cur_len=L)
            lru_kv, lru_sc, lru_pos, pos_to_lru, n_lru = dslot.get_mlx_lru()
            # All 4 sinks still pinned AND all prefetched positions now resident!
            self.assertEqual(list(dslot.lru_pos_np[:4]), [0, 1, 2, 3])
            for p in top64:
                self.assertGreaterEqual(int(dslot.pos_to_lru_np[p]), 0)

            # Compare gqa_k2v1_lru_sdpa_fast against exact manual partition
            q1 = mx.array(rng.standard_normal((1, 24, 128)).astype(np.float32) * 0.5)
            rel1 = mx.array(rng.standard_normal((1, 24, 16)).astype(np.float32) * 0.2)
            rp = mx.array(rng.standard_normal((1024, 16)).astype(np.float16) * 0.05)
            qin1 = mx.array(rng.standard_normal((1, 2304)).astype(np.float32) * 0.2)
            sw = mx.array(rng.standard_normal((24, 2304)).astype(np.float16) * 0.02)
            out_lru = gqa_k2v1_lru_sdpa_fast(
                q1, k2_u8, k2_sc, v1_u8, v1_sc,
                lru_kv, lru_sc, lru_pos, n_lru, pos_to_lru,
                rel1, rp, qin1, sw, 1, L, 0, L - 1, L, dslot.lru_slots,
            )
            mx.eval(out_lru)
            # Manual exact partition reference: Q8 where pos_to_lru >= 0, K2V1 where pos_to_lru < 0
            k_q8_np = np.array(kv_q8_dequantize(q8_i8[0], q8_sc[0]), dtype=np.float32)
            v_q8_np = np.array(kv_q8_dequantize(q8_i8[1], q8_sc[1]), dtype=np.float32)
            k_k2_np = np.array(kv_rht128_lm_dequantize(k2_u8, k2_sc, 2), dtype=np.float32)
            v_v1_np = np.array(kv_rht128_lm_dequantize(v1_u8, v1_sc, 1), dtype=np.float32)
            res_mask = (dslot.pos_to_lru_np[:L] >= 0)[None, :, None]
            k_mix = np.where(res_mask, k_q8_np, k_k2_np)
            v_mix = np.where(res_mask, v_q8_np, v_v1_np)
            ref_mix = _ref_attn_fp32(
                np.array(q1), k_mix, v_mix, np.array(rel1), np.array(rp, dtype=np.float32),
                np.array(qin1), np.array(sw, dtype=np.float32), L - 1,
            )
            self.assertLess(float(np.max(np.abs(np.array(out_lru) - ref_mix))), 4e-3)

            # Rollback + tree commit + clone
            cloned = dslot.clone()
            try:
                self.assertEqual(cloned.disk_len, L)
                cloned.commit_tree(L - 5, [0, 2, 4], 5)
                self.assertEqual(cloned.disk_len, L - 2)
                si8, ssc = cloned.read_slab_mx(L - 5, 3)
                orig_i8, orig_sc = dslot.read_slab_mx(L - 5, 5)
                mx.eval(si8, orig_i8)
                self.assertTrue(np.array_equal(np.array(si8)[:, :, 1, :], np.array(orig_i8)[:, :, 2, :]))
                self.assertTrue(np.array_equal(np.array(si8)[:, :, 2, :], np.array(orig_i8)[:, :, 4, :]))
            finally:
                cloned.close()
        finally:
            dslot.close()

        # Cache lifecycle + DiskPromptCache roundtrip for k2v1 and k2v1_disk
        for mode in ("q8", "k2v1", "k2v1_disk"):
            cfg = Inkling2Config(global_kv_mode=mode)
            cache = Inkling2Cache(cfg)
            cache.lru_slots = 128
            try:
                cache.update_kv_f16(5, kv_f16[:, :, :160, :], False, layer_idx=5)
                cache.seq_len = 160
                self.assertGreater(cache.kv_bytes(), 0)
                if mode == "k2v1_disk":
                    self.assertGreater(cache.kv_disk_bytes(), 0)
                c2 = cache.clone()
                try:
                    self.assertEqual(c2.kv_len[5], 160)
                    c2.begin_spec_verify()
                    c2.update_kv_f16(5, kv_f16[:, :, 160:165, :], False, layer_idx=5)
                    c2.commit_tree_verify([0, 2, 4], 5)
                    self.assertEqual(c2.kv_len[5], 163)
                finally:
                    c2.close()

                with tempfile.TemporaryDirectory() as td:
                    from types import SimpleNamespace
                    from runtime_mlx.prompt_cache_disk import _serialize_mlx_snapshot, _restore_mlx_chain
                    fake_m = SimpleNamespace(packed_dir=Path(td), cfg=cfg, make_cache=lambda c=cfg: Inkling2Cache(c))
                    tensors, meta = _serialize_mlx_snapshot(cache, None, parent_meta=None)
                    tpath = Path(td) / "base.safetensors"
                    mx.save_safetensors(str(tpath), tensors)
                    restored, _ = _restore_mlx_chain(fake_m, [(meta, tpath)])
                    try:
                        self.assertEqual(restored.seq_len, 160)
                        self.assertEqual(restored.kv_len[5], 160)
                        if mode == "k2v1_disk":
                            self.assertIsNotNone(restored.kv_disk_lru[5])
                            self.assertEqual(restored.kv_disk_lru[5].disk_len, 160)
                        elif mode in ("q8", "k2v1"):
                            self.assertIsNotNone(restored.kv_q8_i8[5])
                    finally:
                        restored.close()
            finally:
                cache.close()


if __name__ == "__main__":
    unittest.main()
