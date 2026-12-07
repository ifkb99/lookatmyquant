"""CUDA Triton unit tests for JetBrains-style two-tier K2V1 + Q8_0 host/VRAM KV cache."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("CUDA device required", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime_cuda.inkling.attention import (  # noqa: E402
    decode_attention_k2v1_twotier,
    decode_attention_lm,
    k2_lookahead_prob_score,
    merge_q8_prefill_slabs_cuda,
    prefill_attention_q8_slab_online,
)
from runtime_cuda.inkling.conv import (  # noqa: E402
    LM2_LEVELS,
    kv_conv_quant_k2v1_,
    kv_conv_write_lm_,
    lm_bytes_per_head,
    parse_kv_mode,
)
from runtime_cuda.inkling.k2v1_cache import CudaK2V1Slot, SharedPrefillSlabs  # noqa: E402


def _fwht128_torch(x: torch.Tensor) -> torch.Tensor:
    y = x.float().reshape(*x.shape[:-1], 128)
    for step in (1, 2, 4, 8, 16, 32, 64):
        y = y.reshape(*x.shape[:-1], 128 // (2 * step), 2, step)
        a, b = y[..., 0, :], y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape[:-1], 128)
    return y * (1.0 / math.sqrt(128.0))


def _dequant_q8_token_major(q8_kv: torch.Tensor, q8_sc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # q8_kv: [L, 2, Hkv, D], q8_sc: [L, 2, Hkv, D//32] -> k, v: [Hkv, L, D] float32
    L, _, Hkv, D = q8_kv.shape
    f = q8_kv.float().reshape(L, 2, Hkv, D // 32, 32) * q8_sc.float().unsqueeze(-1)
    f = f.reshape(L, 2, Hkv, D)
    return f[:, 0].permute(1, 0, 2).contiguous(), f[:, 1].permute(1, 0, 2).contiguous()


def _dequant_k2_v1_rot(
    k2_buf: torch.Tensor,
    k2_sc: torch.Tensor,
    v1_buf: torch.Tensor,
    v1_sc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # k2_buf: [Hkv, L, 32] uint8, v1_buf: [Hkv, L, 16] uint8 -> rotated float32 [Hkv, L, 128]
    dev = k2_buf.device
    lut2 = torch.tensor(LM2_LEVELS, dtype=torch.float32, device=dev)
    k_u = k2_buf.to(torch.int32)
    k_idx = torch.stack([(k_u >> 0) & 3, (k_u >> 2) & 3, (k_u >> 4) & 3, (k_u >> 6) & 3], dim=-1).reshape(
        k2_buf.shape[0], k2_buf.shape[1], 128
    )
    k_rot = lut2[k_idx] * k2_sc.float().unsqueeze(-1)

    v_u = v1_buf.to(torch.int32)
    v_bits = torch.stack([(v_u >> b) & 1 for b in range(8)], dim=-1).reshape(v1_buf.shape[0], v1_buf.shape[1], 128)
    v_rot = torch.where(v_bits != 0, 1.0, -1.0) * v1_sc.float().unsqueeze(-1)
    return k_rot, v_rot


def _q8_quant_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # x: [..., 128] float32
    g = x.reshape(*x.shape[:-1], 4, 32)
    sc = (g.abs().amax(dim=-1) / 127.0).clamp(min=1e-8).half()
    q = torch.round(g / sc.float().unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    return q.reshape(*x.shape[:-1], 128), sc


def test_parse_kv_mode_and_lm1_parity():
    assert parse_kv_mode("lm2_1") == ("lm", 2, 1)
    assert parse_kv_mode("k2v1") == ("k2v1", 2, 1)
    assert lm_bytes_per_head(128, 1) == 16
    assert lm_bytes_per_head(128, 2) == 32

    torch.manual_seed(7)
    H, Hkv, D, L, ext = 24, 8, 128, 64, 1024
    dev = torch.device("cuda")
    rht_s = (torch.randint(0, 2, (D,), device=dev).float() * 2.0 - 1.0).contiguous()
    k_raw = torch.randn(L, Hkv * D, device=dev) * 0.5
    v_raw = torch.randn(L, Hkv * D, device=dev) * 0.5
    wk = torch.randn(4, Hkv * D, device=dev) * 0.2
    wv = torch.randn(4, Hkv * D, device=dev) * 0.2
    pk = torch.zeros(3, Hkv * D, device=dev)
    pv = torch.zeros(3, Hkv * D, device=dev)
    k_buf = torch.zeros(Hkv, L, 32, dtype=torch.uint8, device=dev)
    k_sc = torch.zeros(Hkv, L, dtype=torch.float16, device=dev)
    v_buf = torch.zeros(Hkv, L, 16, dtype=torch.uint8, device=dev)
    v_sc = torch.zeros(Hkv, L, dtype=torch.float16, device=dev)
    pos = torch.arange(L, dtype=torch.int32, device=dev)

    kv_conv_write_lm_(
        k_raw, v_raw, pk, pv, k_buf, k_sc, v_buf, v_sc, pos,
        22.6, 1e-6, Hkv, w_k=wk, w_v=wv, k_bits=2, v_bits=1, rht_signs=rht_s,
    )

    # Check fused kv_conv_quant_k2v1_ produces identical K2V1 and accurate Q8_0
    pk2 = torch.zeros(3, Hkv * D, device=dev)
    pv2 = torch.zeros(3, Hkv * D, device=dev)
    q8_kv, q8_sc, k2_c, k2s_c, v1_c, v1s_c = kv_conv_quant_k2v1_(
        k_raw, v_raw, pk2, pv2, 22.6, 1e-6, Hkv, w_k=wk, w_v=wv, rht_signs=rht_s,
    )
    assert torch.equal(k2_c, k_buf)
    assert torch.equal(v1_c, v_buf)
    assert (k2s_c.float() - k_sc.float()).abs().max().item() <= 1e-3
    assert (v1s_c.float() - v_sc.float()).abs().max().item() <= 1e-3
    assert (pk - pk2).abs().max().item() == 0.0
    assert (pv - pv2).abs().max().item() == 0.0

    # Check decode_attention_lm with k_bits=2, v_bits=1 matches explicit FP32 reference
    q = torch.randn(H, D, device=dev)
    rel = torch.randn(H, ext, device=dev) * 0.2
    sink = torch.randn(H, device=dev)
    q_pos = torch.tensor([L - 1], dtype=torch.int32, device=dev)
    got = decode_attention_lm(
        q, k_buf, k_sc, v_buf, v_sc, rel, sink, q_pos, 0, ext,
        k_bits=2, v_bits=1, rht_signs=rht_s,
    )
    k_rot, v_rot = _dequant_k2_v1_rot(k_buf, k_sc, v_buf, v_sc)
    q_rot = _fwht128_torch(q * rht_s)
    k_rep = k_rot.repeat_interleave(H // Hkv, dim=0)
    v_rep = v_rot.repeat_interleave(H // Hkv, dim=0)
    dist = (L - 1) - torch.arange(L, device=dev)
    sc = (q_rot[:, None, :] * k_rep).sum(dim=-1) * (1.0 / math.sqrt(D)) + rel[:, dist]
    all_s = torch.cat([sc, sink[:, None]], dim=-1)
    w = torch.softmax(all_s, dim=-1)[:, :L]
    want_rot = (w[:, :, None] * v_rep).sum(dim=1)
    want = _fwht128_torch(want_rot) * rht_s
    err = (got.float() - want).abs().max().item()
    assert err < 2e-3, f"lm2_1 decode max_err={err}"


def test_q8_slab_prefill_matches_reference():
    torch.manual_seed(11)
    H, Hkv, D, ext = 24, 8, 128, 1024
    L, T = 5000, 384
    dev = torch.device("cuda")
    k_f = torch.randn(L, Hkv, D, device=dev) * 0.5
    v_f = torch.randn(L, Hkv, D, device=dev) * 0.5
    k_i8, k_sc = _q8_quant_ref(k_f)
    v_i8, v_sc = _q8_quant_ref(v_f)
    q8_kv = torch.stack([k_i8, v_i8], dim=1).contiguous()  # [L, 2, Hkv, D]
    q8_sc = torch.stack([k_sc, v_sc], dim=1).contiguous()  # [L, 2, Hkv, 4]

    q = torch.randn(T, H, D, device=dev) * 0.7
    rel = torch.randn(T, H, ext, device=dev) * 0.2
    sink = torch.randn(T, H, device=dev)
    q_pos = torch.arange(L - T, L, dtype=torch.int32, device=dev)

    # Split across 3 slabs (2048 + 2568 + 384 = 5000)
    slabs = []
    for s0, s1 in ((0, 2048), (2048, L - T), (L - T, L)):
        slabs.append(
            prefill_attention_q8_slab_online(
                q, q8_kv[s0:s1], q8_sc[s0:s1], rel, q_pos, s1 - s0, s0, ext,
            )
        )
    got = merge_q8_prefill_slabs_cuda(slabs, sink)

    # Exact FP32 reference over dequantized Q8_0
    kd, vd = _dequant_q8_token_major(q8_kv, q8_sc)
    kd_r = kd.repeat_interleave(H // Hkv, dim=0)  # [H, L, D]
    vd_r = vd.repeat_interleave(H // Hkv, dim=0)
    k_pos = torch.arange(L, device=dev)
    dist = q_pos.long()[:, None] - k_pos[None, :]  # [T, L]
    causal = dist >= 0
    in_r = causal & (dist < ext)
    scores = torch.einsum("thd,hld->thl", q.float(), kd_r) * (1.0 / math.sqrt(D))
    idx = dist.clamp(0, ext - 1)
    rel_gather = rel.gather(2, idx[:, None, :].expand(T, H, L))
    scores = scores + torch.where(in_r[:, None, :], rel_gather, 0.0)
    scores = scores.masked_fill(~causal[:, None, :], float("-inf"))
    all_s = torch.cat([scores, sink[:, :, None].float()], dim=-1)
    w = torch.softmax(all_s, dim=-1)[:, :, :L]
    want = torch.einsum("thl,hld->thd", w, vd_r)
    err = (got.float() - want).abs().max().item()
    assert err < 2e-3, f"q8 slab prefill max_err={err}"


def test_k2_lookahead_prob_score_parity():
    torch.manual_seed(17)
    H, Hkv, D, L = 24, 8, 128, 1500
    dev = torch.device("cuda")
    rht_s = (torch.randint(0, 2, (D,), device=dev).float() * 2.0 - 1.0).contiguous()
    k2_buf = torch.randint(0, 256, (Hkv, L, 32), dtype=torch.uint8, device=dev)
    k2_sc = (torch.rand(Hkv, L, device=dev) * 0.5 + 0.1).half()
    q = torch.randn(H, D, device=dev) * 1.2

    got = k2_lookahead_prob_score(q, k2_buf, k2_sc, L, rht_signs=rht_s)

    k_rot, _ = _dequant_k2_v1_rot(k2_buf, k2_sc, torch.zeros(Hkv, L, 16, dtype=torch.uint8, device=dev), k2_sc)
    q_rot = _fwht128_torch(q * rht_s)
    k_rep = k_rot.repeat_interleave(H // Hkv, dim=0)
    sc = (q_rot[:, None, :] * k_rep).sum(dim=-1) * (1.0 / math.sqrt(D))
    probs = torch.softmax(sc, dim=-1)
    want = probs.amax(dim=0)
    err = (got.float() - want).abs().max().item()
    assert err < 1e-4, f"lookahead prob score max_err={err}"


@pytest.mark.parametrize("mode", ["decode_t1", "spec_linear_t4", "spec_tree_t5"])
def test_decode_attention_k2v1_twotier_exact_hybrid_parity(mode):
    torch.manual_seed(23)
    H, Hkv, D, ext, dr = 24, 8, 128, 1024, 16
    L_base = 1200
    dev = torch.device("cuda")
    rht_s = (torch.randint(0, 2, (D,), device=dev).float() * 2.0 - 1.0).contiguous()

    if mode == "decode_t1":
        T = 1
        tree_depth = None
        tree_anc = None
        L_cur = L_base + 1
        base_pos = torch.tensor([L_base], dtype=torch.int32, device=dev)
    elif mode == "spec_linear_t4":
        T = 4
        tree_depth = None
        tree_anc = None
        L_cur = L_base + T
        base_pos = torch.tensor([L_base], dtype=torch.int32, device=dev)
    else:
        # 5-node tree: 0 -> 1 -> 2, 0 -> 3 -> 4
        T = 5
        L_cur = L_base + T
        base_pos = torch.tensor([L_base], dtype=torch.int32, device=dev)
        tree_depth = torch.tensor([0, 1, 2, 1, 2], dtype=torch.int32, device=dev)
        tree_anc = torch.tensor([0b00001, 0b00011, 0b00111, 0b01001, 0b11001], dtype=torch.int32, device=dev)

    # Build synthetic K, V -> Q8_0 + K2V1
    k_f = torch.randn(L_cur, Hkv, D, device=dev) * 0.5
    v_f = torch.randn(L_cur, Hkv, D, device=dev) * 0.5
    # Plant strong peaks at a few historical positions inside LRU
    lru_hot = [0, 1, 2, 3, 55, 200, 610, 999] + list(range(L_base - 64, L_cur))
    lru_hot = sorted(set(lru_hot))
    lru_slots = 512
    k_i8, k_sc = _q8_quant_ref(k_f)
    v_i8, v_sc = _q8_quant_ref(v_f)
    q8_kv = torch.stack([k_i8, v_i8], dim=1).contiguous()
    q8_sc = torch.stack([k_sc, v_sc], dim=1).contiguous()

    # Quantize K2V1 directly via kv_conv_quant_k2v1_ using identity tap [0, 0, 0, 1]
    wk = torch.zeros(4, Hkv * D, device=dev)
    wk[3] = 1.0
    pk = torch.zeros(3, Hkv * D, device=dev)
    pv = torch.zeros(3, Hkv * D, device=dev)
    q8_kv2, q8_sc2, k2_buf, k2_sc, v1_buf, v1_sc = kv_conv_quant_k2v1_(
        k_f.reshape(L_cur, -1), v_f.reshape(L_cur, -1), pk, pv, 100.0, 1e-6, Hkv,
        w_k=wk, w_v=wk, rht_signs=rht_s,
    )
    q8_kv, q8_sc = q8_kv2, q8_sc2

    # Populate LRU tensors
    lru_kv = torch.zeros(lru_slots, 2, Hkv, D, dtype=torch.int8, device=dev)
    lru_sc = torch.zeros(lru_slots, 2, Hkv, D // 32, dtype=torch.float16, device=dev)
    lru_pos = torch.full((lru_slots,), -1, dtype=torch.int32, device=dev)
    pos_to_lru = torch.full((L_cur + 16,), -1, dtype=torch.int16, device=dev)
    for si, p in enumerate(lru_hot):
        lru_kv[si] = q8_kv[p]
        lru_sc[si] = q8_sc[p]
        lru_pos[si] = p
        pos_to_lru[p] = si
    n_lru_used = len(lru_hot)

    q = torch.randn(T, H, D, device=dev) * 0.8
    rel_st = torch.randn(T, H, dr, device=dev) * 0.2
    proj = torch.randn(dr, ext, device=dev) * 0.2
    sink = torch.randn(T, H, device=dev)

    got = decode_attention_k2v1_twotier(
        q, lru_kv, lru_sc, lru_pos, n_lru_used,
        k2_buf, k2_sc, v1_buf, v1_sc, pos_to_lru,
        rel_st, sink, base_pos, L_cur, ext,
        proj=proj, rht_signs=rht_s,
        tree_depth=tree_depth, tree_anc=tree_anc,
    )

    # Exact hybrid FP32 reference: Q8_0 for p in lru_hot, K2V1 for p not in lru_hot
    k_q8, v_q8 = _dequant_q8_token_major(q8_kv, q8_sc)
    k_rot, v_rot = _dequant_k2_v1_rot(k2_buf, k2_sc, v1_buf, v1_sc)
    k_k2 = _fwht128_torch(k_rot) * rht_s
    v_v1 = _fwht128_torch(v_rot) * rht_s
    in_lru = pos_to_lru[:L_cur] >= 0
    k_hyb = torch.where(in_lru[None, :, None], k_q8, k_k2).repeat_interleave(H // Hkv, dim=0)
    v_hyb = torch.where(in_lru[None, :, None], v_q8, v_v1).repeat_interleave(H // Hkv, dim=0)
    rel_logits = torch.einsum("thr,re->the", rel_st, proj)

    want = torch.zeros(T, H, D, device=dev)
    for t in range(T):
        if tree_depth is None:
            q_p = L_base + t
            valid = torch.arange(L_cur, device=dev) <= q_p
            dist = q_p - torch.arange(L_cur, device=dev)
        else:
            q_p = L_base + int(tree_depth[t].item())
            anc = int(tree_anc[t].item())
            j = torch.arange(L_cur, device=dev)
            is_pre = j < L_base
            node_i = (j - L_base).clamp(0, T - 1)
            in_anc = ((anc >> node_i) & 1) != 0
            valid = is_pre | ((j >= L_base) & in_anc)
            k_logical = torch.where(is_pre, j, L_base + tree_depth[node_i])
            dist = q_p - k_logical
        sc = torch.einsum("hd,hld->hl", q[t].float(), k_hyb) * (1.0 / math.sqrt(D))
        in_r = valid & (dist >= 0) & (dist < ext)
        sc = sc + torch.where(in_r[None, :], rel_logits[t][:, dist.clamp(0, ext - 1)], 0.0)
        sc = sc.masked_fill(~valid[None, :], float("-inf"))
        all_s = torch.cat([sc, sink[t][:, None].float()], dim=-1)
        w = torch.softmax(all_s, dim=-1)[:, :L_cur]
        want[t] = torch.einsum("hl,hld->hd", w, v_hyb)

    err = (got.float() - want).abs().max().item()
    assert err < 2.5e-3, f"mode={mode} twotier hybrid max_err={err}"


def test_cuda_k2v1_slot_lifecycle_sinks_prefetch_offload_tree_snapshot():
    torch.manual_seed(31)
    dev = torch.device("cuda")
    Hkv, D = 8, 128
    slot = CudaK2V1Slot(
        capacity=2048, n_kv=Hkv, head_dim=D, device=dev,
        lru_slots=64, n_sinks=4, prefetch_topk=16, recent_protect=8,
    )
    copy_s = torch.cuda.Stream(device=dev)

    # Offload during prefill, append 200 tokens, then restore
    slot.offload_k2v1_for_prefill()
    assert slot.offloaded_prefill
    assert slot.vram_bytes() == 0

    L = 200
    q8_kv = torch.randint(-120, 120, (L, 2, Hkv, D), dtype=torch.int8, device=dev)
    q8_sc = (torch.rand(L, 2, Hkv, D // 32, device=dev) * 0.5 + 0.05).half()
    k2 = torch.randint(0, 256, (Hkv, L, 32), dtype=torch.uint8, device=dev)
    k2s = (torch.rand(Hkv, L, device=dev) * 0.5 + 0.05).half()
    v1 = torch.randint(0, 256, (Hkv, L, 16), dtype=torch.uint8, device=dev)
    v1s = (torch.rand(Hkv, L, device=dev) * 0.5 + 0.05).half()
    slot.append_chunk(0, q8_kv, q8_sc, k2, k2s, v1, v1s, update_lru=False, commit=True)
    assert slot.kv_len == L
    assert slot.vram_bytes() == 0

    slot.restore_k2v1_after_prefill()
    assert not slot.offloaded_prefill
    assert slot.vram_bytes() > 0
    # Sinks 0..3 must be pinned in LRU slots 0..3
    assert list(slot.lru_pos_np[:4]) == [0, 1, 2, 3]
    assert slot.n_lru_used == 64

    # Heavy prefetch waves should never evict sinks 0..3
    for wave in range(4):
        cands = np.arange(10 + wave * 16, 10 + (wave + 1) * 16, dtype=np.int32)
        slot.start_prefetch(cands, cur_len=L, copy_stream=copy_s)
        slot.finish_prefetch()
        assert list(slot.lru_pos_np[:4]) == [0, 1, 2, 3]
        for p in cands:
            s_idx = int(slot.pos_to_lru_np[p])
            assert s_idx >= 4
            assert torch.equal(slot.lru_kv[s_idx], q8_kv[p])
            assert torch.equal(slot.lru_sc[s_idx], q8_sc[p])

    # Snapshot + restore round trip
    snap = slot.snapshot_cpu(L)
    slot2 = CudaK2V1Slot(
        capacity=2048, n_kv=Hkv, head_dim=D, device=dev,
        lru_slots=64, n_sinks=4, prefetch_topk=16, recent_protect=8,
    )
    slot2.restore_from_snapshot(snap)
    assert slot2.kv_len == L
    assert torch.equal(slot2.k2_buf[:, :L], k2)
    assert torch.equal(slot2.v1_buf[:, :L], v1)
    assert list(slot2.lru_pos_np[:4]) == [0, 1, 2, 3]

    # Speculative tree verify commit (non-contiguous path [0, 3, 4])
    q8_t = torch.randint(-120, 120, (5, 2, Hkv, D), dtype=torch.int8, device=dev)
    q8s_t = (torch.rand(5, 2, Hkv, D // 32, device=dev) * 0.5 + 0.05).half()
    k2_t = torch.randint(0, 256, (Hkv, 5, 32), dtype=torch.uint8, device=dev)
    k2s_t = (torch.rand(Hkv, 5, device=dev) * 0.5 + 0.05).half()
    v1_t = torch.randint(0, 256, (Hkv, 5, 16), dtype=torch.uint8, device=dev)
    v1s_t = (torch.rand(Hkv, 5, device=dev) * 0.5 + 0.05).half()
    slot.append_chunk(L, q8_t, q8s_t, k2_t, k2s_t, v1_t, v1s_t, update_lru=True, commit=False)
    slot.commit_tree(L, [0, 3, 4])
    assert slot.kv_len == L + 3
    torch.cuda.current_stream(dev).synchronize()
    for dst_i, src_i in enumerate([0, 3, 4]):
        assert torch.equal(slot.host_q8_kv[L + dst_i], q8_t[src_i].cpu())
        assert torch.equal(slot.k2_buf[:, L + dst_i], k2_t[:, src_i])
        assert torch.equal(slot.v1_buf[:, L + dst_i], v1_t[:, src_i])

    # SharedPrefillSlabs ensure/release check
    slabs = SharedPrefillSlabs(Hkv, D, 4096, dev)
    kv_p, sc_p = slabs.ensure(2048)
    assert kv_p[0].shape == (2048, 2, Hkv, D)
    assert sc_p[0].shape == (2048, 2, Hkv, D // 32)
    slabs.release()
    assert slabs._kv is None
