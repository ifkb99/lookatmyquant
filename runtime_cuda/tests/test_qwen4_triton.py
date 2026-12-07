"""GPU checks for the fused Qwen4 Triton kernels: sparse-gather attention and the GatedDeltaNet prefill recurrence.

Everything that needs CUDA and Triton is skipped where either is missing. Attention results are compared with a
brute-force float64 oracle that applies a dense `[B, T, cap]` mask, at FP32 output (`< 1e-4`) and BF16 output
(`< 2e-3`). Cache rows past the context are filled with NaN so that any read of a masked token fails the test.
"""
from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from runtime_cuda.qwen4 import triton_kernels as tk
from runtime_cuda.qwen4.attention import attend, select_qsa_groups

DEV = "cuda"
GPU = torch.cuda.is_available() and tk.HAS_TRITON
NEEDS_GPU = unittest.skipUnless(GPU, "needs CUDA and Triton")
MODES = {"bf16": 0, "q8_0": 1, "q4_0": 2}
FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "test_qwen4_runtime.py"
STAGED_ENV = "LAMQ_QWEN4_HOST_KV_STAGED"
RING_CAP = 4096
SPLITS_ENV = "LAMQ_QWEN4_ATTN_SPLITS"


def quantize(x: torch.Tensor, mode_id: int):
    """Reference encoder written from the storage layout, independent of the runtime's own."""
    if mode_id == 0:
        return x.to(torch.bfloat16), None
    limit = 127 if mode_id == 1 else 7
    blocks = x.float().unflatten(-1, (-1, 32))
    scale = blocks.abs().amax(dim=-1).clamp_min(1e-8) / limit
    q = (blocks / scale.unsqueeze(-1)).round().clamp(-limit, limit).flatten(-2)
    if mode_id == 2:
        q = (q + 8).to(torch.uint8)
        return q[..., 0::2] | (q[..., 1::2] << 4), scale.half()
    return q.to(torch.int8), scale.half()


def dequantize(buf: torch.Tensor, scale: torch.Tensor | None, mode_id: int) -> torch.Tensor:
    """The exact FP32 values a stored row stands for."""
    if mode_id == 0:
        return buf.float()
    if mode_id == 2:
        buf = torch.stack(((buf & 15).to(torch.int16) - 8, (buf >> 4).to(torch.int16) - 8), dim=-1).flatten(-2)
    return (buf.float().unflatten(-1, (-1, 32)) * scale.float().unsqueeze(-1)).flatten(-2)


def poison(buf: torch.Tensor, scale: torch.Tensor | None, start: int) -> None:
    """Make every row from `start` on decode to NaN."""
    if scale is None:
        buf[:, :, start:] = float("nan")
    else:
        buf[:, :, start:] = 127 if buf.dtype == torch.int8 else 255
        scale[:, :, start:] = float("nan")


def oracle(q, k, v, top_g, pos, scale, gs, *, valid_groups=None, tail_base=None, dense=False):
    """Float64 attention under a dense token mask. `k` and `v` hold clean dequantized rows `[B, H_kv, n, D]`."""
    B, H, T, D = q.shape
    h_kv, n = k.shape[1], k.shape[2]
    pos = pos.long()
    if dense:
        mask = torch.arange(n, device=q.device) <= pos[:, None]
        mask = mask.expand(B, T, n)
    else:
        done = (pos + 1) // gs
        offs = torch.arange(gs, device=q.device)
        # Column n collects every token the kernel must skip.
        count = torch.zeros((B, T, n + 1), dtype=torch.int64, device=q.device)
        g = torch.broadcast_to(top_g, (B, T, top_g.shape[-1])).long()
        ok = (g >= 0) & (g < done[None, :, None]) if valid_groups is None else torch.broadcast_to(valid_groups, g.shape) & (g >= 0)
        tok = g[..., None] * gs + offs
        ok = ok[..., None] & (tok < n)
        count.scatter_add_(2, torch.where(ok, tok, n).flatten(2), torch.ones_like(tok).flatten(2))
        base = (done * gs).expand(B, T) if tail_base is None else torch.broadcast_to(tail_base, (B, T)).long()
        tok = base[..., None] + offs
        ok = (offs < ((pos + 1) % gs)[:, None]) & (tok < n)
        count.scatter_add_(2, torch.where(ok, tok, n), torch.ones_like(tok))
        assert int(count[..., :n].max()) <= 1, "a test selection repeats a token"
        mask = count[..., :n] > 0
    q5 = q.double().reshape(B, h_kv, H // h_kv, T, D)
    out = torch.empty((B, h_kv, H // h_kv, T, D), dtype=torch.float64, device=q.device)
    for t in range(0, T, 16):
        part = slice(t, t + 16)
        logits = torch.einsum("bhrtd,bhnd->bhrtn", q5[:, :, :, part], k.double()) * scale
        logits = logits.masked_fill(~mask[:, None, None, part], -torch.inf)
        # A query with no token to attend to is defined to return zeros.
        probs = torch.nan_to_num(logits.softmax(dim=-1), nan=0.0)
        out[:, :, :, part] = torch.einsum("bhrtn,bhnd->bhrtd", probs, v.double())
    return out.reshape(B, H, T, D)


def select_groups(gen, B, pos, n_groups, budget, gs):
    """Top-scoring completed groups per query, as the indexer picks them; padding IDs are not yet completed."""
    scores = torch.rand((B, pos.numel(), n_groups), generator=gen)
    done = ((pos.cpu() + 1) // gs)[None, :, None]
    scores = scores.masked_fill(torch.arange(n_groups) >= done, -torch.inf)
    return scores.topk(min(budget // gs, n_groups), dim=-1).indices.to(torch.int32)


def make_case(seed, mode, *, B=1, H=16, h_kv=2, D=256, T=1, kv_len=96, budget=16, gs=4, peak=2.0, spare=8):
    """Random queries at the last `T` of `kv_len` positions, a cache with `spare` poisoned rows, and selections."""
    gen = torch.Generator().manual_seed(seed)
    mode_id = MODES[mode]
    start = max(0, kv_len - T)
    n = start + T
    pos = torch.arange(start, n, dtype=torch.int32)
    q = (torch.randn((B, T, H, D), generator=gen) * peak).to(torch.bfloat16).to(DEV).transpose(1, 2)
    k_buf, k_scale = quantize(torch.randn((B, h_kv, n + spare, D), generator=gen).to(DEV), mode_id)
    v_buf, v_scale = quantize((torch.randn((B, h_kv, n + spare, D), generator=gen) * 0.08).to(DEV), mode_id)
    k_ref = dequantize(k_buf, k_scale, mode_id)[:, :, :n]
    v_ref = dequantize(v_buf, v_scale, mode_id)[:, :, :n]
    poison(k_buf, k_scale, n)
    poison(v_buf, v_scale, n)
    top_g = select_groups(gen, B, pos, n // gs, budget, gs).to(DEV)
    return SimpleNamespace(
        q=q, k=k_buf, v=v_buf, ks=k_scale, vs=v_scale, k_ref=k_ref, v_ref=v_ref, top_g=top_g, pos=pos.to(DEV),
        scale=D ** -0.5, gs=gs, mode_id=mode_id, n=n,
    )


def run_sparse(c, **kwargs):
    return tk.qsa_sparse_attn_fwd(c.q, c.k, c.v, c.ks, c.vs, c.top_g, c.pos, c.scale, c.gs, c.mode_id, **kwargs)


def uva_buffers(device_buffers):
    host = tuple(torch.empty(x.shape, dtype=x.dtype, device="cpu", pin_memory=True) for x in device_buffers)
    ring = tuple(x.new_empty((*x.shape[:2], RING_CAP, x.shape[-1])) for x in device_buffers)
    return host, ring


def sparse_and_dense(c, buffers, **kwargs):
    return (
        tk.qsa_sparse_attn_fwd(c.q, *buffers, c.top_g, c.pos, c.scale, c.gs, c.mode_id, out_dtype=torch.float32, **kwargs),
        tk.qwen4_dense_quant_attn_fwd(c.q, *buffers, c.pos, c.scale, c.mode_id, out_dtype=torch.float32, **kwargs),
    )


@contextmanager
def observe_triton_grids():
    jit = type(tk._q4_qsa_attn_kernel)
    launch = jit.__getitem__
    grids = []

    def record_grid(kernel, grid):
        grids.append(grid)
        return launch(kernel, grid)

    with patch.object(jit, "__getitem__", record_grid):
        yield grids


def capture_attention_splits(test, c, buffers, **ring_args):
    captures = {}
    for override in (1, None, 16, 32):
        with patch.dict(os.environ):
            if override is None:
                os.environ.pop(SPLITS_ENV, None)
            else:
                os.environ[SPLITS_ENV] = str(override)
            sparse_and_dense(c, buffers, **ring_args)  # compile before capture
            graph = torch.cuda.CUDAGraph()
            with observe_triton_grids() as grids, torch.cuda.graph(graph):
                outputs = sparse_and_dense(c, buffers, **ring_args)
            # Observe the real launches. A no-op override would otherwise pass every parity comparison.
            splits = override or (32 if ring_args else 16)
            bh, length = buffers[0].shape[0] * buffers[0].shape[1], c.pos.numel()
            expected = [(bh, length, splits), (bh, length)] if splits > 1 else [(bh, length)]
            test.assertEqual(grids, expected * 2, f"split override {override}")
            captures[override] = graph, outputs
    return captures


def check_attention_replays(c, captures, clean_kv):
    q, groups, pos = (x.cpu() for x in (c.q, c.top_g, c.pos))
    expected = [oracle(q, *clean_kv, groups, pos, c.scale, c.gs, dense=dense) for dense in (False, True)]
    for graph, _ in captures.values():
        graph.replay()
    single = [o.cpu().double() for o in captures[1][1]]
    for override, (_, outputs) in captures.items():
        actual = [o.cpu().double() for o in outputs]
        for kind, got, ref, baseline in zip(("sparse", "dense"), actual, expected, single):
            label = f"{kind}, splits={override}, positions={pos.tolist()}"
            torch.testing.assert_close(got, ref, rtol=0, atol=1e-4, msg=label)
            torch.testing.assert_close(got, baseline, rtol=0, atol=1e-4, msg=label)


def delta_rule_loop(q, k, v, beta, decay, S):
    """The Python reference recurrence from `Qwen4DecoderLayer._run_gdn`; returns outputs and the final state."""
    rep = v.shape[2] // q.shape[2]
    q, k, v = q.float().repeat_interleave(rep, dim=2), k.float().repeat_interleave(rep, dim=2), v.float()
    outs = []
    for t in range(q.shape[1]):
        S = S * decay[:, t, :, None, None]
        delta = (v[:, t] - (S * k[:, t, :, :, None]).sum(dim=-2)) * beta[:, t, :, None]
        S = S + k[:, t, :, :, None] * delta[:, :, None, :]
        outs.append((S * q[:, t, :, :, None]).sum(dim=-2))
    return torch.stack(outs, dim=1), S


def delta_rule_case(seed, *, B=1, T=13, n_kh=16, n_vh=32, d_k=128, d_v=128):
    gen = torch.Generator().manual_seed(seed)
    unit = torch.nn.functional.normalize
    q = (unit(torch.randn((B, T, n_kh, d_k), generator=gen), dim=-1) * d_k ** -0.5).to(DEV)
    k = unit(torch.randn((B, T, n_kh, d_k), generator=gen), dim=-1).to(DEV)
    v = torch.randn((B, T, n_vh, d_v), generator=gen).to(torch.bfloat16).to(DEV)
    beta = torch.rand((B, T, n_vh), generator=gen).to(DEV)
    decay = torch.rand((B, T, n_vh), generator=gen).mul(0.5).add(0.5).to(DEV)
    S = (torch.randn((B, n_vh, d_k, d_v), generator=gen) * 0.1).to(DEV)
    return q, k, v, beta, decay, S


class KvCodecTests(unittest.TestCase):
    def test_runtime_encoder_matches_the_layout_the_kernel_decodes(self):
        from runtime_cuda.qwen4.attention import quantize_kv

        x = torch.randn((2, 2, 9, 64), generator=torch.Generator().manual_seed(7))
        x[0, 0, 0] = 0.0
        for mode, mode_id in (("q8_0", 1), ("q4_0", 2)):
            want_q, want_s = quantize(x, mode_id)
            got_q, got_s = quantize_kv(x, mode)
            self.assertEqual(got_q.dtype, want_q.dtype)
            self.assertTrue(torch.equal(got_q, want_q), mode)
            self.assertTrue(torch.equal(got_s, want_s), mode)
            limit = 127 if mode_id == 1 else 7
            error = (dequantize(got_q, got_s, mode_id) - x).abs().amax(dim=-1)
            self.assertTrue(bool((error <= x.abs().amax(dim=-1) / limit).all()), mode)


def peak_allocation(run):
    """Measure live PyTorch CUDA allocations above the warmed input baseline, including the output."""
    run()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    output = run()
    torch.cuda.synchronize()
    return output, torch.cuda.max_memory_allocated() - baseline


@NEEDS_GPU
class QsaGroupScoringTests(unittest.TestCase):
    def test_strided_fractional_queries_and_keys(self):
        gen = torch.Generator().manual_seed(280)
        for qdtype, kdtype in ((torch.bfloat16, torch.bfloat16), (torch.float32, torch.float32),
                               (torch.float16, torch.bfloat16)):
            with self.subTest(qdtype=qdtype, kdtype=kdtype):
                iq = torch.randn(2, 8, 3, 256, generator=gen).to(DEV, qdtype).transpose(1, 2)[..., ::2]
                keys = torch.randn(2, 523, 256, generator=gen).to(DEV, kdtype)[..., 1::2]
                pos = torch.tensor([11, 0, 400, 0, 2087, 0], device=DEV)[::2]
                expected = select_qsa_groups(iq.cpu(), keys.cpu(), pos.cpu(), 128, 4)
                got = select_qsa_groups(iq, keys, pos, 128, 4)
                torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0)

    def test_ranked_ids_on_graph_replay(self):
        gen = torch.Generator().manual_seed(915)
        gs, budget = 4, 2048
        for length, groups in ((1, 65536), (4, 739)):
            for dtype in (torch.bfloat16, torch.float32):
                with self.subTest(length=length, groups=groups, dtype=dtype):
                    # Integer dot products are exact. Both batches have ties, distinct keys and padded head dimensions.
                    query = torch.randint(-2, 3, (2, length, 3, 19), generator=gen).to(dtype)
                    query[..., 0] = 1
                    keys = torch.randint(-2, 3, (2, groups, 19), generator=gen).to(dtype)
                    keys[:, -1].zero_()
                    pos = torch.arange(groups * gs - length, groups * gs, dtype=torch.int32)
                    iq, compressed, pos_t = (x.to(DEV) for x in (query, keys, pos))

                    def expected():
                        # Independent stable sort on CPU. One query at a time avoids a [B,T,H,G] table.
                        rows = []
                        for t, p in enumerate(pos.tolist()):
                            dots = query[:, t].float() @ keys.float().transpose(1, 2)
                            scores = dots.clamp_min(0).sum(1)
                            scores[:, (p + 1) // gs:] = -torch.inf
                            rows.append(scores.argsort(dim=-1, descending=True, stable=True)[:, :budget // gs])
                        return torch.stack(rows, 1).int()

                    args = (iq, compressed, pos_t, budget, gs)
                    torch.testing.assert_close(tk.qsa_score_groups_fwd(*args).cpu(), expected(), rtol=0, atol=0)
                    with patch.object(tk, "qsa_score_groups_fwd", wraps=tk.qsa_score_groups_fwd) as fused:
                        select_qsa_groups(*args)
                        fused.assert_called_once_with(*args)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        out = select_qsa_groups(*args)

                    # Change only keys, then only positions. Either captured pointer going stale changes the ranking.
                    for mutation in ("initial", "keys", "positions"):
                        if mutation == "keys":
                            keys[:, -1, 0] = 1024
                            compressed[:, -1].copy_(keys[:, -1])
                        if mutation == "positions":
                            pos.copy_(torch.arange(length) * gs)
                            pos_t.copy_(pos)
                        graph.replay()
                        torch.testing.assert_close(out.cpu(), expected(), rtol=0, atol=0, msg=mutation)

    def test_one_ulp_at_topk_boundary_and_empty_results(self):
        gs, groups = 4, 1027
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                iq = torch.zeros(1, 1, 2, 17, dtype=dtype, device=DEV)
                keys = torch.zeros(1, groups, 17, dtype=dtype, device=DEV)
                iq[..., 0, 0] = 1
                iq[..., 1, 1] = 2**-11
                keys[..., 0] = 1
                keys[:, -2:, 1] = 2**-12  # both late IDs outrank the earlier tied IDs by one FP32 ULP
                if dtype == torch.float32:
                    keys[:, -1, 0] = 1 + 2**-23  # one extra ULP in the dot-product operand itself
                pos = torch.tensor([groups * gs - 1], dtype=torch.int64, device=DEV)
                leading = [groups - 1, groups - 2] if dtype == torch.float32 else [groups - 2, groups - 1]
                want = torch.tensor([[leading + [0, 1]]], dtype=torch.int32)
                for select in (tk.qsa_score_groups_fwd, select_qsa_groups):
                    torch.testing.assert_close(select(iq, keys, pos, 4 * gs, gs).cpu(), want, rtol=0, atol=0)
                    for table, budget in ((keys[:, :0], gs), (keys, gs - 1)):
                        out = select(iq, table, pos, budget, gs)
                        self.assertEqual(out.shape, (1, 1, 0))
                        self.assertEqual(out.dtype, torch.int32)
                        self.assertEqual(out.device, iq.device)

    def test_512_token_prefill_rankings_and_peak_workspace(self):
        length, groups, gs, keep = 512, 32768, 4, 512
        iq = torch.zeros(1, length, 8, 128, dtype=torch.bfloat16, device=DEV)
        keys = torch.zeros(1, groups, 128, dtype=iq.dtype, device=DEV)
        gids = torch.arange(groups, device=DEV)
        # Encode each ID exactly as two BF16 digits. Even queries score group g as g, odd queries score all zero.
        keys[0, :, 0], keys[0, :, 1] = gids // 256, gids % 256
        iq[0, ::2, 0, :2] = torch.tensor([256, 1], device=DEV)
        iq[0, 1::2, 0, :2] = -iq[0, ::2, 0, :2]
        pos = torch.arange(gs * groups - length, gs * groups, dtype=torch.int32)
        args = (iq, keys, pos.to(DEV), keep * gs, gs)
        out, peak = peak_allocation(lambda: select_qsa_groups(*args))
        self.assertLess(peak, 16 << 20, f"prefill group selection allocated {peak} bytes")
        offsets = torch.arange(keep, dtype=torch.int32)
        expected = torch.where(torch.arange(length)[:, None] % 2 == 0,
                               (pos[:, None] + 1) // gs - 1 - offsets, offsets)
        torch.testing.assert_close(out.cpu(), expected[None], rtol=0, atol=0)


@NEEDS_GPU
class QsaSparseAttnTests(unittest.TestCase):
    def assert_close(self, c, ref, **kwargs):
        exact = run_sparse(c, out_dtype=torch.float32, **kwargs)
        rounded = run_sparse(c, **kwargs)
        self.assertEqual(rounded.dtype, c.q.dtype)
        self.assertEqual(tuple(rounded.shape), tuple(c.q.shape))
        self.assertTrue(bool(torch.isfinite(exact).all()))
        self.assertLess((exact.double() - ref).abs().max().item(), 1e-4)
        self.assertLess((rounded.double() - ref).abs().max().item(), 2e-3)
        return exact

    def test_matches_dense_oracle_across_modes_lengths_and_budgets(self):
        shapes = ((96, 16, dict(H=4, h_kv=2, D=64)), (4096, 2048, dict(H=16, h_kv=2, D=256)))
        seed = 0
        for mode in MODES:
            for kv_len, budget, dims in shapes:
                for T in (1, 4, 37, 128):
                    seed += 1
                    with self.subTest(mode=mode, kv_len=kv_len, budget=budget, T=T):
                        c = make_case(seed, mode, T=T, kv_len=kv_len, budget=budget, **dims)
                        self.assert_close(c, oracle(c.q, c.k_ref, c.v_ref, c.top_g, c.pos, c.scale, c.gs))

    def test_every_tail_length(self):
        for mode in MODES:
            for kv_len in range(93, 101):
                with self.subTest(mode=mode, kv_len=kv_len):
                    c = make_case(kv_len, mode, H=4, D=64, kv_len=kv_len)
                    self.assert_close(c, oracle(c.q, c.k_ref, c.v_ref, c.top_g, c.pos, c.scale, c.gs))

    def test_negative_and_uncompleted_ids_and_fully_masked_tiles(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                c = make_case(11, mode, H=4, D=64, T=3, kv_len=600, budget=256)
                groups = c.top_g.shape[-1]  # 64 groups = 8 tiles of 32 tokens, then the tail
                done = int((c.pos[0] + 1) // c.gs)
                c.top_g[:] = -1
                c.top_g[:, :, 40:44] = torch.tensor([3, done - 1, 17, 90], dtype=torch.int32, device=DEV)
                c.top_g[:, 1, 41] = done + 5      # not yet completed for any query
                c.top_g[:, 2, 60] = -7
                self.assertEqual(groups, 64)
                self.assert_close(c, oracle(c.q, c.k_ref, c.v_ref, c.top_g, c.pos, c.scale, c.gs))

    def test_query_with_nothing_to_attend_returns_zeros(self):
        c = make_case(12, "bf16", H=4, D=64, T=1, kv_len=96)
        self.assertEqual(int(c.pos[0] + 1) % c.gs, 0)
        c.top_g[:] = -1
        out = run_sparse(c)
        self.assertEqual(float(out.float().abs().max()), 0.0)

    def test_empty_group_list_uses_only_the_incomplete_tail(self):
        c = make_case(13, "bf16", H=4, D=64, T=4, kv_len=7, budget=0)
        self.assertEqual(c.top_g.shape[-1], 0)
        ref = oracle(c.q.cpu(), c.k_ref.cpu(), c.v_ref.cpu(), c.top_g.cpu(), c.pos.cpu(), c.scale, c.gs)
        out = run_sparse(c, out_dtype=torch.float32).cpu().double()
        torch.testing.assert_close(out, ref, rtol=0, atol=1e-4)
        self.assertEqual(out[:, :, 0].count_nonzero().item(), 0)

    def test_strided_and_expanded_inputs(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                c = make_case(21, mode, B=2, H=6, h_kv=2, D=64, T=5, kv_len=200, budget=64)
                ref = oracle(c.q, c.k_ref, c.v_ref, c.top_g, c.pos, c.scale, c.gs)
                base = self.assert_close(c, ref)

                def spread(x, dim):
                    """Same values, every other slot of a twice-as-long axis, so the stride doubles."""
                    shape = list(x.shape)
                    shape[dim] *= 2
                    wide = torch.zeros(shape, dtype=x.dtype, device=x.device)
                    index = [slice(None)] * x.ndim
                    index[dim] = slice(0, None, 2)
                    wide[tuple(index)] = x
                    return wide[tuple(index)]

                s = SimpleNamespace(**vars(c))
                s.q = spread(c.q.contiguous(), 3)
                s.k, s.v = spread(c.k, 1), spread(c.v, 3)
                if c.ks is not None:
                    s.ks, s.vs = spread(c.ks, 3), spread(c.vs, 1)
                s.top_g = spread(c.top_g, 2)
                for x in (s.q, s.k, s.v, s.top_g):
                    self.assertFalse(x.is_contiguous())
                self.assertTrue(torch.equal(run_sparse(s, out_dtype=torch.float32), base))

                same = torch.arange(c.n // c.gs, dtype=torch.int32, device=DEV).expand(2, 5, -1)
                self.assertEqual(same.stride()[:2], (0, 0))
                s.top_g = same
                self.assert_close(s, oracle(c.q, c.k_ref, c.v_ref, None, c.pos, c.scale, c.gs, dense=True))

    def test_head_group_and_dimension_shapes(self):
        shapes = (
            dict(H=2, h_kv=2, D=32), dict(H=6, h_kv=2, D=64), dict(H=8, h_kv=1, D=32), dict(H=32, h_kv=1, D=32),
            dict(H=4, h_kv=2, D=64, gs=3), dict(H=4, h_kv=2, D=64, gs=8), dict(H=4, h_kv=4, D=128, B=3),
        )
        for mode in MODES:
            for seed, dims in enumerate(shapes):
                with self.subTest(mode=mode, **dims):
                    c = make_case(30 + seed, mode, T=9, kv_len=131, budget=48, **dims)
                    self.assert_close(c, oracle(c.q, c.k_ref, c.v_ref, c.top_g, c.pos, c.scale, c.gs))
        c = make_case(40, "bf16", H=4, D=48, T=9, kv_len=131, budget=48)  # head_dim that is not a power of two
        self.assert_close(c, oracle(c.q, c.k_ref, c.v_ref, c.top_g, c.pos, c.scale, c.gs))

    def test_float32_queries_and_cache(self):
        for length, dim in ((4, 48), (9, 64)):
            with self.subTest(length=length, dim=dim):
                c = make_case(41, "bf16", H=4, D=dim, T=length, kv_len=131, budget=48)
                gen = torch.Generator().manual_seed(41)
                c.q = torch.randn(c.q.shape, generator=gen).to(DEV) * 2.0
                c.k = torch.randn(c.k.shape, generator=gen).to(DEV)
                c.v = torch.randn(c.v.shape, generator=gen).to(DEV) * 0.08
                ref = oracle(c.q, c.k[:, :, :c.n], c.v[:, :, :c.n], c.top_g, c.pos, c.scale, c.gs)
                for dtype in (torch.float16, torch.float32):
                    out = run_sparse(c, out_dtype=dtype)
                    self.assertEqual(out.dtype, dtype)
                    self.assertLess((out.double() - ref).abs().max().item(), 2e-4 if dtype == torch.float16 else 1e-4)

    def test_staged_groups_with_remapped_ids(self):
        """What host-KV staging does: gather only the needed groups, then address them by staged index."""
        for mode, length in product(MODES, (4, 6)):
            with self.subTest(mode=mode, length=length):
                c = make_case(51, mode, H=4, D=64, T=length, kv_len=403, budget=64)
                c.top_g[:, 2, 5] = -1
                ref = oracle(c.q, c.k_ref, c.v_ref, c.top_g, c.pos, c.scale, c.gs)
                direct = self.assert_close(c, ref)

                done, tail = (c.pos + 1) // c.gs, (c.pos + 1) % c.gs
                valid = (c.top_g >= 0) & (c.top_g < done[None, :, None])
                union = torch.unique(torch.cat((c.top_g[valid], done[tail > 0])))
                tokens = (union[:, None] * c.gs + torch.arange(c.gs, device=DEV)).flatten()
                s = SimpleNamespace(**vars(c))
                s.k, s.v = c.k.index_select(2, tokens), c.v.index_select(2, tokens)
                if c.ks is not None:
                    s.ks, s.vs = c.ks.index_select(2, tokens), c.vs.index_select(2, tokens)
                s.top_g = torch.where(valid, torch.searchsorted(union, c.top_g.clamp_min(0)), 0).to(torch.int32)
                base = torch.where(tail > 0, torch.searchsorted(union, done) * c.gs, 0).to(torch.int32).expand(1, -1)
                staged = self.assert_close(s, ref, tail_base=base, valid_groups=valid)
                # Production host staging uses Q8 and must exactly match the device cache.
                torch.testing.assert_close(staged, direct, rtol=0, atol=0 if mode == "q8_0" else 1e-6)

    def test_dense_wrapper_is_causal_attention(self):
        for mode in MODES:
            for T, kv_len in ((1, 61), (37, 96), (5, 2048)):
                with self.subTest(mode=mode, T=T, kv_len=kv_len):
                    c = make_case(60 + T, mode, H=4, D=64, T=T, kv_len=kv_len)
                    ref = oracle(c.q, c.k_ref, c.v_ref, None, c.pos, c.scale, c.gs, dense=True)
                    args = (c.q, c.k, c.v, c.ks, c.vs, c.pos, c.scale, c.mode_id)
                    exact = tk.qwen4_dense_quant_attn_fwd(*args, out_dtype=torch.float32)
                    self.assertLess((exact.double() - ref).abs().max().item(), 1e-4)
                    self.assertLess((tk.qwen4_dense_quant_attn_fwd(*args).double() - ref).abs().max().item(), 2e-3)
                    c.top_g = torch.arange(c.n // c.gs, dtype=torch.int32, device=DEV).expand(1, T, -1)
                    self.assertLess((run_sparse(c, out_dtype=torch.float32) - exact).abs().max().item(), 1e-5)

    def test_cuda_graph_replay_with_changed_positions(self):
        """Capture once, then move the queries, selections and positions in place before each replay."""
        for mode in MODES:
            for T in (1, 4):
                for kv_len, budget, dims in ((96, 16, dict(H=4, D=64)), (4096, 2048, dict(H=16, D=256))):
                    with self.subTest(mode=mode, T=T, kv_len=kv_len):
                        c = make_case(70 + T, mode, T=T, kv_len=kv_len, budget=budget, **dims)
                        c.q = c.q.contiguous()
                        run_sparse(c)  # compile outside the capture
                        torch.cuda.synchronize()
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            out = run_sparse(c)
                        gen = torch.Generator().manual_seed(kv_len + T)
                        for first in (kv_len - T, kv_len - T - 1, kv_len - T - 2, kv_len - T - 3, 2 * c.gs, 0):
                            pos = torch.arange(first, first + T, dtype=torch.int32)
                            c.pos.copy_(pos)
                            c.q.copy_((torch.randn(tuple(c.q.shape), generator=gen) * 2.0).to(torch.bfloat16))
                            c.top_g.copy_(select_groups(gen, 1, pos, c.n // c.gs, budget, c.gs))
                            graph.replay()
                            ref = oracle(c.q, c.k_ref, c.v_ref, c.top_g, c.pos, c.scale, c.gs)
                            self.assertLess((out.double() - ref).abs().max().item(), 2e-3, f"first={first}")
                            self.assertTrue(torch.equal(out, run_sparse(c)), f"first={first}")

    def test_dense_and_sparse_split_graphs_against_single_stage_and_cpu(self):
        for mode in MODES:
            for length in (1, 4):
                with self.subTest(mode=mode, length=length):
                    c = make_case(80, mode, B=2, H=6, D=64, T=length, kv_len=2101, budget=2048)
                    captures = capture_attention_splits(self, c, (c.k, c.v, c.ks, c.vs))
                    clean_kv = (c.k_ref.cpu(), c.v_ref.cpu())
                    check_attention_replays(c, captures, clean_kv)
                    # Change only group IDs, then only positions. Position 3 has no tail and no valid group.
                    c.top_g.fill_(-1)
                    check_attention_replays(c, captures, clean_kv)
                    c.pos.copy_(torch.arange(3, 3 + length, dtype=c.pos.dtype))
                    check_attention_replays(c, captures, clean_kv)

    def test_prefill_and_short_dense_decode_use_single_stage(self):
        with patch.dict(os.environ):
            os.environ.pop(SPLITS_ENV, None)
            for length, capacity in ((5, 201), (1, tk._QSA_BLOCK_N)):
                with self.subTest(length=length, capacity=capacity):
                    c = make_case(81, "bf16", H=4, D=64, T=length, kv_len=capacity, spare=0)
                    with observe_triton_grids() as grids:
                        if length == 1:
                            tk.qwen4_dense_quant_attn_fwd(c.q, c.k, c.v, c.ks, c.vs, c.pos, c.scale, c.mode_id)
                        else:
                            sparse_and_dense(c, (c.k, c.v, c.ks, c.vs))
                    self.assertEqual(grids, [(2, length)] * (1 if length == 1 else 2))

    def test_runtime_dense_bf16_verify_uses_split_attention(self):
        for length in (2, 3):
            with self.subTest(length=length), patch.dict(os.environ, {SPLITS_ENV: "16"}):
                c = make_case(83, "bf16", H=4, D=64, T=length, kv_len=521)
                with observe_triton_grids() as grids:
                    out = attend(c.q, None, None, (c.k, c.v, None, None), c.pos, 1024, c.gs, 0, None,
                                 end=c.n, dynamic=True, sparse=False)
                self.assertEqual(grids, [(2, length, 16), (2, length)])
                ref = oracle(c.q.cpu(), c.k_ref.cpu(), c.v_ref.cpu(), None, c.pos.cpu(), c.scale, c.gs, dense=True)
                torch.testing.assert_close(out.cpu().double(), ref, rtol=0, atol=2e-3)

    def test_ten_captured_layers_share_split_workspace(self):
        c = make_case(82, "q4_0", H=16, h_kv=2, D=256, T=4, kv_len=4096, budget=2048)
        c.q = c.q.contiguous()
        kernel = tk._q4_qsa_attn_split_kernel
        run = kernel.run
        partial_args = [kernel.arg_names.index(name) for name in ("m_part", "l_part", "acc_part")]
        addresses = {}

        def track_workspace(*args, **kwargs):
            for i in partial_args:
                buf = args[i]
                addresses[buf.data_ptr()] = buf.nbytes
            return run(*args, **kwargs)

        with patch.dict(os.environ, {SPLITS_ENV: "32"}):
            run_sparse(c)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            with patch.object(kernel, "run", track_workspace), torch.cuda.graph(graph):
                out = c.q
                for _ in range(10):
                    out = tk.qsa_sparse_attn_fwd(out, c.k, c.v, c.ks, c.vs, c.top_g, c.pos, c.scale, c.gs, c.mode_id)
            graph.replay()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - baseline
        self.assertLess(peak, 16 << 20, f"ten 32-way verify layers allocated {peak} bytes")
        self.assertTrue(addresses)
        self.assertLess(sum(addresses.values()), 16 << 20)
        self.assertTrue(bool(out.isfinite().all()))

    def test_split_workspace_reused_across_batch_heads(self):
        c = make_case(84, "q4_0", B=4, H=16, h_kv=2, D=256, T=4, kv_len=275, budget=256)
        with patch.dict(os.environ, {SPLITS_ENV: "32"}), observe_triton_grids() as grids:
            out = run_sparse(c, out_dtype=torch.float32)
        # One full strip and the last KV head share the same scratch buffers.
        self.assertEqual(grids, [(7, 4, 32), (7, 4), (1, 4, 32), (1, 4)])
        ref = oracle(c.q.cpu(), c.k_ref.cpu(), c.v_ref.cpu(), c.top_g.cpu(), c.pos.cpu(), c.scale, c.gs)
        torch.testing.assert_close(out.cpu().double(), ref, rtol=0, atol=1e-4)


@NEEDS_GPU
@patch.dict(os.environ, {STAGED_ENV: "0"})
class HostQ8KernelTests(unittest.TestCase):
    def test_probe_and_staged_override(self):
        device = torch.device("cuda:0")
        self.assertTrue(tk.probe_cuda_uva(device))
        with patch.dict(os.environ, {STAGED_ENV: "1"}):
            self.assertFalse(tk.probe_cuda_uva(device))
        self.assertTrue(tk.probe_cuda_uva(device))

    def test_writer_matches_device_q8_bits_through_wrap(self):
        from runtime_cuda.qwen4.attention import quantize_kv

        self.assertTrue(tk.probe_cuda_uva(torch.device(DEV)))
        n, d = 4201, 64
        pos = torch.arange(n, device=DEV)
        hot_slots = pos[-RING_CAP:] % RING_CAP
        gen = torch.Generator(device=DEV).manual_seed(201)
        for width, dtype in ((1, torch.bfloat16), (4, torch.float32), (128, torch.bfloat16)):
            with self.subTest(width=width, dtype=dtype):
                k = torch.randn((2, n, 2, 2 * d), generator=gen, device=DEV, dtype=dtype).transpose(1, 2)[..., ::2]
                v = torch.randn((2, 2, n, 3 * d), generator=gen, device=DEV, dtype=dtype)[..., 1::3]
                self.assertFalse(k.is_contiguous())
                self.assertFalse(v.is_contiguous())
                ties = torch.tensor([127, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 0] * 4, device=DEV)
                for x, sign in ((k, 1), (v, -1)):
                    x[0, 0, ::7, :32] = sign * ties          # ties round to the even integer
                    x[0, 0, ::7, 32:] = sign * ties / 127   # rounding the scale to FP16 first changes codes
                    x[1, 0, ::11, :32] = 0
                    x[1, 1, ::13, 32:] *= 1e-10            # exercise the minimum FP32 scale
                kq, ks = quantize_kv(k, "q8_0")
                vq, vs = quantize_kv(v, "q8_0")
                reference = (kq, vq, ks, vs)
                host, ring = uva_buffers(reference)
                # Switch to the requested launch width on both sides of the physical wrap.
                first = RING_CAP - max(1, width // 2)
                last = first + max(2, width)
                for lo, hi, step in ((0, first, 128), (first, last, width), (last, n, 128)):
                    for start in range(lo, hi, step):
                        rows = slice(start, min(start + step, hi))
                        positions = start if width == 128 else pos[rows]
                        tk.write_kv_q8_uva(k[:, :, rows], v[:, :, rows], positions, *host, *ring, ring_cap=RING_CAP)
                torch.cuda.current_stream().synchronize()  # the writer returns before pinned memory is CPU-readable
                for original, backing, hot in zip(reference, host, ring):
                    # Compare the raw half-precision scale bits as well as the signed 8-bit codes.
                    bits = torch.int16 if original.dtype == torch.float16 else torch.int8
                    torch.testing.assert_close(backing.view(bits), original.cpu().view(bits), rtol=0, atol=0)
                    torch.testing.assert_close(hot.index_select(2, hot_slots).view(bits),
                                               original[:, :, -RING_CAP:].view(bits), rtol=0, atol=0)

    def assert_mixed_reads(self, T):
        self.assertTrue(tk.probe_cuda_uva(torch.device(DEV)))
        c = make_case(202, "q8_0", H=4, D=64, T=T, kv_len=6000, budget=2048)
        reference = (c.k, c.v, c.ks, c.vs)
        host, ring = uva_buffers(reference)
        cpu_reference = tuple(x.cpu() for x in reference)
        ring_args = dict(k_ring=ring[0], v_ring=ring[1], ks_ring=ring[2], vs_ring=ring[3], ring_cap=RING_CAP)

        def prepare(end, *, dynamic):
            oldest = end - RING_CAP
            ring_lo = end - 1 - (RING_CAP - 8) if dynamic else oldest
            c.pos.copy_(torch.arange(end - T, end, dtype=c.pos.dtype, device=DEV))
            # Include cold rows, both sides of the cutoff, and a recent completed group.
            groups = sorted({0, oldest // c.gs, (ring_lo - 1) // c.gs, ring_lo // c.gs, (end - T) // c.gs - 1})
            c.top_g.fill_(-1)
            # Put cold and hot groups in separate splits, with empty tiles between them.
            c.top_g[..., :len(groups) * 37:37] = torch.tensor(groups, dtype=c.top_g.dtype, device=DEV)
            slots = torch.arange(oldest, end, device=DEV) % RING_CAP
            for backing, hot, cpu, gpu in zip(host, ring, cpu_reference, reference):
                bad = float("nan") if gpu.is_floating_point() else -127
                backing[:, :, :ring_lo].copy_(cpu[:, :, :ring_lo])
                backing[:, :, ring_lo:].fill_(bad)  # recent rows must come from the GPU
                hot.index_copy_(2, slots, gpu[:, :, oldest:end])
                if dynamic:
                    # Overwrite the physical slots a rejected verify can leave stale. Poison the
                    # whole safety margin to also catch a cutoff derived from the first query.
                    hot.index_fill_(2, slots[:ring_lo - oldest], bad)
            return ring_lo

        lo = prepare(6000, dynamic=False)
        for got, want in zip(sparse_and_dense(c, host, **ring_args, ring_min_pos=lo), sparse_and_dense(c, reference)):
            torch.testing.assert_close(got, want, rtol=0, atol=1e-4)
        torch.cuda.synchronize()  # finish reading the backing before prepare writes to it again
        prepare(5021, dynamic=True)
        captures = capture_attention_splits(self, c, host, **ring_args)
        clean_kv = (c.k_ref.cpu(), c.v_ref.cpu())
        for end in (6000, 5021, 5998):
            prepare(end, dynamic=True)
            check_attention_replays(c, captures, clean_kv)

    def test_dense_and_sparse_uva_decode_replay(self):
        self.assert_mixed_reads(1)

    def test_dense_and_sparse_uva_verify_replay_with_overwritten_slots(self):
        self.assert_mixed_reads(4)


@NEEDS_GPU
class DeltaNetPrefillTests(unittest.TestCase):
    def assert_matches_loop(self, case):
        q, k, v, beta, decay, S = case
        want, want_S = delta_rule_loop(q, k, v, beta, decay, S.clone())
        got_S = S.clone()
        got = tk.fused_qwen4_deltanet_prefill(q, k, v, beta, decay, got_S)
        self.assertEqual(got.dtype, torch.float32)
        self.assertLess((got - want).abs().max().item(), 1e-4)
        self.assertLess((got_S - want_S).abs().max().item(), 1e-4)

    def test_matches_python_loop_at_model_shape(self):
        for T in (13, 64, 512):
            with self.subTest(T=T):
                self.assert_matches_loop(delta_rule_case(T, T=T))

    def test_other_shapes_and_batches(self):
        shapes = (
            dict(B=2, T=5, n_kh=2, n_vh=6, d_k=24, d_v=40), dict(B=3, T=2, n_kh=4, n_vh=4, d_k=32, d_v=32),
            dict(B=1, T=33, n_kh=1, n_vh=2, d_k=8, d_v=16), dict(B=1, T=7, n_kh=2, n_vh=4, d_k=256, d_v=64),
        )
        for seed, dims in enumerate(shapes):
            with self.subTest(**dims):
                self.assert_matches_loop(delta_rule_case(100 + seed, **dims))

    def test_state_carries_across_chunks(self):
        q, k, v, beta, decay, S = delta_rule_case(5, T=64)
        whole_S, split_S = S.clone(), S.clone()
        whole = tk.fused_qwen4_deltanet_prefill(q, k, v, beta, decay, whole_S)
        parts = [
            tk.fused_qwen4_deltanet_prefill(q[:, part], k[:, part], v[:, part], beta[:, part], decay[:, part], split_S)
            for part in (slice(0, 13), slice(13, 64))
        ]
        self.assertTrue(torch.equal(torch.cat(parts, dim=1), whole))
        self.assertTrue(torch.equal(split_S, whole_S))


@NEEDS_GPU
@unittest.skipUnless(FIXTURE.exists(), "needs the mini Qwen4 fixture from tests/test_qwen4_runtime.py")
class Qwen4ModelGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("_qwen4_fixture", FIXTURE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls._tmp = tempfile.TemporaryDirectory()
        cls.packed = module._make_mini_qwen4_fixture(Path(cls._tmp.name))[0]
        # The format-coverage fixture uses seven non-NV expert formats. The fused CUDA
        # router supports up to four. Exercise normal model loading with a compatible pack.
        cls.graph_packed = module._make_mini_qwen4_fixture(
            Path(cls._tmp.name) / "graphs", expert_formats=("lm4", "rtr2"),
        )[0]

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def model(self, kv_mode, budget, *, packed=None):
        from runtime_cuda.qwen4 import Qwen4CUDAModel

        model = Qwen4CUDAModel(self.packed if packed is None else packed, device=DEV, kv_mode=kv_mode)
        self.addCleanup(model.close)
        model.config.indexer_budget = budget
        return model

    def assert_same_direction(self, got, want, floor):
        got, want = got.float().flatten(), want.float().flatten()
        self.assertTrue(bool(torch.isfinite(got).all()))
        self.assertGreater(torch.nn.functional.cosine_similarity(got, want, dim=0).item(), floor)

    def test_prefill_recurrence_kernel_matches_python_loop_in_the_model(self):
        import runtime_cuda.qwen4.model as qwen4_model

        model = self.model("bf16", 16)
        ids = torch.randint(0, 200, (1, 77), generator=torch.Generator().manual_seed(3))

        def prefill():
            cache = model.make_cache(max_seq=128)
            logits, hidden = model.prefill(ids, cache, chunk=29)
            return logits, hidden, [cache.gdn_rec[li].clone() for li in sorted(cache.gdn_rec)]

        with patch.object(qwen4_model, "fused_qwen4_deltanet_prefill", wraps=tk.fused_qwen4_deltanet_prefill) as fused:
            logits, hidden, states = prefill()
        linear_layers = len(states)
        self.assertEqual(fused.call_count, 3 * linear_layers)  # chunks of 29, 29 and 19 tokens
        with patch.object(qwen4_model, "HAS_TRITON", False):
            want_logits, want_hidden, want_states = prefill()
        self.assert_same_direction(logits, want_logits, 0.9999)
        self.assert_same_direction(hidden, want_hidden, 0.9999)
        for got, want in zip(states, want_states):
            self.assert_same_direction(got, want, 0.999)

    @patch.dict(os.environ, {STAGED_ENV: "1"})
    def test_host_q8_matches_q8_0_at_4096_tokens(self):
        length, budget = 4096, 2048
        ids = torch.randint(0, 200, (1, length + 8), generator=torch.Generator().manual_seed(4))

        def run(kv_mode):
            model = self.model(kv_mode, budget, packed=self.graph_packed)
            cache = model.make_cache(max_seq=length + 64)
            outputs = [model.prefill(ids[:, :length], cache, chunk=512)[0]]
            request_graph = kv_mode == "host_q8"  # staged mode must fall back to eager even when requested
            for step in range(4):  # single-token decode past the budget
                token = ids[:, length + step:length + step + 1]
                outputs.append(model.forward(token, cache=cache, use_cuda_graph=request_graph))
            outputs.append(model.forward(ids[:, length + 4:length + 8], cache=cache, use_cuda_graph=request_graph))
            self.assertEqual(cache.seen_tokens, length + 8)
            return cache, outputs

        with patch.object(tk, "qsa_sparse_attn_fwd", wraps=tk.qsa_sparse_attn_fwd) as kernel:
            host_cache, host = run("host_q8")
        self.assertFalse(host_cache.uses_uva_host)
        self.assertFalse(host_cache._cg_map)
        staged = [call for call in kernel.call_args_list if call.kwargs.get("valid_groups") is not None]
        self.assertGreater(len(staged), 0)
        self.assertLessEqual(host_cache.host_staging.buffer.nbytes, 8 << 20)
        for call in staged:
            self.assertEqual(call.args[1].device.type, "cuda")
        for li, keys in host_cache.k_cache.items():
            self.assertEqual(keys.device.type, "cpu", li)
            self.assertEqual(keys.dtype, torch.int8, li)
            self.assertTrue(keys.is_pinned(), li)
            self.assertEqual(host_cache.qsa_k_cmp[li].device.type, "cuda", li)
            self.assertEqual(host_cache.qsa_k_raw[li].shape[1], 8)
            self.assertTrue(host_cache.v_cache[li].is_pinned())
            self.assertTrue(host_cache.k_scale[li].is_pinned())
            self.assertTrue(host_cache.v_scale[li].is_pinned())

        gpu_cache, gpu = run("q8_0")
        self.assertEqual(next(iter(gpu_cache.k_cache.values())).device.type, "cuda")
        for step, (got, want) in enumerate(zip(host, gpu)):
            self.assertTrue(torch.equal(got, want), f"output {step} differs between host_q8 and q8_0")
        _, exact = run("bf16")
        for got, want in zip(host, exact):
            self.assert_same_direction(got, want, 0.999)

    @patch.dict(os.environ, {STAGED_ENV: "0"})
    def test_first_window_stays_entirely_on_gpu_after_rollback_across_wrap(self):
        model = self.model("host_q8", RING_CAP, packed=self.graph_packed)
        cache = model.make_cache(max_seq=RING_CAP + 8)
        self.assertTrue(cache.uses_uva_host)
        cache.ensure_verify_buffers()
        prompt = torch.randint(0, 200, (1, RING_CAP - 3), generator=torch.Generator().manual_seed(205))
        model.prefill(prompt, cache, chunk=512)
        model.forward(torch.tensor([[11]]), cache=cache)
        short_key, (short_graph, _) = next(iter(cache._cg_map.items()))
        start = cache.seen_tokens
        previous = {li: ctx.copy() for li, ctx in cache.ple_ctx.items()}
        model.forward(torch.tensor([[12, 13, 14, 15]]), cache=cache, record_hist=True)
        cache.rollback_verify(1, start, previous, [12])
        self.assertEqual(cache.seen_tokens, RING_CAP - 1)
        torch.cuda.current_stream().synchronize()
        for li in cache.k_ring:
            for backing, hot in zip(cache._kv_buffers(li), cache._ring_buffers(li)):
                torch.testing.assert_close(hot[:, :, :2].cpu(), backing[:, :, :2], rtol=0, atol=0)
            # All 4,096 rows are eligible in dense attention. Any cold read will yield NaN.
            cache.k_scale[li].fill_(float("nan"))
            cache.v_scale[li].fill_(float("nan"))
        logits = model.forward(torch.tensor([[19]]), cache=cache)
        self.assertTrue(torch.isfinite(logits).all().item())
        self.assertIs(cache._cg_map[short_key][0], short_graph)

    @patch.dict(os.environ, {STAGED_ENV: "0"})
    def test_uva_with_cpu_expert_routing_uses_eager_execution(self):
        model = self.model("host_q8", 32)
        cache = model.make_cache()
        self.assertTrue(cache.uses_uva_host)
        self.assertTrue(torch.isfinite(model.forward(torch.tensor([[7]]), cache=cache)).all().item())
        self.assertFalse(cache._cg_map)

    @patch.dict(os.environ, {STAGED_ENV: "0"})
    def test_uva_model_prefill_verify_rollback_growth_and_persistent_snapshot(self):
        from safetensors.torch import load, save

        host_model = self.model("host_q8", 32, packed=self.graph_packed)
        gpu_model = self.model("q8_0", 32, packed=self.graph_packed)
        start = 2 * RING_CAP - 2  # chunked prefill laps the ring, then verification crosses its second wrap
        host = host_model.make_cache(max_seq=start + 64)
        gpu = gpu_model.make_cache(max_seq=start + 64)
        self.assertTrue(host.uses_uva_host)
        self.assertIsNone(host.host_staging)
        self.assertEqual(host.ring_cap, RING_CAP)
        ring_fields = (("k_cache", "k_ring"), ("v_cache", "v_ring"),
                       ("k_scale", "k_ring_scale"), ("v_scale", "v_ring_scale"))

        def ring_pointers(cache):
            return {(name, li): buf.data_ptr() for _, name in ring_fields for li, buf in getattr(cache, name).items()}

        pointers = ring_pointers(host)
        prompt = torch.randint(0, 200, (1, start), generator=torch.Generator().manual_seed(203))
        want, want_hidden = gpu_model.prefill(prompt, gpu, chunk=512)
        got, got_hidden = host_model.prefill(prompt, host, chunk=512)
        torch.testing.assert_close(got, want, rtol=0, atol=0)
        torch.testing.assert_close(got_hidden, want_hidden, rtol=0, atol=0)

        def forward(host_cache, tokens, *, verify=False):
            ids = torch.tensor([tokens])
            want = gpu_model.forward(ids, cache=gpu, use_cuda_graph=True, record_hist=verify)
            got = host_model.forward(ids, cache=host_cache, use_cuda_graph=True, record_hist=verify)
            return got, want

        proposals = [41, 42, 43, 44]
        previous = [{li: ctx.copy() for li, ctx in cache.ple_ctx.items()} for cache in (host, gpu)]
        torch.testing.assert_close(*forward(host, proposals, verify=True), rtol=0, atol=0)
        self.assertEqual(len(host._cg_map), 1)
        verify_key, (verify_graph, _) = next(iter(host._cg_map.items()))
        for cache, ctx in zip((host, gpu), previous):
            self.assertEqual(cache.seen_tokens, start + 4)
            cache.rollback_verify(1, start, ctx, proposals[:1])
            self.assertEqual(cache.seen_tokens, start + 1)

        # The rejected proposals left stale ring slots. Decode at the rolled-back position,
        # then replay the same four-token graph with new tokens and new positions.
        torch.testing.assert_close(*forward(host, [113]), rtol=0, atol=0)
        got, want = forward(host, [117, 114, 118, 119], verify=True)
        self.assertIs(host._cg_map[verify_key][0], verify_graph)
        self.assertEqual(len(host._cg_map), 2)
        # Grow immediately after the replay, while its writes can still be in flight.
        old_cap = host.cap
        host.ensure_capacity(old_cap + 1)
        gpu.ensure_capacity(old_cap + 1)
        self.assertGreater(host.cap, old_cap)
        self.assertEqual(ring_pointers(host), pointers)
        self.assertFalse(host._cg_map)
        torch.testing.assert_close(got, want, rtol=0, atol=0)

        got, want = forward(host, [121])
        snapshot = load(save(host.snapshot_cpu()))  # round-trip the persistent safetensors representation
        torch.testing.assert_close(got, want, rtol=0, atol=0)
        self.assertEqual(len(host._cg_map), 1)
        restored = host_model.make_cache(max_seq=host.cap)
        restored.restore_from_snapshot(snapshot)
        seen = start + 7
        self.assertEqual(restored.seen_tokens, seen)
        self.assertEqual(gpu.seen_tokens, seen)
        slots = torch.arange(seen - RING_CAP, seen, device=DEV) % RING_CAP
        for backing_name, ring_name in ring_fields:
            for li, device_buf in getattr(gpu, backing_name).items():
                backing = getattr(restored, backing_name)[li]
                hot = getattr(restored, ring_name)[li]
                self.assertTrue(backing.is_pinned())
                self.assertEqual(hot.shape, (*device_buf.shape[:2], RING_CAP, device_buf.shape[-1]))
                self.assertEqual(hot.device, device_buf.device)
                torch.testing.assert_close(backing[:, :, :seen], device_buf[:, :, :seen].cpu(), rtol=0, atol=0)
                torch.testing.assert_close(hot.index_select(2, slots), device_buf[:, :, seen - RING_CAP:seen],
                                           rtol=0, atol=0)
        # Only the host model was restored. The device model continues with its uninterrupted cache.
        torch.testing.assert_close(*forward(restored, [123, 124, 125, 126], verify=True), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
