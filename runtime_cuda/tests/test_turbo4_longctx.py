"""Exercise Turbo4's sequence growth, chunked prefill, and CUDA kernel parity."""
from collections import defaultdict
from contextlib import nullcontext
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from runtime_cuda import LoadedModel, stream_tokens
from runtime_cuda.turbo4 import Turbo4CUDAEngine, fullattn


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.delenv("LAMQ_TURBO4_SPLIT_KV", raising=False)
    monkeypatch.setattr(Turbo4CUDAEngine, "_load_cuda", lambda self, variant: None)
    e = Turbo4CUDAEngine(tmp_path, device="cpu")
    e.M_max = 32
    e.H = 3
    e.S_all = torch.zeros(2, 3)
    e.conv_all = torch.zeros(2, 4)
    e.base_pos_buf = torch.zeros(1, dtype=torch.int32)
    e.mtp_pos_buf = torch.zeros_like(e.base_pos_buf)
    e.draft_tok_buf = torch.zeros(e.M_max, dtype=torch.int32)
    e.argmax_buf = torch.zeros_like(e.draft_tok_buf)
    e.step0_tok4_buf = torch.zeros(1, 4, dtype=torch.int32)
    e.step0_lp4_buf = torch.zeros(1, 4)
    e.mtp_h0_buf = torch.zeros(1, e.H)
    return e


@pytest.mark.parametrize("override,expected", [
    (None, [False, False, True, True]),
    ("0", [False] * 4),
    ("1", [True] * 4),
])
def test_split_kv_decode_selection(engine, monkeypatch, override, expected):
    if override is not None:
        monkeypatch.setenv("LAMQ_TURBO4_SPLIT_KV", override)
    for capacity, enabled in zip((128, 4096, 4097, 262144), expected):
        engine.max_seq = capacity
        assert engine._use_split_kv_decode() is enabled


def _split_workspace(engine):
    engine._alloc_split_kv_buffers()
    return engine.q_prep_buf, engine.split_m, engine.split_l, engine.split_acc


def test_split_kv_workspace_size(engine):
    engine.max_seq = 262144
    assert fullattn.NUM_SPLITS == 32
    workspace = _split_workspace(engine)
    assert [b.shape for b in workspace] == [
        (4, 128, 256), (4, 32, 32, 4), (4, 32, 32, 4), (4, 32, 32, 4, 256),
    ]
    assert [b.dtype for b in workspace] == [torch.bfloat16] + [torch.float32] * 3
    assert all(b.is_contiguous() for b in workspace)
    storages = {b.untyped_storage().data_ptr(): b.untyped_storage().nbytes() for b in workspace}
    assert sum(storages.values()) <= 20 * 1024**2


@pytest.mark.parametrize("config,limit", [
    ({"text_config": {"max_position_embeddings": 262144}, "max_position_embeddings": 8192}, 262144),
    ({"text_config": {}, "max_position_embeddings": 16384}, 16384),
    ({}, 262144),
])
def test_configured_context_limit(engine, config, limit):
    path = engine.model_dir
    (path / "config.json").write_text(json.dumps(config))
    target = Turbo4CUDAEngine(path, device="cpu")
    loaded = LoadedModel(target, path, path, "turbo4", 0)
    assert loaded.context_limit == limit
    assert target.max_seq == 4096
    for valid in (1, limit):
        assert Turbo4CUDAEngine(path, device="cpu", max_seq=valid).max_seq == valid
    for invalid in (0, limit + 1):
        with pytest.raises(ValueError, match="max_seq"):
            Turbo4CUDAEngine(path, device="cpu", max_seq=invalid)
    loaded.target = SimpleNamespace(max_seq=4096)
    assert loaded.context_limit == 4096


def test_cache_growth_and_graph_recapture(engine, monkeypatch):
    e = engine
    e._inv_freq = torch.tensor([1., 0.125])
    e._rope_scale = 1.25
    e._set_rope_tables(e.max_seq)
    cache_names = ("K_all", "V_all", "mtp_K", "mtp_V")
    for index, name in enumerate(cache_names):
        shape = (2, 2, e.max_seq, 1) if index < 2 else (2, e.max_seq, 1)
        buf = torch.empty(shape, dtype=torch.bfloat16)
        buf.copy_((torch.arange(buf.numel()).reshape(shape) + index) % 251)
        setattr(e, name, buf)
    state = (e.S_all, e.conv_all, e.base_pos_buf, e.mtp_pos_buf, e.draft_tok_buf,
             e.step0_tok4_buf, e.step0_lp4_buf, e.mtp_h0_buf)
    for i, buf in enumerate(state, start=1):
        buf.fill_(i)
    preserve = 4073
    e.base_pos_buf.fill_(preserve)
    e.mtp_pos_buf.fill_(preserve)
    expected_state = [buf.clone() for buf in state]
    expected_kv = [getattr(e, name)[..., :preserve, :].clone() for name in cache_names]
    original_cos, original_sin = e.cos_tab, e.sin_tab
    e.graph_pool = object()
    e.dense_graph = object()
    e.verify_graphs, e.draft_graphs, e.mtp_sync_graphs = ({"old": object()} for _ in range(3))
    captures = []

    def warmup():
        # Simulate a fully accepted 32-token tree on each warmup and capture.
        assert e.base_pos_buf.item() == e.mtp_pos_buf.item() == 0
        for name in cache_names:
            getattr(e, name)[..., :e.M_max, :].fill_(-10)
        for buf in state:
            buf.fill_(e.M_max)

    def recapture():
        assert e.dense_graph is None
        assert not (e.verify_graphs or e.draft_graphs or e.mtp_sync_graphs)
        assert e._use_split_kv_decode()
        e.dense_graph = e._capture_graph(warmup)
        for graphs in (e.verify_graphs, e.draft_graphs, e.mtp_sync_graphs):
            graphs["new"] = object()
        captures.append(e.max_seq)

    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    monkeypatch.setattr(torch.cuda, "graph", lambda *args, **kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", object)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: pytest.fail("CPU cache release"))
    e._capture_default_graphs = recapture

    original = (e.K_all, e.V_all, e.mtp_K, e.mtp_V, e.graph_pool, e.dense_graph)
    for needed in (1, 4095, 4096):
        e._ensure_seq(needed, preserve=preserve)
    with pytest.raises(ValueError, match="Requested sequence length 262145 exceeds Turbo4 context limit 262144"):
        e._ensure_seq(262145)
    assert all(a is b for a, b in zip(original, (e.K_all, e.V_all, e.mtp_K, e.mtp_V, e.graph_pool, e.dense_graph)))
    assert not captures
    assert not e._use_split_kv_decode()

    e._ensure_seq(4097, preserve=preserve)
    assert captures == [8192]
    assert e.graph_pool is not original[-2]
    for name, expected in zip(cache_names, expected_kv):
        grown = getattr(e, name)
        assert grown.shape[-2] == 8192
        assert torch.equal(grown[..., :preserve, :], expected)
    assert all(torch.equal(actual, expected) for actual, expected in zip(state, expected_state))
    assert torch.equal(e.cos_tab[:4096], original_cos)
    assert torch.equal(e.sin_tab[:4096], original_sin)
    freqs = 8191 * e._inv_freq.repeat(2)
    assert torch.equal(e.cos_tab[-1], freqs.cos() * e._rope_scale)
    assert torch.equal(e.sin_tab[-1], freqs.sin() * e._rope_scale)

    e._ensure_seq(20001)  # round up to a 256-token boundary
    e._ensure_seq(262143)
    e._ensure_seq(262144)
    assert captures == [8192, 20224, 262144]
    assert e.max_seq == e.context_limit
    assert all(getattr(e, name).shape[-2] == e.max_seq for name in cache_names)
    assert all(not buf.count_nonzero() for buf in (e.S_all, e.conv_all, e.base_pos_buf, e.mtp_pos_buf))


@pytest.mark.parametrize("length", [1, 15, 16, 17, 32, 37])
@pytest.mark.parametrize("fused,temperature", [(False, 0.), (True, 0.), (True, 0.7)])
def test_prefill_matches_full_stack(engine, length, fused, temperature):
    e = engine
    e.mtp_variant = "eagle3_v5" if fused else "eagle3_v4"
    e.has_3layer_fuse = fused
    e.x_buf, e.h10_buf, e.h20_buf = (torch.empty(e.M_max, e.H, dtype=torch.bfloat16) for _ in range(3))
    e.mtp_cat_buf = torch.empty(e.M_max, 2 * e.H)
    e.mtp_fuse_delta = torch.empty(e.M_max, e.H)
    e.mtp_fuse_rht = e.mtp_W_fuse = None
    e.causal_depths = [torch.arange(k) for k in range(1, 17)]
    e.causal_masks = [(1 << (d + 1)) - 1 for d in e.causal_depths]
    ids = list(range(50, 50 + length))
    h31 = torch.arange(length * e.H, dtype=torch.bfloat16).reshape(length, e.H)
    h10, h20 = h31 - 20, h31 + 10
    expected_tok = 1 if temperature else ids[-1] + 10
    shifted = torch.tensor(ids[1:] + [expected_tok], dtype=torch.int32)
    calls = []
    storage = set()

    def target(*args, **kwargs):
        t = e.base_pos_buf.item()
        assert e.draft_tok_buf[0].item() == ids[t]
        e.x_buf[0].copy_(h31[t])
        e.h10_buf[0].copy_(h10[t])
        e.h20_buf[0].copy_(h20[t])
        e.argmax_buf[0] = ids[t] + 10
        e.base_pos_buf.add_(1)
        if kwargs.get("return_logits"):
            return torch.tensor([[-torch.inf, 0.]])

    def fuse(a, b, signs, out):
        out.copy_(torch.cat((a, b), dim=-1))

    def sync(h, tokens, pos, depths, mask, *, h_delta, **kwargs):
        start = pos.item()
        end = start + len(tokens)
        calls.append((start, end))
        assert e.base_pos_buf.item() == end  # The block is synced before the next target token.
        assert torch.equal(h, h31[start:end])
        assert torch.equal(tokens, shifted[start:end])
        assert torch.equal(depths, torch.arange(end - start))
        assert torch.equal(mask, (1 << (depths + 1)) - 1)
        if fused:
            assert torch.equal(h_delta, h10[start:end].float() + h20[start:end].float())
        else:
            assert h_delta is None
        storage.add(h.untyped_storage().data_ptr())
        assert h.untyped_storage().nbytes() == 16 * e.H * h.element_size()

    e.dense_graph = SimpleNamespace(replay=target)
    e._forward_target_body = target
    e._k = {"fuse_h10_h20": fuse}
    e._mm_mtp_out = lambda x, weight, out: out.copy_(x[:, :e.H] + x[:, e.H:])
    e._mtp_step_static = sync
    if temperature:
        e.max_seq = e.context_limit = length + 1  # Only one slot of headroom.
    e._ensure_seq = Mock(wraps=e._ensure_seq)
    assert e.prefill(ids, temperature=temperature, prefill_chunk=1) == expected_tok
    e._ensure_seq.assert_called_once_with(min(length + 64, e.context_limit), preserve=0)
    assert calls == [(s, min(s + 16, length)) for s in range(0, length, 16)]
    assert len(storage) == 1
    assert e.mtp_pos_buf.item() == length
    assert e.draft_tok_buf[0].item() == expected_tok


@pytest.mark.parametrize("mode", ["dense", "autospec32"])
@pytest.mark.parametrize("prompt_length,capacity,limit", [(5, 72, 130), (4016, 4096, 4160)])
def test_stream_grows_at_committed_position_and_finishes_at_native_limit(
    engine, monkeypatch, mode, prompt_length, capacity, limit,
):
    e = engine
    e.max_seq, e.context_limit = capacity, limit
    e.mtp_variant = "eagle3_v5"
    e.sync_pack_buf = torch.zeros(34, dtype=torch.int32)
    e.win_nodes_buf = torch.full((32,), -1, dtype=torch.int32)
    e.acc_toks_buf = torch.full_like(e.win_nodes_buf, -1)
    growth = []
    dense_positions = []
    verify_positions = []
    # At 4096, a three-token acceptance starting at 4055 would straddle the dense kernel switch.
    switch = 4057 if capacity == 4096 else None

    def check_kernel(pos):
        assert e._use_split_kv_decode() is (switch is not None and pos >= switch)

    def prefill(ids, **kwargs):
        e.base_pos_buf.fill_(len(ids))
        e.mtp_pos_buf.fill_(len(ids))
        e.draft_tok_buf[0] = len(ids)
        return len(ids)

    def ensure(needed, *, preserve):
        assert preserve == e.base_pos_buf.item()
        if needed > e.max_seq:
            growth.append((needed, preserve))
            e.max_seq = needed

    def dense():
        pos = e.base_pos_buf.item()
        assert pos < e.max_seq and e.draft_tok_buf[0].item() == pos
        check_kernel(pos)
        dense_positions.append(pos)
        e.argmax_buf[0] = pos + 1
        e.base_pos_buf.add_(1)

    def verify():
        pos = e.base_pos_buf.item()
        assert pos == e.mtp_pos_buf.item() == e.draft_tok_buf[0].item()
        assert pos + e.M_max <= e.max_seq
        verify_positions.append(pos)
        for step in range(3):
            check_kernel(pos + step)
        e.sync_pack_buf[:4] = torch.tensor([3, pos + 1, pos + 2, pos + 3])
        e.base_pos_buf.add_(3)

    def sync(count):
        e.mtp_pos_buf.add_(count)
        assert torch.equal(e.base_pos_buf, e.mtp_pos_buf)
        if count == 1:
            assert e.win_nodes_buf[0].item() == 0
            assert e.acc_toks_buf[0].item() == e.mtp_pos_buf.item()
        e.draft_tok_buf[0] = e.mtp_pos_buf[0]

    e.prefill = prefill
    e._ensure_seq = ensure
    e.dense_graph = SimpleNamespace(replay=dense)
    e.verify_graphs = {"dyn32": SimpleNamespace(replay=verify)}
    e.draft_graphs = {"dyn32_d5": SimpleNamespace(replay=lambda: None)}
    e.mtp_sync_graphs = {1: SimpleNamespace(replay=lambda: sync(1)), 3: SimpleNamespace(replay=lambda: sync(3))}
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    ids = list(range(prompt_length))
    with pytest.raises(ValueError, match=f"{limit + 1} exceeds Turbo4 context limit {limit}"):
        list(e.stream_tokens(ids, mode=mode, max_tokens=limit - prompt_length + 1))
    assert list(e.stream_tokens(ids, mode=mode, max_tokens=limit - prompt_length)) == list(range(prompt_length, limit))
    first_growth = switch if switch is not None else (33 if mode == "dense" else 35)
    assert growth == [(limit, first_growth)]
    assert dense_positions[-1] == limit - 2
    if mode != "dense":
        assert any(pos < first_growth for pos in verify_positions)
        assert any(pos >= first_growth for pos in verify_positions)
        assert all(pos + e.M_max > limit or (switch is not None and pos < switch) for pos in dense_positions)


@pytest.mark.parametrize("prefix", [0, 254])
def test_cpu_chunk_attention_matches_unchunked_causal_gqa(prefix):
    from runtime_cuda.turbo4.fullattn import triton_fullattn_prefill

    gen = torch.Generator().manual_seed(213)
    length, capacity, scale = 13, prefix + 21, 0.09375
    q = torch.randn(16, length, 256, generator=gen).bfloat16()
    k, v = (torch.randn(4, capacity, 256, generator=gen).bfloat16() for _ in range(2))
    # Only the independent oracle expands KV heads and builds a full causal mask.
    keys, values = (t[:, :prefix + length].float().repeat_interleave(4, dim=0) for t in (k, v))
    scores = (q.float() @ keys.transpose(1, 2)) * scale
    future = torch.arange(prefix + length) > prefix + torch.arange(length)[:, None]
    expected = (scores.masked_fill(future, -torch.inf).softmax(-1) @ values).transpose(0, 1)

    chunks = []
    for start, end in ((0, 5), (5, 12), (12, 13)):
        chunk = triton_fullattn_prefill(q[:, start:end].contiguous(), k, v, prefix + start, scale=scale)
        assert chunk.shape == (end - start, 16, 256)
        assert chunk.dtype == torch.bfloat16 and chunk.is_contiguous()
        chunks.append(chunk)
    torch.testing.assert_close(torch.cat(chunks).float(), expected, rtol=0.016, atol=0.004)


def test_prefill_humming_strips_preserve_tail_and_output_bounds(engine):
    e = engine
    x = torch.arange(67 * 2).reshape(67, 2).bfloat16()
    buf = x.new_full((69, e.H), -1)
    e.delta_buf = x.new_empty((32, e.H))
    launches = []

    def humming(block, weight, out):
        launches.append(block.shape[0])
        assert block.shape == (32, 2) and out.shape == (32, e.H)
        return out.copy_(block[:, :1] + block[:, 1:])

    e._humming_mm = humming
    e._mm_out_prefill(x, ("humming", None, None, None, e.H, 2), out=buf[1:-1])
    assert launches == [32, 32, 32]
    assert torch.equal(buf[1:-1], (x[:, :1] + x[:, 1:]).expand(-1, e.H))
    assert (buf[[0, -1]] == -1).all()


def test_machete_prefill_selects_large_batch_schedule(engine):
    engine._mm_wide = Mock()
    weight = ("machete",)
    for rows, expected in ((32, "decode"), (33, None), (256, None)):
        x = torch.empty(rows, 1)
        engine._mm_wide_prefill(x, weight, schedule="decode")
        engine._mm_wide.assert_called_with(x, weight, schedule=expected)


def _install_cpu_prefill_kernels(e):
    """Run both production prefill loops with scalar features and deterministic CPU operators."""
    e.H, e.vocab_size, e.max_seq = 1, 16, 96
    e.has_3layer_fuse, e.mtp_variant = True, "eagle3_v5"
    e.sc_lm = e.sc_qkv = e.sc_gu = None
    e.embed_w = torch.arange(e.vocab_size, dtype=torch.bfloat16)[:, None]
    e.sl32_ids_t = torch.arange(e.vocab_size, dtype=torch.int32).flip(0)
    calls = defaultdict(list)

    def packed(name, width=1):
        return ("marlin", name, None, width, 1)

    # Keep all residual updates, including the snapshots after layers 10 and 20.
    layer = dict(W_gate_up=packed("target_gu", 2), W_down=packed("target_down"))
    for name in ("in_norm_w", "post_norm_w", "rht_attn_in", "rht_attn_out", "q_norm_w",
                 "k_norm_w", "rht_mlp_in", "rht_mlp_down"):
        layer[name] = None
    e.layers = []
    for i in range(32):
        if i % 4 == 3:
            e.layers.append(dict(layer, is_fa=True, fa_slot=i // 4, W_qkv=packed("target_qkv"),
                                 W_o=packed("target_o")))
        else:
            e.layers.append(dict(layer, is_fa=False, dn_slot=i - i // 4, W_qkvzba=packed("target_qkvzba"),
                                 W_out=packed("target_o"), conv1d_w=None, A_exp_neg=None, dt_bias=None,
                                 dn_norm_w=None, dn_norm_eps=1e-6))
    e.lm_head, e.short32k = (packed(name, e.vocab_size) for name in ("lm_head", "short32k"))
    for name in ("mtp_fc", "mtp_W_qkv", "mtp_W_o", "mtp_W_down", "mtp_W_fuse"):
        setattr(e, name, packed(name))
    e.mtp_W_gu = packed("mtp_W_gu", 2)
    for name in ("cos_tab", "sin_tab", "final_norm_w", "rht_lm", "mtp_fuse_rht", "mtp_pre_e_w",
                 "mtp_pre_h_w", "mtp_fc_rht", "mtp_in_norm_w", "mtp_qkv_rht", "mtp_k_norm_w",
                 "mtp_q_norm_w", "mtp_o_rht", "mtp_post_norm_w", "mtp_gu_rht", "mtp_down_rht",
                 "mtp_norm_w"):
        setattr(e, name, None)
    for name in ("x_buf", "h_buf", "h10_buf", "h20_buf", "delta_buf", "core_buf", "act_buf",
                 "mtp_x_buf", "mtp_qkv_buf", "mtp_fuse_delta", "mtp_cat_buf", "mtp_gu_buf"):
        width = 2 if name in ("mtp_cat_buf", "mtp_gu_buf") else 1
        setattr(e, name, e.embed_w.new_empty((e.M_max, width)))
    e.mtp_h0_buf = e.embed_w.new_empty((1, e.H))
    e.K_all, e.V_all = (e.embed_w.new_zeros((8, 1, e.max_seq, 1)) for _ in range(2))
    e.S_all, e.conv_all = torch.zeros(24, 1), e.embed_w.new_zeros((24, 1))
    e.mtp_K, e.mtp_V = (e.embed_w.new_zeros((1, e.max_seq, 1)) for _ in range(2))
    e.causal_depths = [torch.arange(n, dtype=torch.int32) for n in range(1, e.M_max + 1)]
    e.causal_masks = [((1 << (d.long() + 1)) - 1).to(torch.uint32) for d in e.causal_depths]
    e.t1_depth, e.t1_mask = e.causal_depths[0], e.causal_masks[0]
    e.t1_path = e.t1_depth[None]
    e.t1_anc3 = torch.tensor([[-3, -2, -1]], dtype=torch.int32)

    def project(x, weight, out=None):
        _, name, _, width, _ = weight
        calls[name].append(len(x))
        v = x[:, :1].float()
        if name in ("lm_head", "short32k"):
            v = -(v.remainder(width) - torch.arange(width)).abs()
        elif name in ("mtp_W_fuse", "mtp_fc"):
            v = v + 0.5 * x[:, 1:2].float()
        elif name.endswith(("_o", "_down")):
            v = 0.25 + v.remainder(5) * 0.25
        y = v.bfloat16().expand(-1, width).contiguous()
        return y if out is None else out.copy_(y)

    def norm(x, delta, w, signs, *, out):
        if delta is not None:
            x.add_(delta)
        return out.copy_(x)

    def kv(qkv, kw, cos, sin, base, depths, k, v, *, max_seq, write_to_cache):
        assert write_to_cache
        positions = base.item() + depths.long()
        k[0, positions, 0] = qkv[:, 0]
        v[0, positions, 0] = (0.5 * qkv[:, 0].float() + positions).bfloat16()
        if k.data_ptr() == e.mtp_K.data_ptr():
            calls["mtp_cache_positions"].append(positions.tolist())

    def attend(q, k, v, positions):
        # The result depends on the query and every previously committed key and value.
        sums = (k[0, :, 0].float() + v[0, :, 0].float()).cumsum(0)
        return (q[:, 0].float() + sums[positions] / (positions + 1)).bfloat16()[:, None]

    def tree(qkv, qw, cos, sin, k, v, kt, vt, base, depths, mask, signs, out, *, max_seq, tree_mode):
        assert tree_mode == 2 or (tree_mode == 0 and depths.tolist() == [0])
        positions = base.item() + depths.long()
        if k.data_ptr() == e.mtp_K.data_ptr():
            calls["mtp_tree"].append((tree_mode, positions.tolist()))
        return out.copy_(attend(qkv, k, v, positions))

    def prefill_attn(q, k, v, start):
        return attend(q[0], k, v, start + torch.arange(q.shape[1]))[:, None, :]

    def dn(q, w, conv, state, a, bias, nw, signs, path, anc3, *, core_out_fp16, update_inplace, norm_eps):
        assert update_inplace and path.tolist() == [list(range(len(q)))]
        assert torch.equal(anc3, e.t1_anc3.expand(len(q), 3))
        sums = state + q[:, 0].float().cumsum(0)
        previous = torch.cat((conv, q[:-1, 0]))
        core_out_fp16[:, 0].copy_(sums + previous)
        state.copy_(sums[-1:])
        conv.copy_(q[-1:, 0])

    def mtp_cat(embed, tokens, h, ew, hw, signs, out, *, h_delta, win_nodes=None):
        taps = (h, h_delta) if h_delta is not None else (h,)
        calls["mtp_inputs"].append(torch.cat((tokens[:, None], *taps), dim=1).clone())
        hidden = h + h_delta if h_delta is not None else h
        return out.copy_(torch.cat((embed[tokens.long()], hidden), dim=1))

    def top4(logits, ids, out_tok, out_lp):
        calls["top4"].append(len(logits))
        values, indices = logits.float().log_softmax(dim=1).topk(4)
        out_tok.copy_(ids[indices])
        out_lp.copy_(values)

    e._marlin_mm = project
    e._k = dict(add_rmsnorm_rht128=norm, dn_tree=dn, fa_kv_prep=kv, fa_tree=tree, fa_prefill=prefill_attn,
                fa_q_prep=lambda qkv, qw, cos, sin, start: qkv[None, :, :1],
                fa_gate=lambda attn, qkv, signs, out: out.copy_(attn[:, 0]),
                silu_mul_rht128=lambda gu, signs, *, out: out.copy_(gu[:, :1]),
                fuse_h10_h20=lambda a, b, signs, out: out.copy_(torch.cat((a, b), dim=1)),
                argmax_bf16=lambda logits, out: out.copy_(logits.argmax(dim=1)),
                mtp_cat=mtp_cat, topk4_sl=top4)
    e.dense_graph = SimpleNamespace(replay=lambda: e._forward_target_body(1, tree_name=None))
    return calls


@pytest.mark.parametrize("fused", [False, True])
def test_chunked_target_and_final_only_mtp_match_full_stack(engine, monkeypatch, fused):
    e = engine
    calls = _install_cpu_prefill_kernels(e)
    e.has_3layer_fuse = fused
    ids = [4, 2, 1, 8, 3, 7, 6, 9]
    monkeypatch.setenv("LAMQ_TURBO4_PREFILL_CHUNK", "3")
    expected_token = e.prefill(ids, prefill_chunk=1)
    expected_inputs = torch.cat(calls["mtp_inputs"])
    state = (e.K_all, e.V_all, e.S_all, e.conv_all, e.mtp_K, e.mtp_V, e.mtp_h0_buf, e.step0_tok4_buf, e.step0_lp4_buf)
    expected_state = [buf.clone() for buf in state]
    assert calls["lm_head"] == [1] * len(ids)
    assert calls["mtp_tree"] == [(2, list(range(len(ids))))]
    assert expected_inputs[:, 0].tolist() == ids[1:] + [expected_token]

    # Replaying on top of the oracle's caches could hide a dropped intermediate write.
    for buf in (e.K_all, e.V_all, e.mtp_K, e.mtp_V):
        buf.zero_()
        buf[..., :len(ids), :].fill_(torch.nan)
    e.mtp_h0_buf.fill_(torch.nan)
    e.draft_tok_buf.fill_(-1)
    e.step0_tok4_buf.fill_(-1)
    e.step0_lp4_buf.fill_(torch.nan)
    calls.clear()
    assert e.prefill(ids) == expected_token
    sizes = [3, 3, 2]
    assert calls["target_qkv"] == [n for n in sizes for _ in range(8)]
    assert calls["target_qkvzba"] == [n for n in sizes for _ in range(24)]
    assert calls["lm_head"] == [1]
    assert calls["mtp_fc"] == calls["mtp_W_qkv"] == sizes
    assert calls["mtp_W_fuse"] == (sizes if fused else [])
    assert calls["mtp_cache_positions"] == [[0, 1, 2], [3, 4, 5], [6, 7]]
    assert calls["mtp_tree"] == [(0, [len(ids) - 1])]
    for name in ("mtp_W_o", "mtp_W_gu", "mtp_W_down", "short32k", "top4"):
        assert calls[name] == [1], name
    assert torch.equal(torch.cat(calls["mtp_inputs"]), expected_inputs)
    for buf, ref in zip(state, expected_state):
        assert torch.equal(buf.view(torch.uint8), ref.view(torch.uint8))
    assert e.base_pos_buf.item() == e.mtp_pos_buf.item() == len(ids)
    assert e.draft_tok_buf[0].item() == expected_token


def test_forced_split_kv_reuses_workspace_across_target_and_mtp(engine, monkeypatch):
    _install_cpu_prefill_kernels(engine)
    monkeypatch.setenv("LAMQ_TURBO4_SPLIT_KV", "1")
    workspace = _split_workspace(engine)
    attend = engine._k["fa_tree"]
    calls = []

    def split(*args, **kwargs):
        assert all(actual is allocated for actual, allocated in zip(kwargs.pop("workspace"), workspace, strict=True))
        calls.append((kwargs["tree_mode"], args[4].data_ptr()))
        return attend(*args, **kwargs)

    engine._k.update(fa_split_kv=split, fa_tree=lambda *a, **kw: pytest.fail("Split KV was forced"))
    ids = [4, 2, 1]
    engine.prefill(ids, prefill_chunk=1)
    dense_layers = [(0, k.data_ptr()) for k in engine.K_all]
    assert calls == dense_layers * len(ids) + [(2, engine.mtp_K.data_ptr())]


def test_public_chunk_override_preserves_sampled_prefill_logits(engine, monkeypatch):
    e = engine
    calls = _install_cpu_prefill_kernels(e)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setenv("LAMQ_TURBO4_PREFILL_CHUNK", "1")
    e._sample_token = Mock(wraps=e._sample_token)
    model = LoadedModel(e, e.model_dir, e.model_dir, "turbo4", 0)
    ids = [2, 6, 4, 1, 3]
    options = dict(max_tokens=1, temperature=0.7, seed=125)
    expected = list(stream_tokens(model, ids, **options))
    expected_logits = e._sample_token.call_args.args[0].clone()
    assert calls["lm_head"] == [1] * len(ids)

    calls.clear()
    assert list(stream_tokens(model, ids, prefill_chunk=2, **options)) == expected
    assert torch.equal(e._sample_token.call_args.args[0], expected_logits)
    assert calls["target_qkv"] == [n for n in (2, 2, 1) for _ in range(8)]
    assert calls["lm_head"] == [1]
    assert not calls["mtp_fc"]


@pytest.fixture
def cuda_device():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Turbo4 kernels require a CUDA device with bfloat16 support")
    pytest.importorskip("cupy")
    return torch.device("cuda", torch.cuda.current_device())


class _SplitKVCase:
    """One attention layer with real kernels, synthetic projections, and a single KV cache."""

    def __init__(self, engine, capacity):
        engine.max_seq = self.capacity = capacity
        self.workspace = _split_workspace(engine)
        self.device = engine.device
        gen = torch.Generator(device=self.device).manual_seed(743)

        def rand(*shape):
            return torch.randn(*shape, device=self.device, dtype=torch.bfloat16, generator=gen)

        self.qkv = rand(32, 10240)
        self.qw, self.kw = (rand(256) * 0.15 for _ in range(2))
        self.signs = (rand(4096) >= 0).float().mul_(2).sub_(1)
        engine._inv_freq = 10000.0 ** (-torch.arange(0, 64, 2, device=self.device) / 64)
        engine._rope_scale = 1.0
        engine._set_rope_tables(capacity)
        self.tables = (engine.cos_tab, engine.sin_tab)
        # Direct BF16 allocation keeps the single layer's full 256K cache at 1 GiB.
        self.cache = (rand(4, capacity, 256), rand(4, capacity, 256))
        self.tmp = tuple(self.qkv.new_full((32, 4, 256), torch.nan) for _ in range(2))
        self.steps = torch.arange(32, dtype=torch.int32, device=self.device)
        self.single_mask = torch.ones(1, dtype=torch.uint32, device=self.device)

    def prepare(self, qkv, pos, depths, dest, *, write_to_cache):
        fullattn.sm90_fullattn_kv_prep(qkv, self.kw, *self.tables, pos, depths, *dest,
                                      max_seq=self.capacity, write_to_cache=write_to_cache)

    def attend(self, qkv, pos, depths, masks, out, *, mode, legacy=False):
        args = (qkv, self.qw, *self.tables, *self.cache, *(self.tmp if mode == 1 else (None, None)),
                pos, depths, masks, self.signs, out)
        if legacy:
            fullattn.sm90_fullattn_tree_attn_rht128(*args, max_seq=self.capacity, tree_mode=mode)
        else:
            fullattn.sm90_fullattn_split_kv_rht128(*args, max_seq=self.capacity, tree_mode=mode,
                                                  workspace=self.workspace)

    def dense_reference(self, start, paths):
        """Materialize each branch directly from its QKV rows, independent of masks and K_tmp."""
        start_gpu = self.steps.new_tensor([start])
        pos = start_gpu.clone()
        out = self.qkv.new_full((len(paths), 4096), torch.nan)
        # One upload for all path indices keeps the host from synchronizing between single-node launches.
        indices = torch.tensor([node for path in paths for node in path], device=self.device, dtype=torch.long)
        branches = self.qkv.index_select(0, indices).split([len(path) for path in paths])
        for row, (path, branch) in enumerate(zip(paths, branches)):
            self.prepare(branch, start_gpu, self.steps[:len(path)], self.cache, write_to_cache=True)
            pos.fill_(start + len(path) - 1)
            node = path[-1]
            self.attend(self.qkv[node:node+1], pos, self.steps[:1], self.single_mask, out[row:row+1], mode=0)
        return out


@pytest.fixture
def split_case(engine, cuda_device, monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.setenv("LAMQ_TURBO4_SPLIT_KV", "1")
    engine.device = cuda_device
    return lambda capacity: _SplitKVCase(engine, capacity)


def _path_masks(paths, device):
    return torch.tensor([sum(1 << slot for slot in path) for path in paths], dtype=torch.uint32, device=device)


def _check_split_output(case, qkv, pos, depths, masks, actual, start, paths, *, mode):
    # Run the old kernel before the dense reference overwrites the suffix of the shared cache.
    legacy = torch.full_like(actual, torch.nan)
    case.attend(qkv, pos, depths, masks, legacy, mode=mode, legacy=True)
    max_abs_diff = (actual.float() - legacy.float()).abs().max().item()
    assert max_abs_diff < 2e-2, (start, mode, max_abs_diff)
    expected = case.dense_reference(start, paths)
    bits, expected_bits = actual.view(torch.int16), expected.view(torch.int16)
    assert torch.equal(bits, expected_bits), (
        f"Split KV differs from single-token decode at base={start}, mode={mode}, "
        f"rows={(bits != expected_bits).any(dim=1).nonzero().flatten().tolist()}"
    )


def test_cuda_split_kv_branched_tree_graph_matches_every_dense_node(split_case):
    # Three long branches, two sharing a parent below the root. Node 31 sets the high mask bit.
    parents = [-1, 0, 0, 1, 1, 2] + list(range(3, 29))
    paths = [[0]]
    for node, parent in enumerate(parents[1:], 1):
        paths.append([*paths[parent], node])
    starts = (0, 60, 127, 16250, 32760)
    depth = [len(path) - 1 for path in paths]
    assert all(start + max(depth) >= (start // 64 + 1) * 64 for start in starts[1:])
    capacity = 262144
    last_base = capacity - 1 - max(depth)
    case = split_case(capacity)
    depths = case.steps.new_tensor(depth)
    masks = _path_masks(paths, case.device)
    pos = case.steps.new_zeros(1)
    out = case.qkv.new_full((32, 4096), torch.nan)

    def tree():
        case.prepare(case.qkv, pos, depths, case.tmp, write_to_cache=False)
        case.attend(case.qkv, pos, depths, masks, out, mode=1)

    stream = torch.cuda.Stream(device=case.device)
    stream.wait_stream(torch.cuda.current_stream(case.device))
    with torch.cuda.stream(stream):
        tree()  # Compile and initialize both kernels before capture.
    torch.cuda.current_stream(case.device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        tree()

    # Replay the same graph and same addresses, including a short prefix after all split slots were used.
    for start in (*starts, last_base, 0):
        pos.fill_(start)
        out.fill_(torch.nan)
        graph.replay()
        _check_split_output(case, case.qkv, pos, depths, masks, out, start, paths, mode=1)


def test_cuda_split_kv_mtp_draft_uses_absolute_temporary_slots(split_case):
    case = split_case(80)
    case.signs = None
    start = 60
    pos = case.steps.new_tensor([start])
    # Four beams per level. The current four queries live in slots 24..27 and reuse different parents.
    paths = [[1, 4, 10, 14, 19, 23, 24], [1, 4, 10, 14, 19, 23, 25],
             [2, 7, 9, 12, 16, 20, 26], [1, 4, 10, 15, 17, 22, 27]]
    masks = _path_masks(paths, case.device)
    for level in range(7):
        slots = slice(4 * level, 4 * level + 4)
        depths = torch.full_like(case.steps[:4], level)
        case.prepare(case.qkv[slots], pos, depths, [buf[slots] for buf in case.tmp], write_to_cache=False)

    qkv = case.qkv[24:28]
    out = qkv.new_full((4, 4096), torch.nan)
    case.attend(qkv, pos, depths, masks, out, mode=1)
    _check_split_output(case, qkv, pos, depths, masks, out, start, paths, mode=1)


def test_cuda_split_kv_mtp_sync_matches_sequential_cache(split_case):
    case = split_case(2133)
    start = 2041  # The chunk completes tile 31 and wraps to split slot zero.
    pos = case.steps.new_tensor([start])
    paths = [list(range(m + 1)) for m in range(32)]
    masks = _path_masks(paths, case.device)
    out = case.qkv.new_full((32, 4096), torch.nan)
    case.prepare(case.qkv, pos, case.steps, case.cache, write_to_cache=True)
    case.attend(case.qkv, pos, case.steps, masks, out, mode=2)
    _check_split_output(case, case.qkv, pos, case.steps, masks, out, start, paths, mode=2)


@pytest.mark.parametrize("use_signs", [False, True])
def test_cuda_chunk_attention_matches_dense_tree(cuda_device, use_signs):
    pytest.importorskip("triton")
    from runtime_cuda.turbo4.fullattn import (
        sm90_fullattn_gate_rht128, sm90_fullattn_kv_prep, sm90_fullattn_q_prep,
        sm90_fullattn_tree_attn_rht128, triton_fullattn_prefill,
    )

    gen = torch.Generator(device=cuda_device).manual_seed(193)

    def rand(*shape):
        return torch.randn(*shape, device=cuda_device, generator=gen)

    # Both the query and KV loops cross a 64-token tile, with a nonempty prefix
    # and unused capacity beyond the prompt.
    start, count, capacity = 19, 71, 103
    qkv = rand(count, 10240).bfloat16()
    qw, kw = ((0.2 * rand(256)).bfloat16() for _ in range(2))
    angles = torch.arange(capacity, device=cuda_device)[:, None] * rand(32).repeat(2)
    cos_tab, sin_tab = angles.cos(), angles.sin()
    k, v = (rand(4, capacity, 256).bfloat16() for _ in range(2))
    base = torch.tensor([start], dtype=torch.int32, device=cuda_device)
    depths = torch.arange(count, dtype=torch.int32, device=cuda_device)
    mask = torch.zeros_like(depths, dtype=torch.uint32)  # Unused in causal tree mode.
    signs = (rand(4096) >= 0).float().mul_(2).sub_(1) if use_signs else None
    sm90_fullattn_kv_prep(qkv, kw, cos_tab, sin_tab, base, depths, k, v,
                          max_seq=capacity, write_to_cache=True)
    expected = qkv.new_full((count, 4096), torch.nan)
    sm90_fullattn_tree_attn_rht128(qkv, qw, cos_tab, sin_tab, k, v, None, None,
                                   base, depths, mask, signs, expected, max_seq=capacity, tree_mode=2)

    q = sm90_fullattn_q_prep(qkv, qw, cos_tab, sin_tab, start)
    assert q.shape == (16, count, 256) and q.dtype == torch.bfloat16 and q.is_contiguous()
    attn = triton_fullattn_prefill(q, k, v, start)
    assert attn.shape == (count, 16, 256) and attn.dtype == torch.bfloat16 and attn.is_contiguous()
    actual = torch.full_like(expected, torch.nan)
    sm90_fullattn_gate_rht128(attn, qkv, signs, actual)
    # The split path rounds Q and the attention output to bfloat16 before gating.
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.016, atol=0.008)


def test_cuda_deltanet_chunk_matches_single_steps_bitwise(cuda_device):
    from runtime_cuda.turbo4.deltanet import sm90_deltanet_fused_tree_rht128

    gen = torch.Generator(device=cuda_device).manual_seed(317)

    def rand(*shape):
        return torch.randn(*shape, device=cuda_device, generator=gen)

    count = 7  # Longer than the three stored convolution taps.
    qkvzba = rand(count, 12352).bfloat16()
    conv_w = rand(8192, 4).bfloat16()
    conv = rand(12288, 3).bfloat16()
    state = rand(32, 128, 128)
    ref_conv, ref_state = conv.clone(), state.clone()
    weights = (-rand(32).abs(), rand(32), rand(128), (rand(4096) >= 0).float().mul_(2).sub_(1))
    path = torch.arange(count, device=cuda_device, dtype=torch.int32).unsqueeze(0)
    history = torch.tensor([[-3, -2, -1]], device=cuda_device, dtype=torch.int32).repeat(count, 1)
    out = qkvzba.new_full((count, 4096), torch.nan)
    ref_out = torch.full_like(out, torch.nan)
    sm90_deltanet_fused_tree_rht128(qkvzba, conv_w, conv, state, *weights, path, history,
                                    core_out_fp16=out, update_inplace=True)
    for i in range(count):
        sm90_deltanet_fused_tree_rht128(qkvzba[i:i+1], conv_w, ref_conv, ref_state, *weights,
                                        path[:, :1], history[:1], core_out_fp16=ref_out[i:i+1],
                                        update_inplace=True)
    assert torch.isfinite(ref_out).all() and not torch.equal(ref_out[0], ref_out[-1])
    for actual, expected in ((out, ref_out), (conv, ref_conv), (state, ref_state)):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
