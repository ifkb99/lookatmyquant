"""Exercise Inkling's CUDA cache policy and graph warmup on a CPU."""
from contextlib import nullcontext
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock
import weakref

import pytest
import torch

from runtime_cuda import LoadedModel, open_model
from runtime_cuda.inkling.generate import GreedyDecodeGraph
from runtime_cuda.inkling.kv_policy import resolve_inkling_cuda_kv_mode


GIB = 1024 ** 3
CFG = SimpleNamespace(
    num_hidden_layers=24, total_visits=48, loop_start=6, loop_end=18,
    local_layer_ids=tuple(i for i in range(24) if i % 6 != 5),
    num_key_value_heads=8, head_dim=128, sliding_window_size=1024,
)
# At 32K, eight global visits use 1 GiB and forty sliding visits use 320 MiB.
FP16_THRESHOLD = GIB + 320 * 1024 ** 2 + 3 * GIB // 2


@pytest.fixture(autouse=True)
def clear_kv_env(monkeypatch):
    for key in ("LAMQ_CUDA_GLOBAL_KV", "LAMQ_GLOBAL_KV"):
        monkeypatch.delenv(key, raising=False)


@pytest.mark.parametrize("capacity,free,reserved,allocated,mode", [
    (65536, 12 * GIB, 0, 0, "fp16"),
    (32768, 2 * GIB, 0, 0, "k2v1"),
    (65536, 2 * GIB, 0, 0, "k2v1"),
    (1024, 2 * GIB, 0, 0, "fp16"),
    (32768, FP16_THRESHOLD - 1, GIB + 1, GIB, "fp16"),
    (32768, FP16_THRESHOLD - 1, GIB, GIB, "k2v1"),
    (32768, FP16_THRESHOLD, 0, 1, "fp16"),
])
def test_auto_uses_request_size_and_reclaimable_vram(monkeypatch, capsys, capacity, free, reserved, allocated, mode):
    device = torch.device("cuda:2")
    for name, value in (("mem_get_info", (free, 16 * GIB)), ("memory_reserved", reserved),
                        ("memory_allocated", allocated)):
        def query(dev, result=value):
            assert dev == device
            return result
        monkeypatch.setattr(torch.cuda, name, query)
    assert resolve_inkling_cuda_kv_mode(CFG, capacity, device) == mode
    err = capsys.readouterr().err
    if mode == "k2v1":
        available = free + max(0, reserved - allocated)
        assert err.splitlines() == [f"[inkling] auto global_kv -> k2v1 (free VRAM {available / GIB:.2f} GiB "
                                    f"for {capacity} ctx; pass --global-kv fp16 to override)"]
    else:
        assert err == ""


@pytest.mark.parametrize("requested,cuda_env,global_env,device,expected", [
    ("fp16", "k2v1", None, "cuda", "fp16"),
    ("q8_0", None, None, "cuda", "q8_0"),
    ("k2v1", None, None, "cuda", "k2v1"),
    ("auto", "fp16", "k2v1", "cuda", "fp16"),
    (None, None, "q8", "cuda", "q8_0"),
    ("auto", "auto", "lm3_2", "cuda", "lm3_2"),
    ("auto", None, None, "cpu", "fp16"),
])
def test_overrides_and_cpu_skip_vram_probe(monkeypatch, requested, cuda_env, global_env, device, expected):
    if cuda_env:
        monkeypatch.setenv("LAMQ_CUDA_GLOBAL_KV", cuda_env)
    if global_env:
        monkeypatch.setenv("LAMQ_GLOBAL_KV", global_env)
    monkeypatch.setattr(torch.cuda, "mem_get_info", Mock(side_effect=AssertionError("unexpected VRAM probe")))
    assert resolve_inkling_cuda_kv_mode(CFG, 65536, device, requested=requested) == expected


@pytest.mark.parametrize("seq_len,position,ring,vram,scratch_cap,scratch_vram", [
    (0, 0, True, 8192, None, None),
    (57, 57, True, 8192, 1026, 1025),
    (0, 57, False, 128, 256, 128),
    (57, 0, False, 65536, 256, None),
])
def test_graph_warmup_preserves_live_cache(monkeypatch, seq_len, position, ring, vram, scratch_cap, scratch_vram):
    class Cache(SimpleNamespace):
        pass

    events = []
    cache = Cache(capacity=65536, seq_len=seq_len, pos=torch.tensor([position]), slot_ring=[ring, False],
                  uses_two_tier_kv=False, global_kv_mode="q8_0", kv_vram_cells=vram,
                  shared_loop_kv=True, global_kv_plan_str="*:lm3;5:lm4_3")
    scratch_ref = None

    def make_cache(capacity, **kwargs):
        nonlocal scratch_ref
        assert capacity == scratch_cap
        assert kwargs == dict(prefill_chunk=1, global_kv_mode="q8_0", kv_vram_cells=scratch_vram,
                              shared_loop_kv=True, global_kv_plan=cache.global_kv_plan_str)
        scratch = Cache(pos=torch.tensor([0]))
        scratch_ref = weakref.ref(scratch)
        return scratch

    def decode(token, active):
        events.append(("live" if active is cache else "scratch", active.pos.item()))
        active.pos.add_(1)
        return token + 1

    def reset():
        events.append("reset")
        cache.pos.zero_()

    def capture(_):
        if scratch_ref is not None:
            assert scratch_ref() is None
        events.append("capture")
        return nullcontext()

    cache.reset = reset
    model = SimpleNamespace(device="cpu", cfg=CFG, make_cache=Mock(side_effect=make_cache),
                            blocked_columns=lambda _: None, argmax=lambda x, _: x, decode_step=decode)
    current = SimpleNamespace(wait_stream=lambda _: events.append("joined warmup"))
    side = SimpleNamespace(wait_stream=lambda _: events.append("waited for request"))
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: side)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", object)
    monkeypatch.setattr(torch.cuda, "graph", capture)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("released scratch"))

    GreedyDecodeGraph(model, cache, max_steps=3)
    if scratch_cap is None:
        model.make_cache.assert_not_called()
        warmup, cleanup = "live", "reset"
    else:
        model.make_cache.assert_called_once()
        warmup, cleanup = "scratch", "released scratch"
    assert events == ["waited for request", (warmup, 0), (warmup, 1), "joined warmup", cleanup,
                      "capture", ("live", position)]
    assert cache.seq_len == seq_len


@pytest.mark.parametrize("mode", [None, "auto", "fp16"])
def test_auto_engine_keeps_native_drafter(monkeypatch, tmp_path, mode):
    monkeypatch.setattr("runtime_cuda.resolve_path", lambda *a, **kw: tmp_path)
    monkeypatch.setattr("runtime_cuda.inkling.schema.validate_packed_dir", lambda *a, **kw: ["experts:ht2"])
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", Mock())
    monkeypatch.setattr("runtime_cuda.inkling_cuda.driver.Cuda", lambda _: nullcontext(object()))
    monkeypatch.setattr("runtime_cuda.inkling_cuda.device_model.DeviceModel", Mock())
    with open_model(tmp_path, drafter="draft", global_kv=mode) as (loaded, _):
        assert loaded.engine == "native"
    with pytest.raises(ValueError, match="DSpark currently requires the native CUDA engine"):
        with open_model(tmp_path, drafter="draft", global_kv="k2v1"):
            pass


def test_triton_model_owns_its_cache_setting(monkeypatch, tmp_path):
    monkeypatch.setattr("runtime_cuda.resolve_path", lambda *a, **kw: tmp_path)
    monkeypatch.setattr("runtime_cuda.inkling.schema.validate_packed_dir", lambda *a, **kw: ["experts:ht2"])
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", Mock())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    constructor = Mock(side_effect=lambda *a, **kw: SimpleNamespace(**kw))
    monkeypatch.setitem(sys.modules, "runtime_cuda.inkling.model", SimpleNamespace(Inkling2LoopPacked=constructor))
    with open_model(tmp_path) as (automatic, _):
        assert automatic.engine == "triton" and automatic.target.global_kv_mode == "auto"
    monkeypatch.setenv("LAMQ_GLOBAL_KV", "q8")
    with open_model(tmp_path, global_kv="fp16") as (explicit, _), open_model(tmp_path, global_kv="auto") as (env, _):
        assert explicit.target.global_kv_mode == "fp16"
        assert env.target.global_kv_mode == "q8_0"
        assert "LAMQ_CUDA_GLOBAL_KV" not in os.environ


def test_native_warning_uses_one_gib_headroom(capsys):
    memory = Mock()
    model = LoadedModel(SimpleNamespace(cfg=CFG, dev=SimpleNamespace(cuda=SimpleNamespace(memory=memory))),
                        None, None, "native", 0)
    native_bytes = 2 * GIB + 640 * 1024 ** 2
    memory.return_value = (native_bytes + GIB, 16 * GIB)
    model.warn_native_kv_pressure(32768)
    assert capsys.readouterr().err == ""
    memory.return_value = (native_bytes + GIB - 1, 16 * GIB)
    model.warn_native_kv_pressure(32768)
    err = capsys.readouterr().err
    assert "FP32 KV (~2.62 GiB for 32768 ctx)" in err
    assert "--drafter" in err and "--global-kv k2v1" in err
