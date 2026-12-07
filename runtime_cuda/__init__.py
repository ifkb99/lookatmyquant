"""Text inference for LookAtMyQuant Inkling-2-Mini on NVIDIA CUDA."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import json
import re
import sys
import time
from pathlib import Path

from .downloads import resolve_path

THINKING_TOKEN = "<|content_thinking|>"


@dataclass
class LoadedModel:
    target: object
    path: Path
    source: str | Path
    engine: str
    ordinal: int

    @property
    def device(self):
        return f"cuda:{self.ordinal}"

    @property
    def context_limit(self):
        if self.engine == "turbo4" and self.target is not None:
            return int(getattr(self.target, "context_limit", self.target.max_seq))
        config = json.loads((self.path / "config.json").read_text())
        text = config.get("text_config", config)
        return int(text.get("max_position_embeddings") or text.get("model_max_length") or 32768)

    def warn_native_kv_pressure(self, context):
        """Report whether the native FP32 cache would leave less than 1 GiB for execution."""
        from .inkling.kv_policy import GIB, estimate_kv_bytes

        free, _ = self.target.dev.cuda.memory()
        needed = estimate_kv_bytes(self.target.cfg, context, element_bytes=4)
        if needed + GIB > free:
            print(f"[inkling] Warning: native DSpark uses FP32 KV (~{needed / GIB:.2f} GiB for {context} ctx) "
                  f"with {free / GIB:.2f} GiB free. Omit --drafter and use --engine triton --global-kv k2v1 "
                  "for long context.", file=sys.stderr)


def _ordinal(device):
    if device == "cuda" or device is None:
        return 0
    match = re.fullmatch(r"(?:cuda:)?([0-9]+)", str(device))
    if match is None:
        raise ValueError(f"Expected a CUDA device, got {device!r}")
    return int(match[1])


@contextmanager
def open_model(path_or_repo, *, device="cuda", engine="auto", revision=None, drafter=None, codec="full", global_kv=None, router_mode=None, ple_ram_mb=0.0):
    """Open a packed CUDA decoder and tokenizer for a sequence of requests."""
    import os

    if engine not in ("auto", "native", "triton"):
        raise ValueError(f"Unknown CUDA engine {engine!r}")
    from runtime_mlx.inkling_codec import resolve_codec

    eff_codec = resolve_codec(codec)
    selected_kv = global_kv if global_kv is not None else (os.environ.get("LAMQ_CUDA_GLOBAL_KV") or os.environ.get("LAMQ_GLOBAL_KV"))
    ordinal = _ordinal(device)
    path = resolve_path(path_or_repo, revision=revision)
    from transformers import AutoTokenizer

    manifest_path = path / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if str(manifest.get("format", "")).startswith("turbo4-packed"):
            import torch

            from .turbo4 import Turbo4CUDAEngine

            if not torch.cuda.is_available():
                raise RuntimeError("PyTorch could not find an NVIDIA CUDA device")
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            mtp_var = str(drafter) if drafter in ("eagle3_v4", "eagle3_v5", "none") else "auto"
            eng = Turbo4CUDAEngine(path, device=f"cuda:{ordinal}", mtp_variant=mtp_var)
            loaded = LoadedModel(eng, path, path_or_repo, "turbo4", ordinal)
            try:
                yield loaded, tokenizer
            finally:
                loaded.target = None
            return
        if str(manifest.get("format", "")).startswith("qwen4-packed"):
            import torch

            from .qwen4 import Qwen4CUDAModel
            from .qwen4.codec import normalize_qwen4_kv

            dev = f"cuda:{ordinal}" if torch.cuda.is_available() else "cpu"
            kv_mode = normalize_qwen4_kv(selected_kv, cuda=True)
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            eng = Qwen4CUDAModel(
                path,
                device=dev,
                router_mode=router_mode,
                ple_ram_mb=float(ple_ram_mb or 0.0),
                kv_mode=kv_mode,
            )
            loaded = LoadedModel(eng, path, path_or_repo, "qwen4", ordinal)
            try:
                yield loaded, tokenizer
            finally:
                loaded.target = None
                eng.close()
            return

    from .inkling.kv_policy import _default_global_kv_mode
    from .inkling.schema import validate_packed_dir

    eff_kv = _default_global_kv_mode(global_kv)
    formats = validate_packed_dir(path, deep=False)
    compressed_kv = eff_kv not in ("auto", "fp16")
    needs_triton = "experts:nvfp4" in formats or compressed_kv
    if engine == "auto":
        engine = "native" if drafter is not None and not needs_triton else "triton"
    if engine == "native" and "experts:nvfp4" in formats:
        raise ValueError("NVFP4 packs require the Triton CUDA engine")
    if engine == "native" and compressed_kv:
        raise ValueError(f"--global-kv {eff_kv} requires the Triton CUDA engine (--engine triton)")
    if engine == "triton" and drafter is not None:
        raise ValueError("DSpark currently requires the native CUDA engine and a trellis-only target")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if engine == "native":
        if eff_codec != "full":
            raise ValueError("--codec latin requires the Triton CUDA engine")
        from .inkling_cuda.device_model import DeviceModel
        from .inkling_cuda.driver import Cuda

        with Cuda(ordinal) as cuda:
            model = DeviceModel(path, cuda)
            try:
                loaded = LoadedModel(model, path, path_or_repo, engine, ordinal)
                yield loaded, tokenizer
            finally:
                loaded.target = None
                model.close()
    else:
        import torch

        from .inkling.model import Inkling2LoopPacked

        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch could not find an NVIDIA CUDA device")
        loaded = LoadedModel(
            Inkling2LoopPacked(path, f"cuda:{ordinal}", codec=eff_codec, tokenizer=tokenizer, global_kv_mode=eff_kv),
            path,
            path_or_repo,
            engine,
            ordinal,
        )
        try:
            yield loaded, tokenizer
        finally:
            loaded.target = None


def eos_ids(model: LoadedModel, tokenizer) -> set[int]:
    generation = model.path / "generation_config.json"
    configured = json.loads(generation.read_text()).get("eos_token_id") if generation.exists() else None
    if configured is None:
        configured = tokenizer.eos_token_id
    out = {configured} if isinstance(configured, int) else set(configured or ())
    if model.engine in ("turbo4", "qwen4") and (model.path / "config.json").exists():
        cfg = json.loads((model.path / "config.json").read_text())
        cfg_eos = cfg.get("text_config", cfg).get("eos_token_id")
        if isinstance(cfg_eos, int):
            out.add(cfg_eos)
        elif isinstance(cfg_eos, list):
            out.update(int(x) for x in cfg_eos)
    return out


def load_drafter(model, spec, *, context, revision=None):
    if model.engine == "turbo4":
        return None
    if model.engine == "qwen4":
        from .qwen4 import Qwen4DrafterCUDA

        path = resolve_path(spec, revision=revision, drafter=True, target=model.source)
        d_dir = path.parent if path.is_file() else path
        return Qwen4DrafterCUDA(d_dir, device=model.target.device)
    if model.engine != "native":
        raise ValueError("DSpark currently requires the native CUDA engine and a trellis-only target")
    from .inkling_cuda.drafter import Drafter

    if type(context) is not int or not 1 <= context <= model.context_limit:
        raise ValueError("DSpark context is outside the model context")
    path = resolve_path(spec, revision=revision, drafter=True, target=model.source)
    return Drafter(path, model.target, context, model.device)


def _native_tokens(model, ids, limit, eos, blocked, drafter, block, temperature, seed, stats):
    context = len(ids) + limit - 1
    with ExitStack() as stack:
        stack.enter_context(model.target.dev.cuda.activate())
        if temperature or drafter is not None:
            import torch

            stack.enter_context(torch.cuda.device(model.device))
            stack.enter_context(torch.cuda.stream(torch.cuda.default_stream(model.device)))
        session = stack.enter_context(model.target.session(context))
        if temperature:
            from .inkling_cuda.drafter import TemperatureSampler

            sampler = TemperatureSampler(session, model.device, temperature, seed)
        else:
            sampler = None
        if drafter is not None:
            from .inkling_cuda.drafter import stream_speculative

            yield from stream_speculative(drafter, session, ids, limit, eos, block,
                                          blocked_token=blocked, sampler=sampler, stats=stats)
            return
        session.prefill(ids[:-1])
        token = ids[-1]
        for _ in range(limit):
            token = session.predict(token, blocked_token=blocked, sampler=sampler)
            yield token
            if token in eos:
                return


def _triton_tokens(model, ids, limit, eos, blocked, temperature, seed, stats, prompt_cache=None, session=None,
                   use_cache=True, check_cancelled=None, min_p=0., presence_penalty=0., no_penalty=()):
    from .inkling.generate import stream_serial

    if session is not None:
        blocked_ids = () if blocked is None else (blocked,)
        tokens = session.stream(ids, max_tokens=limit, eos_ids=eos, blocked=blocked_ids, temperature=temperature,
                                seed=seed, min_p=min_p, presence_penalty=presence_penalty, no_penalty=no_penalty,
                                use_cache=use_cache, stats_out=stats, check_cancelled=check_cancelled)
        try:
            yield from tokens
        finally:
            tokens.close()
            if "prompt_s" in stats:
                stats["prefill_seconds"] = stats["prompt_s"]
        return
    if not temperature:
        blocked_ids = () if blocked is None else (blocked,)
        triton_stats = {}
        try:
            for chunk in stream_serial(model.target, ids, max_tokens=limit, eos_ids=eos, blocked=blocked_ids,
                                       prompt_cache=prompt_cache, stats_out=triton_stats):
                yield from chunk
        finally:
            if triton_stats:
                stats.update(
                    prefill_seconds=triton_stats["prompt_s"],
                    prompt_cached_tokens=triton_stats.get("prompt_cached_tokens", 0),
                )
                if "peak_gb" in triton_stats:
                    stats["peak_gb"] = triton_stats["peak_gb"]
        return

    import torch

    from .inkling_cuda.drafter import sample_logits

    target = model.target
    generator = torch.Generator(device=target.device)
    generator.seed() if seed is None else generator.manual_seed(seed)
    draws = torch.rand(limit, generator=generator, device=target.device)
    cache = target.make_cache(len(ids) + limit - 1)
    pf_chunk = 2048 if cache.uses_two_tier_kv else 1024
    reused = 0
    if prompt_cache is not None and len(ids) > 1:
        mkey = f"{target.packed_dir.resolve()}|kv={cache.global_kv_mode}"
        hit = prompt_cache.match(ids, model_key=mkey)
        if hit is not None:
            saved_toks, snap = hit
            cache.restore_from_snapshot(snap)
            reused = len(saved_toks)
        if reused < len(ids) - 1:
            target.prefill(ids[reused : len(ids) - 1], cache, chunk=pf_chunk)
            prompt_cache.store(ids[: len(ids) - 1], cache.snapshot_cpu(), model_key=mkey)
            logits = target.prefill(ids[len(ids) - 1 :], cache, chunk=pf_chunk)
        else:
            logits = target.prefill(ids[reused:], cache, chunk=pf_chunk)
    else:
        logits = target.prefill(ids, cache, chunk=pf_chunk)
    stats["prompt_cached_tokens"] = reused
    for step in range(limit):
        token, = sample_logits(logits, draws[step:step + 1], temperature, blocked)
        yield token
        if token in eos or step + 1 == limit:
            break
        ids_gpu = torch.tensor([token], device=target.device)
        logits = target.logits(target.decode_step(ids_gpu, cache))


def stream_tokens(model, ids, *, max_tokens, eos_ids=(), blocked_token=None, drafter=None, draft_block_size=2,
                  temperature=0., seed=None, stats_out=None, prompt_cache=None, prefill_chunk=None, session=None,
                  use_cache=True, check_cancelled=None, min_p=0., presence_penalty=0., no_penalty=()):
    """Yield generated token IDs, including EOS when generated."""
    if model.target is None:
        raise RuntimeError("The CUDA model is closed")
    ids = list(ids)
    if not ids or type(max_tokens) is not int or max_tokens < 1 or len(ids) + max_tokens - 1 > model.context_limit:
        raise ValueError("Prompt and generation exceed the context limit or are empty")
    size = (
        model.target.vocab_size
        if model.engine == "turbo4"
        else (
            model.target.config.vocab_size
            if model.engine == "qwen4"
            else (model.target.head.size if model.engine == "native" else model.target.order.numel())
        )
    )
    if any(not 0 <= token < size for token in ids) or blocked_token is not None and not 0 <= blocked_token < size:
        raise ValueError("Token ID outside the model vocabulary")
    if type(temperature) not in (float, int) or not 0 <= temperature <= 2:
        raise ValueError("Temperature must be in [0, 2]")
    if seed is not None and (type(seed) is not int or not -(1 << 63) <= seed < (1 << 64)):
        raise ValueError("Seed must be a 64-bit integer")
    if drafter is not None and (type(draft_block_size) is not int or draft_block_size < 2):
        raise ValueError("DSpark block size must be at least two")
    if drafter is not None and model.engine not in ("native", "qwen4"):
        raise ValueError("DSpark currently requires the native CUDA engine")
    if prefill_chunk not in (None, -1) and model.engine not in ("qwen4", "turbo4"):
        raise ValueError("--prefill-chunk on CUDA requires a Qwen4 or Turbo4 model")
    eos = set(eos_ids)
    stats = {} if stats_out is None else stats_out
    if model.engine == "turbo4":
        tokens = model.target.stream_tokens(
            ids, max_tokens=max_tokens, eos_ids=eos,
            temperature=temperature, seed=seed, stats_out=stats,
            prefill_chunk=None if prefill_chunk == -1 else prefill_chunk,
        )
    elif model.engine == "qwen4":
        from .qwen4 import stream_qwen4_cuda

        def _qwen4_flat():
            for chunk in stream_qwen4_cuda(
                model.target, ids, max_tokens=max_tokens, temp=temperature, eos_ids=eos,
                drafter=drafter, stats_out=stats, prefill_chunk=prefill_chunk, prompt_cache=prompt_cache,
            ):
                yield from chunk

        tokens = _qwen4_flat()
    elif model.engine == "native":
        tokens = _native_tokens(model, ids, max_tokens, eos, blocked_token, drafter, draft_block_size,
                                temperature, seed, stats)
    else:
        tokens = _triton_tokens(model, ids, max_tokens, eos, blocked_token, temperature, seed, stats,
                                prompt_cache=prompt_cache, session=session, use_cache=use_cache,
                                check_cancelled=check_cancelled, min_p=min_p,
                                presence_penalty=presence_penalty, no_penalty=no_penalty)
    start = time.perf_counter()
    first = last = None
    count = 0
    try:
        for token in tokens:
            last = time.perf_counter()
            if first is None:
                first = last
            count += 1
            yield token
    finally:
        tokens.close()
        elapsed = last - first if first is not None else 0.
        ttft = first - start if first is not None else None
        stats.setdefault("prefill_seconds", ttft)
        stats.update(engine=model.engine, prompt_tokens=len(ids), generated_tokens=count,
                     time_to_first_token_seconds=ttft,
                     decode_tokens_per_second=(count - 1) / elapsed if count > 1 and elapsed else None)
