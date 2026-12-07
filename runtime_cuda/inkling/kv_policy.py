"""Global key/value cache formats and memory budgeting for Inkling CUDA."""
from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from .model import Inkling2Config


GIB = 1024 ** 3


def _slot_phys_layer(cfg: Inkling2Config, slot: int) -> int:
    if slot < cfg.num_hidden_layers:
        return slot
    if slot < cfg.total_visits:
        n_loop = cfg.loop_end - cfg.loop_start
        return cfg.loop_start + ((slot - cfg.num_hidden_layers) % n_loop)
    return cfg.loop_end + (slot - cfg.total_visits)


def _slot_is_sliding(cfg: Inkling2Config, slot: int) -> bool:
    return _slot_phys_layer(cfg, slot) in cfg.local_layer_ids


def parse_kv_mode(mode: str) -> tuple[str, int, int]:
    """Parse a global KV mode string into `(family, k_bits, v_bits)`."""
    m = mode.strip().lower()
    if m == "fp16":
        return ("fp16", 16, 16)
    if m in ("q8_0", "q8"):
        return ("q8_0", 8, 8)
    if m in ("q4_0", "q4"):
        return ("q4_0", 4, 4)
    if m == "k2v1":
        return ("k2v1", 2, 1)
    if m in ("lm2", "lm3", "lm4"):
        b = int(m[2:])
        return ("lm", b, b)
    if m.startswith("lm") and "_" in m:
        parts = m[2:].split("_", 1)
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            kb, vb = int(parts[0]), int(parts[1])
            if kb in (2, 3, 4) and vb in (1, 2, 3, 4):
                return ("lm", kb, vb)
    raise ValueError(
        f"Unsupported KV mode {mode!r}; expected fp16, q8_0, q4_0, lm4, lm4_3, lm4_2, lm3, lm3_2, lm2, lm2_1, or k2v1"
    )


def _normalize_kv_mode(mode: str) -> str:
    if mode.strip().lower() == "auto":
        return "auto"
    family, kb, vb = parse_kv_mode(mode)
    if family == "lm":
        return f"lm{kb}" if kb == vb else f"lm{kb}_{vb}"
    return family


def _default_global_kv_mode(requested: str | None = None) -> str:
    for option in (requested, os.getenv("LAMQ_CUDA_GLOBAL_KV"), os.getenv("LAMQ_GLOBAL_KV")):
        if option:
            mode = _normalize_kv_mode(option)
            if mode != "auto":
                return mode
    return "auto"


def sliding_cache_capacity(cfg: Inkling2Config, capacity: int, prefill_chunk: int) -> int:
    return min(capacity, cfg.sliding_window_size + max(prefill_chunk, 1))


def estimate_kv_bytes(cfg: Inkling2Config, capacity: int, prefill_chunk: int = 1024, *, element_bytes: int) -> int:
    n_sliding = sum(_slot_is_sliding(cfg, s) for s in range(cfg.total_visits))
    n_global = cfg.total_visits - n_sliding
    cells = n_sliding * sliding_cache_capacity(cfg, capacity, prefill_chunk) + n_global * capacity
    return cells * 2 * cfg.num_key_value_heads * cfg.head_dim * element_bytes


def resolve_inkling_cuda_kv_mode(
    cfg: Inkling2Config, capacity: int, device: torch.device | str, prefill_chunk: int = 1024,
    requested: str | None = None,
) -> str:
    """Choose the global cache format for one allocation, leaving room for prefill."""
    mode = _default_global_kv_mode(requested)
    if mode != "auto":
        return mode

    import torch

    device = torch.device(device)
    if device.type != "cuda":
        return "fp16"
    free, _ = torch.cuda.mem_get_info(device)
    available = free + max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
    fp16_bytes = estimate_kv_bytes(cfg, capacity, prefill_chunk, element_bytes=2)
    if fp16_bytes + 1.5 * GIB <= available:
        return "fp16"
    print(f"[inkling] auto global_kv -> k2v1 (free VRAM {available / GIB:.2f} GiB for {capacity} ctx; "
          "pass --global-kv fp16 to override)", file=sys.stderr)
    return "k2v1"
