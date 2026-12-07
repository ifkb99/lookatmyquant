"""NVIDIA CUDA / PyTorch runtime for LookAtMyQuant `qwen4-packed-1` and `qwen4-packed-1-split` models."""
from __future__ import annotations

from .codec import Qwen4Config

_MODEL_EXPORTS = (
    "Qwen4Cache",
    "Qwen4CUDAModel",
    "Qwen4DrafterCUDA",
    "load_qwen4_cuda",
    "stream_qwen4_cuda",
)


def __getattr__(name: str):
    if name in _MODEL_EXPORTS:
        from . import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["Qwen4Config", *_MODEL_EXPORTS]
