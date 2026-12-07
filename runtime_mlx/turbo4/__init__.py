"""Apple Silicon MLX runtime for LookAtMyQuant 4-bit Turbo4 (`turbo4-packed-1`) models."""
from __future__ import annotations

from .tree import StaticTreeTopology, compile_tree_topology, preset_trees

_ENGINE_EXPORTS = ("Turbo4MLXEngine", "load_turbo4", "stream_turbo4")


def __getattr__(name: str):
    if name in _ENGINE_EXPORTS:
        from . import engine

        return getattr(engine, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "StaticTreeTopology",
    "Turbo4MLXEngine",
    "compile_tree_topology",
    "load_turbo4",
    "preset_trees",
    "stream_turbo4",
]
