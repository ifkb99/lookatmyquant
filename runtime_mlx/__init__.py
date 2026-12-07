"""Apple Silicon MLX runtime for LookAtMyQuant packed models."""

from .runtime import (
    Chunk,
    GenerationResult,
    Runtime,
    detect_format,
    encode_messages,
    encode_prompt,
    inspect_model,
    load,
    resolve_path,
)

_SENTINEL_EXPORTS = (
    "AuditVerdict",
    "Sentinel",
    "TargetProfile",
    "TargetTelemetryTap",
    "TelemetryCapture",
    "attach_telemetry",
    "onboard_target",
)


def __getattr__(name: str):
    if name in _SENTINEL_EXPORTS:
        from . import sentinel

        return getattr(sentinel, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AuditVerdict",
    "Chunk",
    "GenerationResult",
    "Runtime",
    "Sentinel",
    "TargetProfile",
    "TargetTelemetryTap",
    "TelemetryCapture",
    "attach_telemetry",
    "detect_format",
    "encode_messages",
    "encode_prompt",
    "inspect_model",
    "load",
    "onboard_target",
    "resolve_path",
]
