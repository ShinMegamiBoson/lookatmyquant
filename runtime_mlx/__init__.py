"""Apple Silicon MLX runtime for LookAtMyQuant packed models."""

_RUNTIME_EXPORTS = (
    "Chunk",
    "GenerationResult",
    "Runtime",
    "detect_format",
    "encode_messages",
    "encode_prompt",
    "inspect_model",
    "load",
    "resolve_path",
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
_LORA_IO_EXPORTS = (
    "AdapterSpec",
    "LoadedAdapter",
    "convert_adapter",
    "inspect_adapter",
    "load_adapter",
    "save_mlx_adapter",
    "save_peft_adapter",
)
_LORA_EXPORTS = ("attach_adapter", "detach_adapters", "load_for_lora_training", "train_lora_mlx")


def __getattr__(name: str):
    if name == "resolve_deepseek_bundle":
        from deepseek_v41.bundle import resolve_deepseek_bundle

        return resolve_deepseek_bundle
    if name in _RUNTIME_EXPORTS:
        from . import runtime

        return getattr(runtime, name)
    if name in _LORA_IO_EXPORTS:
        from . import lora_io

        return getattr(lora_io, name)
    if name in _LORA_EXPORTS:
        from . import lora

        return getattr(lora, name)
    if name in _SENTINEL_EXPORTS:
        from . import sentinel

        return getattr(sentinel, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["resolve_deepseek_bundle"]
__all__.extend((*_RUNTIME_EXPORTS, *_LORA_IO_EXPORTS, *_LORA_EXPORTS, *_SENTINEL_EXPORTS))
