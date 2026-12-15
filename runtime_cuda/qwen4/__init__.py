"""NVIDIA CUDA / PyTorch runtime for LookAtMyQuant `qwen4-packed-1` and `qwen4-packed-1-split` models."""
from __future__ import annotations

from .codec import QWEN4_MTP_REPO, Qwen4Config, repack_qwen4_to_unified_lru_split
from .unified_lru import UnifiedCrossLayerLRUPool

_MODEL_EXPORTS = (
    "Qwen4Cache",
    "Qwen4CUDAModel",
    "Qwen4PackedModel",
    "Qwen4DrafterCUDA",
    "load_qwen4_cuda",
    "load_qwen4_drafter_cuda",
    "stream_qwen4_cuda",
)
_MTP_EXPORTS = ("Qwen4NativeMTPCUDA", "Qwen4NativeMTPCacheCUDA")


def __getattr__(name: str):
    if name in _MODEL_EXPORTS:
        from . import model

        return getattr(model, name)
    if name in _MTP_EXPORTS:
        from . import mtp

        return getattr(mtp, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "QWEN4_MTP_REPO",
    "Qwen4Config",
    "UnifiedCrossLayerLRUPool",
    "repack_qwen4_to_unified_lru_split",
] + list(_MODEL_EXPORTS + _MTP_EXPORTS)
