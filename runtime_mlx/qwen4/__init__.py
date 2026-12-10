"""Apple Silicon MLX runtime for LookAtMyQuant `qwen4-packed-1` and `qwen4-packed-1-split` models."""
from __future__ import annotations

from runtime_cuda.qwen4.codec import QWEN4_MTP_REPO

from .model import (
    Qwen4CacheMLX,
    Qwen4DrafterMLX,
    Qwen4MLXModel,
    Qwen4PackedModelMLX,
    Qwen4PromptCache,
    load_qwen4,
    stream_qwen4,
)
from .mtp import Qwen4NativeMTPCacheMLX, Qwen4NativeMTPMLX, load_qwen4_drafter_mlx

__all__ = [
    "QWEN4_MTP_REPO",
    "Qwen4CacheMLX",
    "Qwen4DrafterMLX",
    "Qwen4MLXModel",
    "Qwen4NativeMTPCacheMLX",
    "Qwen4NativeMTPMLX",
    "Qwen4PackedModelMLX",
    "Qwen4PromptCache",
    "load_qwen4",
    "load_qwen4_drafter_mlx",
    "stream_qwen4",
]
