"""DeepSeek V4.1 Flash inference."""

from .runtime import MLXRuntime, companions, load_deepseek_v41, stream_generate

__all__ = ["MLXRuntime", "companions", "load_deepseek_v41", "stream_generate"]
