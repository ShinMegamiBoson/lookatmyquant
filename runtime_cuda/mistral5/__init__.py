"""Packed Mistral 5 Nano for CUDA, with a CPU reference path."""

from runtime_mlx.mistral5 import FORMAT, M5Tokenizer, PromptCache, Tekken

__all__ = [
    "FORMAT",
    "M5RuntimeCUDA",
    "M5Tokenizer",
    "PromptCache",
    "Tekken",
    "load_tier",
]


def __getattr__(name):
    if name in ("M5RuntimeCUDA", "load_tier"):
        from . import model

        return getattr(model, name)
    raise AttributeError(name)
