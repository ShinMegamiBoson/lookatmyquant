"""Standalone PyTorch and Triton runtime. Device imports are lazy."""

from runtime_mlx.gemma4 import FORMAT as FORMAT


def __getattr__(name):
    if name in {"G4RuntimeCUDA", "G4PackedRuntimeCUDA"}:
        from .model import G4PackedRuntimeCUDA

        return G4PackedRuntimeCUDA
    raise AttributeError(name)
