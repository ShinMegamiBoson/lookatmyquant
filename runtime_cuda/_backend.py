"""Backend detection. IS_HIP is the only HIP detector in the package."""
from __future__ import annotations


def _detect_hip() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return getattr(torch.version, "hip", None) is not None


IS_HIP: bool = _detect_hip()


def hip_version() -> str | None:
    """The HIP runtime version of this torch build, or None."""
    try:
        import torch
    except ImportError:
        return None
    return getattr(torch.version, "hip", None)


def require_nvidia(feature: str) -> None:
    """Raise if an NVIDIA-only feature is requested on HIP."""
    if IS_HIP:
        raise ValueError(f"{feature} is NVIDIA-only and is not supported on HIP (AMD ROCm)")


def pick(nvidia, hip):
    """Return the value for the active backend."""
    return hip if IS_HIP else nvidia
