"""Exercise HIP detection and the backend helpers on a CPU."""
from pathlib import Path

import pytest
import torch

from runtime_cuda import _backend


def test_detect_hip(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.1.0", raising=False)
    assert _backend._detect_hip() is True
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    assert _backend._detect_hip() is False


def test_require_nvidia_and_pick(monkeypatch):
    monkeypatch.setattr("runtime_cuda._backend.IS_HIP", False)
    assert _backend.require_nvidia("x") is None
    assert _backend.pick(32, 16) == 32
    monkeypatch.setattr("runtime_cuda._backend.IS_HIP", True)
    with pytest.raises(ValueError, match="NVIDIA-only"):
        _backend.require_nvidia("x")
    assert _backend.pick(32, 16) == 16


def test_no_top_level_torch_import():
    lines = Path(_backend.__file__).read_text().splitlines()
    assert not any(line.startswith(("import torch", "from torch")) for line in lines)
