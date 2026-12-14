"""Check the metadata that tune.py writes, with mocked cards on a CPU."""
import datetime
import json
import platform
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

triton = pytest.importorskip("triton")

from runtime_cuda import _backend, tune  # noqa: E402
from runtime_cuda.inkling.tuning import GpuInfo  # noqa: E402


def test_hip_version(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.16.26385", raising=False)
    assert _backend.hip_version() == "7.16.26385"
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    assert _backend.hip_version() is None


def test_header_records_the_hip_runtime(monkeypatch):
    monkeypatch.setattr("runtime_cuda._backend.IS_HIP", True)
    monkeypatch.setattr("runtime_cuda._backend.hip_version", lambda: "7.16.26385")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(name="AMD Radeon RX 9060 XT"))
    info = GpuInfo("AMD Radeon RX 9060 XT", (12, 0), 16, 0, 131072, 65536, 131072, 0.0, vendor="amd", arch="gfx1200")
    header = tune._record_header(info)
    assert header["versions"]["hip"] == "7.16.26385"
    assert header["versions"]["cuda"] == torch.version.cuda
    assert (header["gpu"]["vendor"], header["gpu"]["arch"]) == ("amd", "gfx1200")
    assert header["gpu"]["key"].endswith("_gfx1200_16cu")
    assert tune._card_line(info).startswith("AMD Radeon RX 9060 XT: gfx1200, 16 CUs, ")


def test_header_is_unchanged_on_cuda(monkeypatch):
    monkeypatch.setattr("runtime_cuda._backend.IS_HIP", False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(name="NVIDIA L4"))
    info = GpuInfo("NVIDIA L4", (8, 9), 58, 48 << 20, 131072, 101376, 131072, 300.0)
    gpu = {k: v for k, v in asdict(info).items() if k not in ("vendor", "arch")}
    before = {"gpu": {**gpu, "key": info.key}, "measured": datetime.date.today().isoformat(),
              "versions": {"torch": torch.__version__, "triton": triton.__version__, "cuda": torch.version.cuda,
                           "driver": torch.cuda.get_device_properties(0).name, "python": platform.python_version()}}
    assert json.dumps(tune._record_header(info)) == json.dumps(before)
    assert tune._card_line(info) == (
        f"{info.name}: sm{info.cc[0]}{info.cc[1]}, {info.sms} SMs, {info.l1_per_sm // 1024} KB L1/SM, "
        f"{info.l2_bytes / 2**20:.0f} MB L2, {info.mem_gbs} GB/s theoretical")
