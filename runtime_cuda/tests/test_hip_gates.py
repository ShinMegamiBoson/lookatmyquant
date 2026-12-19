"""Exercise the HIP fail-fast gates with a mocked backend on a CPU."""
from contextlib import nullcontext
import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from runtime_cuda import cli, load_drafter, open_model


@pytest.fixture(autouse=True)
def clear_kv_env(monkeypatch):
    for key in ("LAMQ_CUDA_GLOBAL_KV", "LAMQ_GLOBAL_KV"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def hip(monkeypatch):
    monkeypatch.setattr("runtime_cuda._backend.IS_HIP", True)


@pytest.fixture
def pack(monkeypatch, tmp_path):
    """An Inkling pack whose Triton and native constructors are stubs."""
    monkeypatch.setattr("runtime_cuda.resolve_path", lambda *a, **kw: tmp_path)
    monkeypatch.setattr("runtime_cuda.inkling.schema.validate_packed_dir", lambda *a, **kw: ["experts:ht2"])
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", Mock())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    triton = Mock(side_effect=lambda *a, **kw: SimpleNamespace(**kw))
    monkeypatch.setitem(sys.modules, "runtime_cuda.inkling.model", SimpleNamespace(Inkling2LoopPacked=triton))
    native = Mock(side_effect=lambda _: nullcontext(object()))
    monkeypatch.setattr("runtime_cuda.inkling_cuda.driver.Cuda", native)
    monkeypatch.setattr("runtime_cuda.inkling_cuda.device_model.DeviceModel", Mock())
    return SimpleNamespace(path=tmp_path, triton=triton, native=native)


def test_auto_selects_triton_on_hip(hip, pack):
    with open_model(pack.path) as (loaded, _):
        assert loaded.engine == "triton"
    pack.triton.assert_called_once()
    pack.native.assert_not_called()


@pytest.mark.parametrize("engine", ["auto", "native", "triton"])
def test_inkling_drafter_fails_fast_on_hip(hip, pack, engine):
    with pytest.raises(ValueError, match="NVIDIA-only.*not supported on HIP"):
        with open_model(pack.path, engine=engine, drafter="draft"):
            pass
    pack.triton.assert_not_called()
    pack.native.assert_not_called()


def test_native_engine_fails_fast_on_hip(hip, pack):
    with pytest.raises(ValueError, match="--engine native is NVIDIA-only"):
        with open_model(pack.path, engine="native"):
            pass
    pack.native.assert_not_called()


def test_turbo4_fails_fast_on_hip(hip, pack, monkeypatch):
    (pack.path / "manifest.json").write_text(json.dumps({"format": "turbo4-packed-x"}))
    engine = Mock()
    monkeypatch.setitem(sys.modules, "runtime_cuda.turbo4", SimpleNamespace(Turbo4CUDAEngine=engine))
    with pytest.raises(ValueError, match="Turbo4.*NVIDIA-only"):
        with open_model(pack.path):
            pass
    engine.assert_not_called()


def test_load_drafter_rejects_dspark_on_hip(hip):
    with pytest.raises(ValueError, match="NVIDIA-only"):
        load_drafter(SimpleNamespace(engine="triton"), "draft", context=16)


def test_load_drafter_keeps_qwen4_on_hip(hip, monkeypatch):
    drafter = object()
    resolve = Mock(return_value=(drafter, "draft"))
    monkeypatch.setattr("runtime_cuda._qwen4_drafter", resolve)
    model = SimpleNamespace(engine="qwen4")
    assert load_drafter(model, "draft", context=16) is drafter
    resolve.assert_called_once_with(model, "draft", None)


def test_telemetry_fails_fast_on_hip(hip, monkeypatch, capsys):
    read_sample = Mock()
    monkeypatch.setattr("runtime_cuda.inkling_cuda.telemetry.read_sample", read_sample)
    with pytest.raises(ValueError, match="--check-telemetry is NVIDIA-only"):
        cli.benchmark(SimpleNamespace(check_telemetry=True, device="cuda", json=None))
    with pytest.raises(ValueError, match="check-telemetry is NVIDIA-only"):
        cli.telemetry(SimpleNamespace(device="0", samples=1))
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["check-telemetry", "--samples", "1"])
    assert exit_info.value.code == 2
    assert "NVIDIA-only" in capsys.readouterr().err
    read_sample.assert_not_called()


def test_nvidia_resolution_is_unchanged(monkeypatch, pack):
    monkeypatch.setattr("runtime_cuda._backend.IS_HIP", False)
    with open_model(pack.path, drafter="draft") as (loaded, _):
        assert loaded.engine == "native"
    with open_model(pack.path, engine="native") as (loaded, _):
        assert loaded.engine == "native"
    with open_model(pack.path) as (loaded, _):
        assert loaded.engine == "triton"


@pytest.mark.parametrize("is_hip,has_triton", [(True, True), (False, False)])
def test_uva_probe_returns_before_launching(monkeypatch, is_hip, has_triton):
    """HIP never launches the probe; without Triton the original early return still applies."""
    from runtime_cuda.qwen4 import triton_kernels as tk

    kernel = MagicMock()
    monkeypatch.setattr("runtime_cuda._backend.IS_HIP", is_hip)
    monkeypatch.setattr(tk, "HAS_TRITON", has_triton)
    monkeypatch.setattr(tk, "_UVA_SUPPORTED", {0: True})
    monkeypatch.setattr(tk, "_probe_cuda_uva_kernel", kernel, raising=False)
    monkeypatch.delenv("LAMQ_QWEN4_HOST_KV_STAGED", raising=False)
    assert tk.probe_cuda_uva(torch.device("cuda:0")) is False
    kernel.__getitem__.assert_not_called()
