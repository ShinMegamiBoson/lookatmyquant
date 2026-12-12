"""Model-level ownership, bounded expert dispatch and dequantized parity on Metal."""

import gc
import json
from unittest import SkipTest
from unittest.mock import patch

import numpy as np
import pytest

try:
    import mlx.core as mx
except ImportError as exc:
    raise SkipTest("requires MLX") from exc
if not mx.metal.is_available():
    raise SkipTest("requires Metal")

from safetensors.numpy import save_file as save_numpy
from safetensors.torch import load_file, save_file

from runtime_cuda.qwen4.codec import FMT_TO_ID, Qwen4Config, decode_trellis_np, fwht_pow2_np, rtr_wpr
from runtime_mlx.inkling.fast_kernels import UnifiedMoESide, build_fast_luts
from runtime_mlx.qwen4.model import (
    FusedDenseStageMLX, PackedQwen4LinearMLX, PackedQwen4LMHeadMLX, PackedQwen4MoEMLX, Qwen4MLXModel,
)
from test_qwen4_runtime import _make_mini_qwen4_fixture


def _routed_layer(width):
    """Eight distinct experts per token, with exactly representable projections."""
    rng = np.random.default_rng(42)
    experts, k = 16, 8
    fmt = "rtr2p5"
    lut = ((np.arange(4096) % 2) * 2 - 1).astype(np.float16)
    luts = {fmt: mx.array(lut)}
    tensors = {"exp.gu.s_in": mx.ones((width,), mx.int8)}
    expert_meta = {"hidden_size": width, "intermediate_size": width}
    weights = {}
    for side, rows in (("gu", 2 * width), ("dn", width)):
        words = rtr_wpr(width, fmt)
        if side == "gu":
            # The low bit of each trellis state selects +/-1. Constant rows of
            # bits project onto the first unrotated coordinate after Hadamard.
            row_bits = rng.integers(0, 2, (experts, rows, 1), dtype=np.int32)
            row_bits[:, :width] = 1
            codes = np.repeat(-row_bits, words, axis=-1)
            scales = np.full((experts, rows), 1 / np.sqrt(width), np.float16)
            scales[:, :width] *= 32
        else:
            codes = rng.integers(0, 2**32, (experts, rows, words), dtype=np.uint32).view(np.int32)
            scales = np.full((experts, rows), 1 / 16, np.float16)
            signs = rng.choice([-1, 1], size=(experts, width)).astype(np.int8)
            tensors[f"exp.dn.{fmt}.s_in_bits"] = mx.array(np.packbits(signs > 0, axis=-1, bitorder="little"))
        prefix = f"exp.{side}"
        tensors[prefix + ".fmt"] = mx.full((experts,), FMT_TO_ID[fmt], mx.uint8)
        tensors[prefix + ".slot"] = mx.arange(experts, dtype=mx.int32)
        tensors[f"{prefix}.{fmt}.codes"] = mx.array(codes)
        tensors[f"{prefix}.{fmt}.scales"] = mx.array(scales)
        expert_meta[side + "_formats"] = {fmt: {"count": experts, "out_rot": False}}
        weights[side] = decode_trellis_np(codes, scales, lut, width, fmt)

    linears = {}
    for name, gain in (("gate_proj", 32), ("up_proj", 1), ("down_proj", 2)):
        name = "mlp.shared_expert." + name
        w = np.zeros((width, width), np.float16)
        w[0, 0] = gain
        tensors[f"lin.{name}.dense"] = mx.array(w)
        linears[name] = {"fmt": "fp16", "shape": w.shape}

    router = np.zeros((experts, width), np.float32)
    # +/-64 makes the eight selected probabilities exactly 1/8 in float32.
    router[:k, 1] = 64
    router[k:, 1] = -64
    router[np.arange(experts), 2 + np.arange(experts)] = 1
    steering = {"model.language_model.layers.0.mlp.gate.weight": mx.array(router),
                "model.language_model.layers.0.mlp.shared_expert_gate.weight": mx.zeros((1, width))}
    moe = PackedQwen4MoEMLX(0, tensors, {"linears": linears, "experts": expert_meta},
                            steering, luts, build_fast_luts(luts),
                            Qwen4Config(num_experts=experts, num_experts_per_tok=k))
    return moe, weights, signs, router


def _reference(x, weights, signs, router, *, fused, k=8):
    """NumPy dense matrix multiplies after independent trellis decoding."""
    logits = x @ router.T
    chosen = np.argsort(-logits, axis=-1)[:, :k]
    selected = np.take_along_axis(logits, chosen, axis=-1)
    probs = np.exp(selected - selected.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)

    def rotation(a):
        rotated = fwht_pow2_np(a)
        # Both Metal projections take half inputs. The custom trellis fallback
        # consumes full precision rotations.
        return rotated.astype(np.float16).astype(np.float32) if fused else rotated

    out = np.zeros_like(x)
    xr = rotation(x)
    for expert in np.unique(chosen):
        tokens, slots = np.where(chosen == expert)
        gate, up = np.split(xr[tokens] @ weights["gu"][expert].T, 2, axis=-1)
        mid = (gate / (1 + np.exp(-gate))) * up
        dn = rotation(mid * signs[expert]) @ weights["dn"][expert].T
        out[tokens] += probs[tokens, slots, None] * dn
    gate = 32 * x[:, 0]
    out[:, 0] += gate / (1 + np.exp(-gate)) * x[:, 0]
    return out, chosen


@pytest.fixture(scope="module")
def routed_layer():
    return _routed_layer(256)


def _exact_inputs(n, width):
    t = np.arange(n)
    x = np.zeros((n, width), np.float32)
    x[:, 0] = 2 ** (t % 3)
    x[:, 1] = np.where((t // 3) % 2, -1, 1)
    return x


@pytest.mark.parametrize(("batch", "length", "k"), [
    (1, 1, 8), (1, 32, 8), (1, 37, 8), (1, 64, 8), (2, 35, 8), (1, 37, 16),
])
def test_fused_expert_chunks_and_bitwise_parity(routed_layer, monkeypatch, batch, length, k):
    moe, weights, signs, router = routed_layer
    monkeypatch.setattr(moe.cfg, "num_experts_per_tok", k)
    assert moe._fast_moe
    assert isinstance(moe._gu_side, UnifiedMoESide) and isinstance(moe._dn_side, UnifiedMoESide)
    x = _exact_inputs(batch * length, moe.H)
    expected, chosen = _reference(x, weights, signs, router, fused=True, k=k)
    # Positive gates >= 32 give sigmoid exactly 1 in float32. Power-of-two
    # inputs and uniform 1/8 routing keep every intermediate exactly representable.
    assert np.count_nonzero(expected) > expected.size // 2

    with (patch.object(moe, "_gu_side", wraps=moe._gu_side) as gu,
          patch.object(moe, "_dn_side", wraps=moe._dn_side) as dn,
          patch.object(moe, "_run_one_expert", side_effect=AssertionError("unexpected fallback"))):
        got = np.array(moe(mx.array(x.reshape(batch, length, moe.H))))
        for side in (gu, dn):
            ids = [np.array(call.args[1]) for call in side.call_args_list]
            assert [v.size for v in ids] == [batch * length * k]
            np.testing.assert_array_equal(np.sort(np.concatenate(ids).reshape(-1, k)), np.sort(chosen))
        if batch * length * k > 256:
            order = gu.call_args.kwargs["sorted_cache"]
            assert order is not None and order is dn.call_args.kwargs["sorted_cache"]
    assert got.shape == (batch, length, moe.H)
    np.testing.assert_array_equal(got.reshape(x.shape).view(np.uint32), expected.view(np.uint32))


def test_fused_expert_ordinary_precision(routed_layer):
    moe, weights, signs, router = routed_layer
    x = np.random.default_rng(11).normal(0, 0.04, (37, moe.H)).astype(np.float32)
    expected, _ = _reference(x, weights, signs, router, fused=True)
    got = np.array(moe(mx.array(x[None])))[0]
    # Column zero also traverses the shared expert's three dense projections.
    np.testing.assert_allclose(got[:, 0], expected[:, 0], atol=2e-4, rtol=2e-3)
    np.testing.assert_allclose(got[:, 1:], expected[:, 1:], atol=2e-5, rtol=2e-4)


def test_unfused_experts_keep_and_use_packed_weights():
    moe, weights, signs, router = _routed_layer(64)
    assert not moe._fast_moe
    assert moe.gu_slabs and moe.dn_slabs
    x = _exact_inputs(37, moe.H)
    expected, chosen = _reference(x, weights, signs, router, fused=False)
    with patch.object(moe, "_run_one_expert", wraps=moe._run_one_expert) as single:
        got = np.array(moe(mx.array(x[None])))[0]
    assert {call.args[0] for call in single.call_args_list} == set(chosen.flat)
    np.testing.assert_array_equal(got.view(np.uint32), expected.view(np.uint32))


def _memory_checkpoint(tmp_path):
    """Scale the existing four-layer v4 checkpoint to 128 independently stored experts."""
    import torch

    with torch.random.fork_rng(devices=[]):
        path, _, _ = _make_mini_qwen4_fixture(tmp_path, v4_layout=True, expert_formats=("rtr2p5",))
    copies = 16
    cfg_path = path / "config.json"
    cfg = json.loads(cfg_path.read_text())
    tc = cfg["text_config"]
    original = tc["num_experts"]
    tc["num_experts"] *= copies
    tc["num_experts_per_tok"] = 8
    cfg_path.write_text(json.dumps(cfg))
    steering_path = path / "steering.safetensors"
    steering = load_file(str(steering_path))
    for i in range(tc["num_hidden_layers"]):
        layer_path = path / f"layer_{i:02d}_packed.safetensors"
        meta_path = path / f"layer_{i:02d}_meta.json"
        meta = json.loads(meta_path.read_text())
        layer = load_file(str(layer_path))
        meta["experts"]["num_experts"] = tc["num_experts"]
        for side in ("gu", "dn"):
            prefix = f"exp.{side}."
            for key, tensor in layer.items():
                if key.startswith(prefix) and key != "exp.gu.s_in" and not key.endswith(".lut"):
                    if key.endswith((".eids", ".slot")):
                        layer[key] = torch.arange(tc["num_experts"], dtype=tensor.dtype)
                    else:
                        assert tensor.shape[0] == original
                        layer[key] = tensor.repeat(copies, *([1] * (tensor.ndim - 1)))
            meta["experts"][f"{side}_formats"]["rtr2p5"]["count"] = tc["num_experts"]
        router = f"model.language_model.layers.{i}.mlp.gate.weight"
        steering[router] = steering[router].repeat(copies, 1)
        save_file(layer, str(layer_path))
        meta_path.write_text(json.dumps(meta))
    save_file(steering, str(steering_path))
    return path


def test_file_loaded_model_memory_and_expert_ownership(tmp_path):
    path = _memory_checkpoint(tmp_path)
    # File payload only. Exclude headers, flash-only n-gram data, and embeddings
    # held on the CPU. Include all loaded packed layers, head, steering and LUTs.
    raw = 0
    for p in [*path.glob("layer_*_packed.safetensors"), path / "head_packed.safetensors",
              path / "steering.safetensors", path / "luts.safetensors"]:
        with p.open("rb") as f:
            raw += p.stat().st_size - 8 - int.from_bytes(f.read(8), "little")
    gc.collect()
    mx.synchronize()
    mx.clear_cache()
    baseline = mx.get_active_memory()
    mx.reset_peak_memory()
    model = Qwen4MLXModel(path)
    try:
        mx.synchronize()
        active = mx.get_active_memory() - baseline
        peak = mx.get_peak_memory() - baseline
        measurement = f"packed {raw:,} bytes, MLX active {active:,} bytes, load peak {peak:,} bytes"
        print(measurement)
        assert 0 < active <= peak <= 1.3 * raw, measurement
        assert len(model.layers) == 4
        for layer in model.layers:
            assert layer.mlp._fast_moe
            assert len(layer.mlp.gu_slabs) == 0
            assert len(layer.mlp.dn_slabs) == 0
        # Exercise every layer and the head, so lazy or discarded weights
        # cannot make a broken model appear to pass the load budget.
        logits = np.array(model(mx.array([[11, 23, 7]], dtype=mx.int32)).astype(mx.float32))
        assert logits.shape == (1, 3, model.config.vocab_size)
        assert np.isfinite(logits).all() and np.ptp(logits) > 0
        assert mx.get_active_memory() - baseline <= 1.3 * raw
    finally:
        model.close()


@pytest.mark.parametrize("owner", ["linear", "fused", "head"])
def test_dense_packed_storage_is_owned_once(tmp_path, owner):
    # Independently size these components. A model dominated by experts could
    # satisfy the whole-model limit with a second full copy of the output head.
    rng = np.random.default_rng(12)
    m, n = 2048, 256
    formats = ["lm8"] if owner == "linear" else ["lm8", "rtr2p5"]
    luts, packed, expected, buckets = {}, [], [], []
    raw = 0
    x = _exact_inputs(37, n)
    for i, fmt in enumerate(formats):
        table = np.tile(np.array([-1, 1], np.float16), 128 if fmt == "lm8" else 2048)
        luts[fmt] = mx.array(table)
        if fmt == "lm8":
            codes = rng.integers(0, 256, (m, n), dtype=np.uint8)
        else:
            codes = rng.integers(0, 2**32, (m, rtr_wpr(n, fmt)), dtype=np.uint32).view(np.int32)
        scales = rng.choice([1 / 16, 1 / 8], size=m).astype(np.float16)
        signs = rng.choice([-1, 1], size=n).astype(np.int8)
        packed.append({"codes": codes, "scales": scales, "s_in": signs})
        buckets.append({"bucket": i, "fmt": fmt, "rows": m})
        raw += codes.nbytes + scales.nbytes
        w = (table[codes].astype(np.float32) * scales[:, None] if fmt == "lm8" else
             decode_trellis_np(codes, scales, table, n, fmt))
        expected.append(fwht_pow2_np(x * signs) @ w.T)

    fast = build_fast_luts(luts)
    if owner == "head":
        head = {f"b{i}.{k}": a for i, d in enumerate(packed) for k, a in d.items()}
        for i in range(len(packed)):
            head[f"b{i}.rows"] = np.arange(i, m * len(packed), len(packed), dtype=np.int32)
        save_numpy(head, str(tmp_path / "head_packed.safetensors"))
        (tmp_path / "head_meta.json").write_text(json.dumps({"shape": [m * len(packed), n], "buckets": buckets}))

    gc.collect()
    mx.synchronize()
    baseline = mx.get_active_memory()
    if owner == "head":
        module = PackedQwen4LMHeadMLX(tmp_path, luts, fast)
    else:
        linears = [PackedQwen4LinearMLX(fmt, (m, n), {k: mx.array(v) for k, v in d.items()}, luts, fast)
                   for fmt, d in zip(formats, packed)]
        module = linears[0] if owner == "linear" else FusedDenseStageMLX(linears, fast)
    mx.synchronize()
    active = mx.get_active_memory() - baseline
    assert 0 < active <= 1.3 * raw, f"{owner}: {active:,} active bytes for {raw:,} packed bytes"
    for length in (1, 37):
        a = mx.array(x[:length])
        if owner == "head":
            want = np.stack(expected, axis=-1).reshape(len(x), -1)
            np.testing.assert_array_equal(np.array(module(a)), want[:length])
        else:
            for linear, want in zip(linears, expected):
                np.testing.assert_array_equal(np.array(linear(a)), want[:length])
            if owner == "fused":
                assert module.can_fuse
                for out, want in zip(module(a), expected, strict=True):
                    np.testing.assert_array_equal(np.array(out), want[:length])
