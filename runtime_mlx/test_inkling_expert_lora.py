"""Run with pytest on MLX CPU or Metal. No model downloads."""

import json

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from runtime_mlx import lora_io
from runtime_mlx.inkling.expert_lora import ExpertLoRA
from runtime_mlx.inkling.model import (
    Inkling2Config,
    Inkling2LoopPackedMLX,
    Inkling2MLXModel,
)
from runtime_mlx.lora import attach_adapter, detach_adapters
from runtime_mlx.test_inkling import build_mini_packed_dir


def _sample(cfg, rank=32):
    rng = np.random.default_rng(8713)
    h, d, e = cfg.hidden_size, cfg.intermediate_size, cfg.n_routed_experts

    def rand(*dims):
        return rng.standard_normal(dims).astype(np.float32) * 0.015

    a = rand(1, rank, h)
    return {
        "w1": (a, rand(e, d, rank), -0.4),
        "w3": (a, rand(e, d, rank), 0.1),
        "w2": (rand(e, rank, d), rand(1, h, rank), -0.3),
    }


def _rel(actual, expected):
    return np.linalg.norm(np.asarray(actual) - expected) / np.linalg.norm(expected)


@pytest.mark.parametrize("q8", [False, True])
@pytest.mark.parametrize("tokens", [1, 7, 33])
@pytest.mark.parametrize("tied", [False, True])
def test_route_order_and_shared_down(q8, tokens, tied):
    cfg = Inkling2Config(n_routed_experts=16, hidden_size=128, intermediate_size=64)
    pairs = _sample(cfg)
    if not tied:
        a, b, s = pairs["w3"]
        pairs["w3"] = (a[:, :, ::-1].copy(), b, s)
    delta = ExpertLoRA(pairs, cfg, q8)
    assert (delta.up is None) == tied
    rng = np.random.default_rng(98)
    ids = np.array([rng.choice(16, 8, replace=False) for _ in range(tokens)], np.int32)
    prob = rng.uniform(size=ids.shape).astype(np.float32)
    x = rng.normal(size=(tokens, 128)).astype(np.float32)
    act = rng.normal(size=(tokens * 8, 64)).astype(np.float32)
    a, g, sg = pairs["w1"]
    up_a, u, su = pairs["w3"]
    d, b, sd = pairs["w2"]
    gu, down = [], []
    for i, routes in enumerate(ids):
        y = np.zeros(128, dtype=np.float32)
        for j, e in enumerate(routes):
            h = a[0] @ x[i]
            gu.append(np.r_[sg * (g[e] @ h), su * (u[e] @ (up_a[0] @ x[i]))])
            y += prob[i, j] * sd * (b[0] @ (d[e] @ act[i * 8 + j]))
        down.append(y)
    ids = mx.array(ids.reshape(-1))
    tol = 0.012 if q8 else 2e-5
    assert _rel(delta.gate_up(mx.array(x), ids), np.array(gu)) < tol
    assert _rel(delta.down(mx.array(act), ids, mx.array(prob)), np.array(down)) < tol


def test_q8_down_preserves_large_finite_products():
    cfg = Inkling2Config(n_routed_experts=8, hidden_size=128, intermediate_size=128)
    pairs = _sample(cfg)
    down, b, _ = pairs["w2"]
    down.fill(0)
    down[:, 0, :] = 1
    b.fill(0)
    b[:, :, 0] = 1
    pairs["w2"] = (down, b, 1.0)
    delta = ExpertLoRA(pairs, cfg, True)
    # The unscaled dot product is 128, but 128 * 1024 overflows an FP16 gather.
    y = delta.down(mx.ones((8, 128), dtype=mx.float16), mx.arange(8), mx.ones((8,)) / 8)
    np.testing.assert_allclose(np.asarray(y), 128.0, rtol=1e-3)


def _save(folder, cfg, *, missing=None, attention=True):
    folder.mkdir()
    raw = "language_model.layers.2."
    t = {}
    for name, (a, b, _) in _sample(cfg).items():
        if name != missing:
            for key, value in zip("AB", (a, b)):
                t[f"{raw}mlp.experts.{name}.lora_{key}.weight"] = value
    if attention:
        t[raw + "attn.wq_du.lora_A.weight"] = np.ones((32, 256), np.float32)
        t[raw + "attn.wq_du.lora_B.weight"] = np.ones((256, 32), np.float32)
    (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 32, "lora_alpha": 16}))
    lora_io.write_safetensors_np(folder / "adapter_model.safetensors", t)
    return folder


def test_stack_swap_and_detach(tmp_path):
    build_mini_packed_dir(tmp_path)
    model = Inkling2MLXModel(Inkling2LoopPackedMLX(tmp_path))
    layer = model.layers[2]  # logical visits share one physical adapter
    good = _save(tmp_path / "good", model.cfg)
    bad = _save(tmp_path / "bad", model.cfg, missing="w2")
    only = _save(tmp_path / "only", model.cfg, attention=False)
    with pytest.raises(ValueError, match="Invalid LoRA shapes"):
        lora_io.load_adapter(good)  # no opt-in for generic loaders
    stats = attach_adapter(model, [str(good) + ":-0.5", only], quantize_q8=True)
    assert stats == {"adapters": 2, "matched_matrices": 7, "unmatched_matrices": 0, "expert_matrices": 6}
    prev = layer.moe.expert_loras
    assert len(prev) == 2 and prev[0].dn_scale == -0.25
    assert layer.q_lin.user_loras[0][2] == -0.25
    revision = model.inner._adapter_id
    with pytest.raises(ValueError, match="w1, w2 and w3"):
        attach_adapter(model, [good, bad])
    assert model.inner._adapter_id == revision and layer.moe.expert_loras is prev
    attach_adapter(model, str(good) + ":0")
    assert not layer.moe.expert_loras and not layer.q_lin.user_loras
    attach_adapter(model, only)
    assert len(layer.moe.expert_loras) == 1 and not layer.q_lin.user_loras
    detach_adapters(model)
    assert not layer.moe.expert_loras and model.inner._adapter_id is None


def test_refuse_unsupported_factors():
    cfg = Inkling2Config(n_routed_experts=8, hidden_size=128, intermediate_size=64)
    pairs = _sample(cfg)
    a, b, s = pairs["w3"]
    pairs["w3"] = (np.concatenate([a, a]), b, s)
    with pytest.raises(ValueError, match="shared"):
        ExpertLoRA(pairs, cfg, False)
    with pytest.raises(ValueError, match="32"):
        ExpertLoRA(_sample(cfg, 16), cfg, True)
    cfg.moe_k_max = 4
    with pytest.raises(ValueError, match="static"):
        ExpertLoRA(_sample(cfg), cfg, False)


@pytest.mark.parametrize("rotate", [True, False])
def test_fast_moe_inserts_deltas_in_the_unrotated_basis(rotate, monkeypatch):
    from types import SimpleNamespace

    from runtime_mlx.inkling import model as backend
    from runtime_mlx.inkling.batch import supports_batching

    # Leave Metal-only calls out of this algebra test. Exercise the actual
    # projection and reduction, including the mixed native/rotated mask.
    cfg = Inkling2Config(n_routed_experts=8, hidden_size=128, intermediate_size=64)
    moe = object.__new__(backend.PackedMoE)
    moe.cfg = cfg
    moe.expert_loras = (ExpertLoRA(_sample(cfg), cfg, True),)
    ids = mx.array([6, 3, 0, 2, 5, 7, 1, 4])
    raw = mx.array(np.random.default_rng(3).normal(size=(1, 128)).astype("f"))
    weights = mx.arange(1, 9).astype(mx.float32) / 9
    signs = mx.where(mx.arange(128) % 3 == 1, -1.0, 1.0) if rotate else None
    moe.gu_signs_out = moe.dn_signs_out = signs
    moe.dn_signs_in = mx.ones((64,))

    class Side:
        has_nvfp4 = False

        def nv_mask(self, eids):
            return (eids == 3).reshape(-1, 1)

        def __call__(self, x, eids, **kwargs):
            return mx.repeat(x, 8, axis=0) if x.shape[-1] == 128 else mx.concatenate([x, -x], axis=1)

    moe.gu_unified = moe.dn_unified = Side()

    def activation(x, signs_in, gate_cap, up_cap, **kwargs):
        assert kwargs["also_raw"]
        y = backend.softcapped_swiglu(x, gate_cap, up_cap)
        return y, y

    monkeypatch.setattr(backend, "swiglu_rht_1152_fast", activation)
    actual = moe._sum_fast(moe._project_fast(raw, raw, ids, None), ids, weights)

    def restore(y):
        if not rotate:
            return y
        return mx.where((ids == 3)[:, None], y, backend.rht_apply_out(y, signs))

    (extra,) = moe.expert_loras
    gu = restore(mx.repeat(raw, 8, axis=0)) + extra.gate_up(raw, ids)
    act = backend.softcapped_swiglu(gu, cfg.mlp_gate_softcap, cfg.mlp_up_softcap)
    expected = (restore(mx.concatenate([act, -act], axis=1)) * weights[:, None]).sum(0, keepdims=True)
    expected = expected + extra.down(act, ids, weights)
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=1e-4, rtol=1e-4)
    model = SimpleNamespace(cfg=Inkling2Config(), layers=[SimpleNamespace(moe=moe, user_loras={})])
    assert not supports_batching(model)
    moe.expert_loras = ()
    assert supports_batching(model)


@pytest.mark.skipif(not mx.metal.is_available(), reason="The miniature packed base uses Metal kernels")
def test_expert_only_generation_restores_base(tmp_path):
    build_mini_packed_dir(tmp_path)
    model = Inkling2MLXModel(Inkling2LoopPackedMLX(tmp_path))
    ids = mx.array([[5, 19, 42, 128, 301]])
    base = model(ids)
    attach_adapter(model, _save(tmp_path / "expert", model.cfg, attention=False), quantize_q8=True)
    assert not mx.array_equal(base, model(ids)).item()
    detach_adapters(model)
    assert mx.array_equal(base, model(ids)).item()


def test_reject_unsupported_stack_before_swap(tmp_path):
    build_mini_packed_dir(tmp_path)
    model = Inkling2MLXModel(Inkling2LoopPackedMLX(tmp_path))
    good = _save(tmp_path / "good", model.cfg)
    attach_adapter(model, good)
    revision = model.inner._adapter_id
    old = model.layers[2].moe.expert_loras
    other = _save(tmp_path / "other", model.cfg, attention=True)
    path = other / "adapter_model.safetensors"
    tensors = lora_io.read_safetensors_np(path)
    unknown = {"layers.77.attn.unknown.lora_" + k + ".weight": np.ones((32, 32), dtype=np.float32) for k in "AB"}
    lora_io.write_safetensors_np(path, {**tensors, **unknown})
    with pytest.raises(ValueError, match="Unmatched"):
        attach_adapter(model, other)
    key = "language_model.layers.2.attn.wq_du.lora_A.weight"
    bad = tensors[key].copy()
    bad[0, 0] = np.nan
    lora_io.write_safetensors_np(path, {**tensors, key: bad})
    old_attention = model.layers[2].q_lin.user_loras
    with pytest.raises(ValueError, match="Non-finite Inkling attention"):
        attach_adapter(model, other)
    assert model.layers[2].q_lin.user_loras is old_attention
    lora_io.write_safetensors_np(path, tensors)
    (other / "adapter_config.json").write_text('{"peft_type":"LORA","use_dora":true}')
    with pytest.raises(ValueError, match="Unsupported"):
        attach_adapter(model, other)
    assert model.inner._adapter_id == revision
    assert model.layers[2].moe.expert_loras is old


def test_expert_scale_pattern_and_runtime_dispatch(tmp_path):
    build_mini_packed_dir(tmp_path)
    model = Inkling2MLXModel(Inkling2LoopPackedMLX(tmp_path))
    adapter = _save(tmp_path / "expr", model.cfg, attention=False)
    cfg = {"peft_type": "LORA", "r": 32, "lora_alpha": 32, "alpha_pattern": {"w2": 8}}
    (adapter / "adapter_config.json").write_text(json.dumps(cfg))
    stats = attach_adapter(model.inner, str(adapter) + ":-2")
    assert stats["expert_matrices"] == stats["matched_matrices"] == 3
    (delta,) = model.layers[2].moe.expert_loras
    assert delta.dn_scale == -0.5 and delta.gu_scale == -2
    model.inner.split = object()
    with pytest.raises(ValueError, match="split"):
        attach_adapter(model, adapter)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Full fused path requires Apple Silicon")
def test_local_packed_metal_stack():
    """Opt in with LAMQ_TEST_INKLING_BASE and a JSON list of local adapter directories."""
    import os
    from pathlib import Path

    base = os.getenv("LAMQ_TEST_INKLING_BASE")
    paths = json.loads(os.getenv("LAMQ_TEST_INKLING_ADAPTERS", "[]"))
    if not base or not paths:
        pytest.skip("Needs a local packed model and matching nonzero expert adapters")
    assert isinstance(paths, list) and all(Path(p).is_dir() for p in paths)
    model = Inkling2MLXModel(Inkling2LoopPackedMLX(Path(base)))
    assert model.inner._fast
    ids = [5, 19, 42, 128, 301, 92, 237, 4]

    def logits():
        a, cache = model.inner.forward(ids)
        b, _ = model.inner.forward([23], cache=cache)
        # Packed heads may mask padded vocabulary entries with negative infinity.
        n = model.cfg.unpadded_vocab_size
        y = mx.concatenate([a[..., :n].reshape(-1), b[..., :n].reshape(-1)])
        assert mx.isfinite(y).all().item()
        return np.asarray(y).copy()

    original = logits()
    stats = attach_adapter(model, paths, quantize_q8=True)
    assert stats["expert_matrices"] and not stats["unmatched_matrices"]
    updated = logits()
    assert not np.array_equal(original, updated)
    detach_adapters(model)
    np.testing.assert_allclose(original, logits(), atol=1e-5, rtol=1e-5)
