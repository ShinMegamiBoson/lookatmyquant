"""Gated DeltaNet parity, chunk boundaries and speculative rollback on Metal."""

from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("requires Metal", allow_module_level=True)

from runtime_mlx.qwen4.model import Qwen4CacheMLX, Qwen4DecoderLayerMLX


def _case(batch, length, gate, *, dim=32, taps=4, initial=False, dtype=mx.float32):
    """Pass projected QKV and Z directly to the layer, keeping its real gate projection."""
    rng = np.random.default_rng(11)
    hk, hv = 2, 4
    channels = (2 * hk + hv) * dim
    width = channels + hv * dim

    def rand(shape, scale=1.0):
        return mx.array(rng.normal(scale=scale, size=shape).astype(np.float32))

    layer = Qwen4DecoderLayerMLX.__new__(Qwen4DecoderLayerMLX)
    layer.layer_idx = 0
    layer.cfg = SimpleNamespace(
        linear_num_key_heads=hk, linear_num_value_heads=hv, linear_conv_kernel_dim=taps,
        linear_key_head_dim=dim, linear_value_head_dim=dim, output_gate_type=gate,
        rms_norm_eps=1e-6, indexer_compress_ratio=4,
    )
    layer.key_dim, layer.val_dim = hk * dim, hv * dim
    layer.qkvz_fused = lambda x: (x[..., :channels], x[..., channels:])
    layer.out_proj = lambda x: x
    layer.in_proj_ab = rand((2 * hv, width), width ** -0.5).astype(mx.bfloat16)
    layer.conv_w = rand((taps, channels), 0.25)
    layer.A_exp_neg = -mx.exp(rand((hv,), 0.25))
    layer.dt_bias = rand((hv,), 0.5)
    layer.gdn_norm_w = (1 + rand((dim,), 0.2)).astype(mx.bfloat16)
    cache = Qwen4CacheMLX(layer.cfg)
    if initial:
        cache.gdn_conv[0] = rand((batch, taps - 1, channels)).astype(dtype)
        cache.gdn_rec[0] = rand((batch, hv, dim, dim), 0.1)
    return layer, rand((batch, length, width)).astype(dtype), cache


def _fp32_reference(layer, x, cache):
    cfg = layer.cfg
    b, t, _ = x.shape
    hk, hv, d = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim
    qkv, z = map(np.asarray, layer.qkvz_fused(x))
    wa, wb = np.split(np.asarray(layer.in_proj_ab.astype(mx.float32)), 2)
    a, beta = np.asarray(x) @ wa.T, np.asarray(x) @ wb.T
    g = np.exp(np.asarray(layer.A_exp_neg) * np.logaddexp(0, a + np.asarray(layer.dt_bias)))
    beta = 1 / (1 + np.exp(-beta))
    n = cfg.linear_conv_kernel_dim - 1
    init = cache.gdn_conv.get(0, np.zeros((b, n, qkv.shape[-1]), np.float32))
    cat = np.concatenate([init, qkv], axis=1)
    conv = sum(cat[:, i:i + t] * w for i, w in enumerate(np.asarray(layer.conv_w)))
    conv = conv / (1 + np.exp(-conv))
    q, k, v = np.split(conv, [hk * d, 2 * hk * d], axis=-1)

    def normalize(u):
        u = u.reshape(b, t, hk, d)
        return np.repeat(u / np.sqrt((u * u).sum(-1, keepdims=True) + 1e-6), hv // hk, axis=2)

    q, k = normalize(q) * (d ** -0.5), normalize(k)
    v = v.reshape(b, t, hv, d)
    state = np.asarray(cache.gdn_rec.get(0, np.zeros((b, hv, d, d), np.float32)))
    outputs, states = [], []
    for i in range(t):
        state = state * g[:, i, :, None, None]
        prediction = (state * k[:, i, :, None, :]).sum(-1)
        delta = (v[:, i] - prediction) * beta[:, i, :, None]
        state = state + delta[..., None] * k[:, i, :, None, :]
        states.append(state)
        outputs.append((state * q[:, i, :, None, :]).sum(-1))
    y = np.stack(outputs, axis=1)
    y = y / np.sqrt((y * y).mean(-1, keepdims=True) + cfg.rms_norm_eps)
    y *= np.asarray(layer.gdn_norm_w.astype(mx.float32))
    gate = (1 if cfg.output_gate_type == "sigmoid" else z) / (1 + np.exp(-z))
    return y.reshape(z.shape) * gate, cat, states


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("length", [1, 4, 17, 512])
@pytest.mark.parametrize("gate", ["sigmoid", "silu"])
@pytest.mark.parametrize("initial,history", [(False, False), (True, True)])
def test_gdn_matches_fp32(batch, length, gate, initial, history):
    layer, x, cache = _case(batch, length, gate, initial=initial)
    expected, cat, states = _fp32_reference(layer, x, cache)
    actual = layer._run_gdn(x, cache, record_hist=history)
    np.testing.assert_allclose(np.asarray(actual), expected, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(np.asarray(cache.gdn_conv[0]), cat[:, -3:])
    np.testing.assert_allclose(np.asarray(cache.gdn_rec[0]), states[-1], atol=1e-6)
    if history:
        conv = mx.stack(cache.gdn_conv_hist[0])
        rec = mx.stack(cache.gdn_rec_hist[0])
        np.testing.assert_array_equal(np.asarray(conv), [cat[:, i + 1:i + 4] for i in range(length)])
        np.testing.assert_allclose(np.asarray(rec), states, atol=1e-6)
    else:
        assert not cache.gdn_conv_hist and not cache.gdn_rec_hist
        assert mx.array_equal(actual, layer._run_gdn(x, None)).item()


@pytest.mark.parametrize("gate", ["sigmoid", "silu"])
def test_gdn_bfloat16_chunk_and_rollback(gate):
    layer, x, cache = _case(2, 512, gate, dim=128, dtype=mx.bfloat16)
    full = Qwen4CacheMLX(layer.cfg)
    expected = layer._run_gdn(x, full)
    first = layer._run_gdn(x[:, :17], cache)
    verify = layer._run_gdn(x[:, 17:21], cache, record_hist=True)
    cache.rollback_verify(n_keep=2, start_pos=17)
    one = layer._run_gdn(x[:, 19:20], cache)
    rest = layer._run_gdn(x[:, 20:], cache)
    actual = mx.concatenate([first, verify[:, :2], one, rest], axis=1)
    assert actual.dtype == mx.bfloat16
    assert mx.array_equal(actual, expected).item()
    assert mx.array_equal(cache.gdn_conv[0], full.gdn_conv[0]).item()
    assert mx.array_equal(cache.gdn_rec[0], full.gdn_rec[0]).item()


@pytest.mark.parametrize("length", [2, 3, 4, 5, 6])
def test_verify_releases_rejected_states(length):
    layer, x, cache = _case(1, length, "sigmoid", dim=128, dtype=mx.bfloat16)
    result = layer._run_gdn(x, cache, record_hist=True)
    mx.eval(result, cache.gdn_rec_hist)
    mx.synchronize()
    # A slice of one packed history would retain all the rejected rows until
    # the next evaluation. Check immediately after rollback, before that happens.
    state_bytes = cache.gdn_rec[0].nbytes
    before = mx.get_active_memory()
    cache.rollback_verify(n_keep=1, start_pos=0)
    assert before - mx.get_active_memory() >= (length - 1) * state_bytes
    ref = Qwen4CacheMLX(layer.cfg)
    layer._run_gdn(x[:, :1], ref)
    assert mx.array_equal(cache.gdn_rec[0], ref.gdn_rec[0]).item()
    assert mx.array_equal(cache.gdn_conv[0], ref.gdn_conv[0]).item()


@pytest.mark.parametrize("device,dim,taps", [(mx.cpu, 32, 4), (mx.gpu, 16, 4), (mx.gpu, 32, 3)])
def test_gdn_fallback(device, dim, taps):
    with mx.stream(device):
        layer, x, cache = _case(1, 17, "silu", dim=dim, taps=taps, initial=True)
        # Give the fallback GPU matrix multiply inputs it can represent exactly.
        x = x.astype(mx.bfloat16).astype(mx.float32)
        expected, cat, states = _fp32_reference(layer, x, cache)
        actual = layer._run_gdn(x, cache)
        np.testing.assert_allclose(np.asarray(actual), expected, atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal(np.asarray(cache.gdn_conv[0]), cat[:, 1 - taps:])
        np.testing.assert_allclose(np.asarray(cache.gdn_rec[0]), states[-1], atol=1e-6)
