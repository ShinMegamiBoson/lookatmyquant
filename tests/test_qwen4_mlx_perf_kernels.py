"""Independent attention, routing and packed projection checks on Metal."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("requires Metal", allow_module_level=True)

from runtime_cuda.qwen4.codec import decode_trellis_np, fwht_pow2_np, rtr_wpr, unpack_lm_codes_np
from runtime_mlx.inkling.fast_kernels import build_fast_luts
from runtime_mlx.qwen4 import model as q4


def _float(x):
    return np.asarray(x.astype(mx.float32))


@pytest.mark.parametrize("bits", [0, 4, 8])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("start,length", [(0, 17), (2047, 1), (2050, 1), (2041, 17), (2115, 128), (1899, 512)])
def test_sparse_attention_dense_mask(bits, dtype, start, length):
    # The independent mask includes a partial group, and deliberately ties
    # some index scores. Leave spare capacity filled with unrelated values.
    rng = np.random.default_rng(871)
    batch, heads, gs, budget = 1, 2, 4, 2048
    dim = 256 if length == 17 else 64
    end = start + length
    q = mx.array(rng.normal(size=(batch, heads, length, dim)), dtype)
    iq = rng.integers(-2, 3, (batch, length, 3, 16)).astype(np.float32)
    groups = rng.integers(-2, 3, (batch, (end + 48) // gs, 16)).astype(np.float32)
    kv = [mx.array(rng.normal(size=(batch, 1, end + 48, dim)), dtype) for _ in range(2)]
    parts = [mx.quantize(a, group_size=32, bits=bits) if bits else (a,) for a in kv]
    got = q4._qsa_attention(q, mx.array(iq), mx.array(groups), *parts,
                            start=start, gs=gs, budget=budget, bits=bits)
    k, v = [_float(mx.dequantize(*p, group_size=32, bits=bits) if bits else p[0]) for p in parts]
    ranks = np.maximum(iq[0] @ groups[0].T, 0).sum(1)
    mask = np.zeros((length, end), bool)
    for t, count in enumerate(range(start + 1, end + 1)):
        complete = count // gs
        chosen = np.argsort(-ranks[t, :complete], kind="stable")[:budget // gs]
        mask[t, chosen[:, None] * gs + np.arange(gs)] = True
        mask[t, complete * gs:count] = True
    # Sum in double precision so a rounded FP32 score cannot tip an
    # almost-halfway result onto the wrong side of a BF16 boundary.
    scores = (_float(q).astype(np.float64) @ k[:, :, :end].swapaxes(-1, -2)) / dim**0.5
    scores = np.where(mask, scores, -np.inf)
    prob = np.exp(scores - scores.max(-1, keepdims=True))
    reference = (prob / prob.sum(-1, keepdims=True)) @ v[:, :, :end]
    expected = _float(mx.array(reference, dtype))
    np.testing.assert_allclose(_float(got), expected, atol=1e-4 if dtype == mx.float32 else 2e-3, rtol=0)


@pytest.mark.parametrize("rows", [1, 4, 512])
def test_router_matches_mlx_including_ties(rows):
    mx.random.seed(19)
    for x in (mx.zeros((rows, 256)), mx.random.normal((rows, 256)),
              mx.random.normal((rows, 256)) * 128, mx.arange(256)[None].astype(mx.float32) % 11):
        ids, w = q4._qwen4_softmax_top8_norm(x)
        probs = mx.softmax(x, axis=-1)
        expected = mx.argpartition(-probs, 8, axis=-1)[:, :8]
        chosen = mx.take_along_axis(probs, expected, axis=-1)
        np.testing.assert_array_equal(np.array(ids), np.array(expected))
        np.testing.assert_array_equal(np.array(w), np.array(chosen / chosen.sum(axis=-1, keepdims=True)))


@pytest.mark.parametrize("fmt", ["rtr3", "rtr4", "rtr5", "lm5", "lm6", "lm8"])
def test_packed_rotations_and_hc_policy(fmt):
    rng = np.random.default_rng(832)
    m = n = 256
    scales = rng.uniform(0.01, 0.03, m).astype(np.float16)
    if fmt.startswith("lm"):
        bits = int(fmt[2:])
        table = np.linspace(-2, 2, 1 << bits, dtype=np.float16)
        codes = rng.integers(256, size=(m, n * bits // 8), dtype=np.uint8)
        W = table[unpack_lm_codes_np(codes, n, bits)].astype(np.float32) * scales[:, None]
    else:
        table = rng.normal(size=4096).astype(np.float16)
        codes = rng.integers(2**32, size=(m, rtr_wpr(n, fmt)), dtype=np.uint32)
        W = decode_trellis_np(codes, scales, table, n, fmt)
    signs = rng.choice([-1, 1], size=(2, n)).astype(np.float32)
    row_scale = rng.uniform(0.5, 1.5, m).astype(np.float32)
    tensors = dict(codes=mx.array(codes), scales=mx.array(scales),
                   s_in=mx.array(signs[0]), s_out=mx.array(signs[1]))
    luts = {fmt: mx.array(table)}
    lin = q4.PackedQwen4LinearMLX(fmt, (m, n), tensors, luts, build_fast_luts(luts),
                                 row_scale=mx.array(row_scale))
    W = fwht_pow2_np(W.astype(np.float16).astype(np.float32)) * signs[0]
    W = (fwht_pow2_np(W.T) * signs[1]).T * row_scale[:, None]
    np.testing.assert_array_equal(_float(q4._linear_weight_bf16(lin)), _float(mx.array(W, mx.bfloat16)))

    eligible = fmt in ("lm6", "lm8")
    assert q4._can_repack_hc_q8(lin, lin) == eligible
    if not eligible:
        x = mx.array(rng.normal(size=(4, n)), mx.bfloat16)
        xr = fwht_pow2_np(_float(x) * signs[0]).astype(np.float16).astype(np.float32)
        # Exercise the original packed stage with no secondary quantization.
        projected = lin._stage.matmul_rotated_f16(mx.array(xr, mx.float16), 4)
        expected = q4._rot_apply_vec(projected, tensors["s_out"], transpose=True).astype(x.dtype)
        expected = (expected.astype(mx.float32) * lin.row_scale).astype(x.dtype)
        assert mx.array_equal(lin(x), expected).item()
        return

    extra = mx.array(rng.normal(size=(3, n)), mx.bfloat16)
    packed = q4._repack_packed_linear_to_mlx_q8(lin, extra)
    want = mx.quantize(mx.concatenate([mx.array(W, mx.bfloat16), extra]), group_size=64, bits=8)
    for a, b in zip(packed, want):
        np.testing.assert_array_equal(_float(a) if a.dtype == mx.bfloat16 else np.array(a),
                                      _float(b) if b.dtype == mx.bfloat16 else np.array(b))
    # A unit-norm input checks the error on a fixed scale. Requantization is
    # lossy, so its absolute error also grows with input and weight magnitude.
    x = mx.array(rng.choice([-1., 1.], size=(4, n)) / np.sqrt(n), mx.bfloat16)
    got = q4._q8_matmul(x, packed)
    np.testing.assert_allclose(_float(got[:, :m]), _float(lin(x)), atol=2e-3, rtol=0)
    lin.lora_A = mx.ones((1, n))
    assert not q4._can_repack_hc_q8(lin, lin)


@pytest.mark.parametrize("rows", [1, 4, 512])
def test_hyper_connection_and_expert_reductions(rows):
    mx.random.seed(178)
    x = mx.random.normal((rows, 8192)).astype(mx.bfloat16)
    gate = (8 * mx.random.normal(x.shape)).astype(x.dtype)
    w = mx.random.normal((8192,)).astype(x.dtype)
    norm = q4._q4_group_norm(x, w, 1e-6, 2048)
    ref = q4._rms_norm_group_c(x, w, 1e-6, 2048)
    assert mx.array_equal(norm, ref).item()
    mixed = q4._q4_hc_mix(gate, norm, 2048)
    assert mx.array_equal(mixed, q4._hc_mix_reference(gate, ref, 4, 2048)).item()
    dn = mx.random.normal((rows * 8, 2048))
    weights = mx.softmax(mx.random.normal((rows, 8)), axis=-1)
    for shared in (mixed, mixed.astype(mx.float32)):
        assert mx.array_equal(q4._q4_moe_sum(dn, weights, shared),
                              q4._moe_reduce_c(dn, weights, shared, rows, 8, 2048)).item()
