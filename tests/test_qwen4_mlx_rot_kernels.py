"""Bitwise comparisons against the original per-stage Metal rotation."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("requires Metal", allow_module_level=True)

from runtime_mlx import lamq as L
from runtime_mlx.qwen4.model import _pc_swiglu_c, _qwen4_swiglu_rht512, _rot_apply_vec


def _assert_bits(got, want):
    assert got.dtype == want.dtype and got.shape == want.shape
    bits = mx.uint16 if want.dtype == mx.float16 else mx.uint32
    assert mx.array_equal(got.view(bits), want.view(bits)).item()


def _signs(rng, shape):
    return mx.array(rng.integers(0, 2, shape, dtype=np.int8) * 2 - 1, mx.float32)


@pytest.mark.parametrize("n", [256, 512, 1024, 2048, 4096, 8192])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
def test_rot_pow2_bitwise(n, transpose, dtype):
    rng = np.random.default_rng(394 + n)
    unit = mx.ones((1,), mx.float32)
    for shape, sign_shape in [((n,), (n,)), ((2, 5, n), (3, n))]:
        x = mx.array(rng.standard_normal(shape, dtype=np.float32), dtype)
        signs = _signs(rng, sign_shape)
        ref = L.rot_apply(x, signs, unit, n, 1, transpose)
        _assert_bits(L.rot_pow2_apply(x, signs, transpose), ref)
        _assert_bits(_rot_apply_vec(x, signs, transpose, out_half=True), ref.astype(mx.float16))


@pytest.mark.parametrize("n,rows", [(512, 4096), (2048, 512), (8192, 4)])
def test_rot_broadcast_rows(n, rows):
    rng = np.random.default_rng(1024)
    x = mx.array(rng.standard_normal((rows, 1, n), dtype=np.float32), mx.bfloat16)
    x = mx.broadcast_to(x, (rows, 2, n))
    signs = _signs(rng, (2, n))
    ref = L.rot_apply(x, signs, mx.ones((1,)), n, 1, False)
    _assert_bits(_rot_apply_vec(x, signs), ref)


@pytest.mark.parametrize("n,masked", [(96, False), (96, True), (512, True), (128, False)])
@pytest.mark.parametrize("transpose", [False, True])
def test_rot_fallback(n, masked, transpose):
    rng = np.random.default_rng(130)
    x = mx.array(rng.standard_normal((6, n), dtype=np.float32), mx.bfloat16)
    signs = _signs(rng, (3, n))
    mask = mx.array([False, True, True, False, True, False]) if masked else None
    A, p = L._factor(n)
    P = L._paley(p - 1) if p > 1 else np.ones((1, 1))
    Pm = mx.array((P.T if transpose else P).reshape(-1), mx.float32)
    ref = L.rot_apply(x, signs, Pm, A, p, transpose, mask)
    _assert_bits(_rot_apply_vec(x, signs, transpose, mask), ref)
    _assert_bits(_rot_apply_vec(x, signs, transpose, mask, out_half=True), ref.astype(mx.float16))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("slots", [1, 8, 32, 4096])
def test_swiglu_rht512_bitwise(dtype, slots):
    rng = np.random.default_rng(930 + slots)
    gu = mx.array(rng.standard_normal((slots, 1024), dtype=np.float32) * 3, dtype)
    signs = _signs(rng, (slots, 512))
    mid = _pc_swiglu_c(gu, 512)
    ref = L.rot_apply(mid, signs, mx.ones((1,)), 512, 1, False).astype(mx.float16)
    _assert_bits(_qwen4_swiglu_rht512(gu, signs), ref)


def test_empty_slots():
    gu = mx.zeros((0, 1024), mx.bfloat16)
    signs = mx.zeros((0, 512))
    _assert_bits(_qwen4_swiglu_rht512(gu, signs), mx.zeros((0, 512), mx.float16))
    _assert_bits(_rot_apply_vec(gu[:, :512], signs), mx.zeros((0, 512)))


def test_cpu_rotation_and_swiglu():
    rng = np.random.default_rng(294)
    with mx.stream(mx.cpu):
        gu = mx.array(rng.standard_normal((5, 1024), dtype=np.float32), mx.bfloat16)
        signs = _signs(rng, (5, 512))
        x = _pc_swiglu_c(gu, 512).astype(mx.float32)
        ref = mx.hadamard_transform(x * signs, scale=1.0) * 512**-0.5
        _assert_bits(_qwen4_swiglu_rht512(gu, signs), ref.astype(mx.float16))

        mask = mx.array([True, False, True, False, True])
        rotated = mx.hadamard_transform(x, scale=1.0) * 512**-0.5
        ref = mx.where(mask[:, None], rotated * signs[mx.arange(5) % 2], x)
        _assert_bits(_rot_apply_vec(x, signs[:2], transpose=True, mask=mask), ref)
