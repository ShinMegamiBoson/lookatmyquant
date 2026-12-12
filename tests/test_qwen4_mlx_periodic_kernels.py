"""Bitwise checks for Qwen4's single-token, grouped and tiled periodic experts."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("requires Metal", allow_module_level=True)

from runtime_cuda.qwen4.codec import decode_trellis_np, rtr_wpr
from runtime_mlx.inkling import fast_kernels as fk
from runtime_mlx.qwen4.model import _StreamedMoESide


@pytest.fixture(scope="module")
def periodic_side():
    # Leave a partial row block in every kernel. Small dyadic values make all
    # products and partial sums exact, regardless of the matrix reduction tree.
    rng = np.random.default_rng(71)
    m, n = 137, 512
    slabs, tables, weights = [], {}, []
    for fmt in fk._CANONICAL_PERIODIC_SLABS:
        table = (rng.integers(-16, 17, 4096) / 16).astype(np.float16)
        codes = rng.integers(0, 2**32, (1, m, rtr_wpr(n, fmt)), dtype=np.uint32)
        scales = (rng.integers(1, 9, (1, m)) / 32).astype(np.float16)
        tables[fmt] = mx.array(table)
        slabs.append((fk.FMT_ID[fmt], mx.array(codes), mx.array(scales), None, None))
        weights.append(decode_trellis_np(codes[0], scales[0], table, n, fmt))
    fids = mx.array([s[0] for s in slabs], mx.uint32)
    side = fk.UnifiedMoESide(slabs, fids, mx.zeros_like(fids), m, n, fk.build_fast_luts(tables))
    return side, weights


def _reference(weights, x, ids, x_div):
    result = np.zeros((ids.size, weights[0].shape[0]), np.float32)
    for eid, weight in enumerate(weights):
        slots = np.flatnonzero(ids == eid)
        result[slots] = x[slots // x_div].astype(np.float32) @ weight.T
    return result


@pytest.mark.parametrize("x_div", [1, 8])
@pytest.mark.parametrize("tokens", [1, 4, 8, 32, 37, 64, 512])
def test_periodic_experts_exact(periodic_side, tokens, x_div):
    side, weights = periodic_side
    rng = np.random.default_rng(tokens)
    if tokens == 4:
        # Exercise all four counts in a grouped plan, including a second
        # work unit for an expert, and leave the last slot non-empty.
        ids = np.repeat(np.arange(8, dtype=np.uint32), [1, 2, 3, 4, 4, 5, 6, 7])
    else:
        ids = np.tile(np.arange(8, dtype=np.uint32), tokens)
    rng.shuffle(ids)
    x = (rng.integers(-8, 9, (len(ids) // x_div, side.n_cols)) / 8).astype(np.float16)
    expected = _reference(weights, x, ids, x_div)
    actual = np.array(side(mx.array(x), mx.array(ids), x_div))
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def test_periodic_single_token_pruned_experts(periodic_side):
    side, weights = periodic_side
    x = np.ones((8, side.n_cols), np.float16)
    ids = np.arange(8, dtype=np.uint32)
    ids[[0, 2, 7]] = 0xffffffff
    actual = np.array(side(mx.array(x), mx.array(ids), 1))
    np.testing.assert_array_equal(actual, _reference(weights, x, ids, 1))


@pytest.mark.parametrize("count", [8, 31])
def test_resident_and_streamed_reductions_match(count):
    # An expert can serve multiple rows in a streamed chunk. Its flat grid
    # must cover every row and preserve the resident kernel's reduction order.
    rng = np.random.default_rng(17)
    fmt, m, n = "rtr2p5", 137, 512
    fid = fk.FMT_ID[fmt]
    codes = mx.array(rng.integers(0, 2**32, (m, rtr_wpr(n, fmt)), dtype=np.uint32))
    scales = mx.array(rng.random(m), mx.float16)
    tables = {fmt: mx.array(rng.standard_normal(4096), mx.float16)}
    fast = fk.build_fast_luts(tables)
    resident = fk.UnifiedMoESide(
        [(fid, codes[None], scales[None], None, None)],
        mx.array([fid]), mx.array([0]), m, n, fast,
    )
    streamed = _StreamedMoESide([fmt], tables, fast, m, n)
    x = mx.array(rng.standard_normal((count, n)), mx.float16)
    flat = streamed(x, fmt, {"codes": codes, "scales": scales}, count)
    actual = resident(x, mx.zeros(count, mx.uint32), 1)
    np.testing.assert_array_equal(np.array(actual).view(np.uint32), np.array(flat).view(np.uint32))


def test_periodic_tiled_sorted_layouts(periodic_side):
    side, weights = periodic_side
    rng = np.random.default_rng(89)
    # Short and full units in the same grid exercise the adaptive tile sizes.
    ids = np.repeat(np.arange(8, dtype=np.uint32), [3, 8, 11, 16, 21, 31, 64, 128])
    rng.shuffle(ids)
    x = mx.array(rng.standard_normal((ids.size, side.n_cols)), mx.float16)
    eids = mx.array(ids)
    cache = fk.compute_moe_sorted_offsets(eids, len(weights))
    _, order = cache
    actual = side(x, eids, 1, sorted_cache=cache)
    expected = _reference(weights, np.array(x), ids, 1)
    np.testing.assert_allclose(np.array(actual), expected, rtol=1e-5, atol=1e-5)
    sorted_out = side(x, eids, 1, sorted_cache=cache, sorted_out=True)
    sorted_in = side(x[order], eids, 1, sorted_cache=cache, sorted_in=True)
    np.testing.assert_array_equal(np.array(sorted_out), np.array(actual[order]))
    np.testing.assert_array_equal(np.array(sorted_in), np.array(actual))
