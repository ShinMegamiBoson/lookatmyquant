"""Checks the PyTorch decoders against the float64 numpy references in `runtime_mlx/inkling/kernels.py::_selftest`.

The numpy references below are copied from that self-test (the spec the author's Metal kernels are checked against),
so a mismatch here means our decoder disagrees with the author's format, not just with itself.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime_cuda.inkling.formats import (  # noqa: E402
    HASH_MULT_U32,
    decode_lm,
    decode_trellis,
    effective_weight,
    hadamard_factors_np,
    rht_in,
    rht_in_stack,
    rht_out,
    rht_out_stack,
    trellis_states,
)
from runtime_cuda.qwen4.codec import FMT_TO_ID, PERIODIC_RTR_KSEQ, decode_trellis_np, rtr_wpr

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NEW_RTR = [
    ("rtr1p5", (1, 2)), ("rtr2p25", (2, 2, 2, 3)), ("rtr2p5", (2, 3)),
    ("rtr2p75", (2, 3, 3, 3)), ("rtr3p5", (3, 4)), ("rtr5", (5,)),
]


@pytest.mark.parametrize("fmt,steps", NEW_RTR)
@pytest.mark.parametrize("n", [None, 256, 512, 2048], ids=["one_word_aligned_period_group", "256", "512", "2048"])
def test_periodic_states_and_weights(fmt, steps, n):
    """Independent oracle: read each row as one Python integer and consume it from the low end."""
    if n is None:
        n = len(steps) * 32 // math.gcd(32, sum(steps))
    rng = np.random.default_rng(n)
    wpr = n // len(steps) * sum(steps) // 32
    words = rng.integers(0, 2**32, size=(2, 3, wpr), dtype=np.uint32)
    words[0, 0] = 0xFFFFFFFF  # the first state must still zero-extend
    words[0, 1] = 0
    states = np.empty((2, 3, n), dtype=np.int64)
    for row in np.ndindex(words.shape[:-1]):
        stream = int.from_bytes(words[row].astype("<u4").tobytes(), "little")
        for j in reversed(range(n)):
            states[row][j] = stream & 4095
            stream >>= steps[j % len(steps)]
        assert stream == 0

    assert PERIODIC_RTR_KSEQ[fmt] == steps
    assert FMT_TO_ID[fmt] == 11 + NEW_RTR.index((fmt, steps))
    assert rtr_wpr(n, fmt) == wpr
    with pytest.raises(ValueError):
        rtr_wpr(n - len(steps), fmt)
    with pytest.raises(ValueError):
        decode_trellis_np(words[..., :-1], np.ones((2, 3)), np.arange(4096), n, fmt)
    np.testing.assert_array_equal(decode_trellis_np(words, np.ones((2, 3)), np.arange(4096), n, fmt), states)
    np.testing.assert_array_equal(trellis_states(_t(words), n, fmt, 1).cpu(), states)
    lut = rng.normal(size=4096).astype(np.float16)
    scales = rng.uniform(-0.2, 0.2, (2, 3)).astype(np.float16)
    want = lut[states].astype(np.float32) * scales.astype(np.float32)[..., None]
    np.testing.assert_array_equal(decode_trellis_np(words, scales, lut, n, fmt), want)
    got = decode_trellis(_t(words), _t(scales), _t(lut), n, fmt)
    np.testing.assert_array_equal(got.cpu(), want)


def test_fixed_width_trellis_compatibility():
    legacy = ("rtr1", "rtr2", "rtr3", "rtr4", "lm4", "lm5", "lm6", "lm8", "nvfp4r", "fp16", "mean")
    assert [FMT_TO_ID[f] for f in legacy] == list(range(11))
    rng = np.random.default_rng(128)
    lut = rng.normal(size=4096).astype(np.float16)
    for k in range(1, 6):
        codes = rng.integers(0, 2**32, (2, 4*k), np.uint32)
        scales = np.array([0.75, -1.5], np.float16)
        fixed = decode_trellis_np(codes, scales, lut, 128, k=k)
        np.testing.assert_array_equal(fixed, decode_trellis_np(codes, scales, lut, 128, f"rtr{k}"))


@pytest.mark.skipif(DEV.type != "cuda", reason="requires a CUDA or HIP GPU and Triton")
@pytest.mark.parametrize("fmt", ["rtr2p75", "lm4", "lm5"])
def test_large_prefill_with_output_rotation(fmt):
    from runtime_cuda.inkling.packed_modules import FastPackedLinear
    from runtime_cuda.tests.inkling_v080_fixture import linear_case

    meta, arrays, luts, x, expected = linear_case(fmt, out_rot=True)
    linear = FastPackedLinear(meta, arrays, {name: _t(table) for name, table in luts.items()}, DEV)
    # 66 rows exercise both the 64-row tile and its masked tail on Ampere and newer.
    actual = linear(_t(np.tile(x, (2, 1))))
    np.testing.assert_allclose(actual.cpu(), np.tile(expected, (2, 1)), atol=1e-4, rtol=0)


def test_grouped_prefill_retry_preserves_pairs(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    pytest.importorskip("triton")
    from runtime_cuda.inkling import triton_kernels as kernels

    monkeypatch.setattr(kernels, "_SMALL_BLOCK_ONLY", set())
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    kernel = MagicMock()
    monkeypatch.setattr(kernels, "_packed_mm_kernel", kernel)
    launch = kernel.__getitem__.return_value
    launch.side_effect = [kernels.OutOfResources(2, 1, "shared memory"), None]
    x = torch.zeros(70, 128)
    be, bp = kernels.group_by_expert(torch.arange(len(x)) % 2, 2, 64)
    kernels.packed_matmul(x, x, x, "rtr2p75", 32, 128, lut=x, block_expert=be, block_pairs=bp,
                          n_pairs=len(x), BLOCK_T=64, BLOCK_M=32, BLOCK_N=32)
    large, small = launch.call_args_list
    assert [call.kwargs["BLOCK_T"] for call in (large, small)] == [64, 16]
    assert torch.equal(small.args[6].repeat_interleave(16), be.repeat_interleave(64))
    assert torch.equal(small.args[7], bp)
    assert kernels.prefill_block_t("rtr2p75", x.device) == 16
    assert kernels.prefill_block_t("rtr2p5", x.device) == 64
    assert kernels.prefill_block_t("nvfp4", x.device) == 16


@pytest.mark.skipif(DEV.type != "cuda", reason="requires a CUDA or HIP GPU and Triton")
@pytest.mark.parametrize("n", [256, 512, 2048])
def test_periodic_cuda_stages_and_graph(n):
    """Route eight slabs for one and five tokens, then replay with different experts."""
    from runtime_cuda.inkling.gemv import (
        DenseStageGEMV, MoESideGEMV, _moe_gemv_grouped_kernel, _pack_moe_groups_kernel, packed_gemv,
    )

    rng = np.random.default_rng(n)
    fmts = [fmt for fmt, _ in NEW_RTR] + ["rtr2", "rtr4"]
    m = 37
    mats, slabs, weights = [], [], []
    for fmt in fmts:
        words = rng.integers(0, 2**32, (m, rtr_wpr(n, fmt)), dtype=np.uint32)
        lut = rng.normal(size=4096).astype(np.float16)
        scales = rng.uniform(0.01, 0.02, m).astype(np.float16)
        codes, sc, table = _t(words), _t(scales), _t(lut)
        mats.append((fmt, m, codes, sc, table))
        slabs.append((fmt, codes[None], sc[None], table))
        weights.append(_t(decode_trellis_np(words, scales, lut, n, fmt)))
    eids = torch.arange(8, device=DEV, dtype=torch.int32)
    dense = DenseStageGEMV(mats, n, [0] * len(mats))
    side = MoESideGEMV(slabs, eids, torch.zeros_like(eids), m, n)
    for t in (1, 5):
        x = _t(rng.normal(size=(t, n)).astype(np.float16)).float()
        refs = torch.stack([(x.double() @ w.double().T).float() for w in weights], dim=1)
        out = dense(x if t == 1 else x[None]).reshape(t, 8, m)
        torch.testing.assert_close(out, refs, atol=1e-4, rtol=0)
        for i, (fmt, _, codes, scales, table) in enumerate(mats):
            out = packed_gemv(x, codes, scales, fmt, m, n, table)
            torch.testing.assert_close(out, refs[:, i], atol=1e-4, rtol=0)
        ids = eids.repeat(t)
        side(x, ids, 8)  # compile before capture
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            routed = side(x, ids, 8)
        ids.copy_(eids.flip(0).repeat(t))
        graph.replay()
        torch.testing.assert_close(routed.reshape(t, 8, m), refs.flip(1), atol=1e-4, rtol=0)

        group_ids = torch.empty_like(ids)
        slots = torch.empty((ids.numel(), 4), dtype=ids.dtype, device=DEV)
        _pack_moe_groups_kernel[(1,)](ids, group_ids, slots, ids.numel())
        grouped = torch.full_like(routed, float("nan"))
        _moe_gemv_grouped_kernel[(math.ceil(m / side.BLOCK_M), ids.numel())](
            x, group_ids, slots, side.slab_of, side.loc_of, grouped, *side.ptrs, x, *side.nv, x.stride(0),
            m, n, 8, x.stride(0), grouped.stride(0), GROUPS=1, NSLAB=8, BLOCK_M=side.BLOCK_M,
            BLOCK_C=side.BLOCK_C, HAS_NV=False, num_warps=side.num_warps, **side.consts,
        )
        torch.testing.assert_close(grouped.reshape(t, 8, m), refs.flip(1), atol=1e-4, rtol=0)


def _t(a: np.ndarray) -> torch.Tensor:
    if a.dtype == np.uint32:
        a = a.view(np.int32)
    return torch.from_numpy(np.ascontiguousarray(a)).to(DEV)


def _exact_hadamard_matmul(x: np.ndarray, s: np.ndarray, A: np.ndarray, B: np.ndarray, *, out: bool) -> np.ndarray:
    """Exact float64 Kronecker-factored RHT: equivalent to x @ R.T (in) or x @ R (out) without materializing n x n."""
    n = x.shape[-1]
    a, b = A.shape[0], B.shape[0]
    inv_sqrt = 1.0 / math.sqrt(n)
    if not out:
        xs = (x * s).reshape(-1, a, b)
        return (A @ xs @ B.T).reshape(x.shape) * inv_sqrt
    z = (A.T @ x.reshape(-1, a, b) @ B).reshape(x.shape)
    return z * (s * inv_sqrt)


@pytest.mark.parametrize("rows", [3, 200])  # under and over RHT_KERNEL_MAX_ROWS: Triton kernel, then the matmul form
@pytest.mark.parametrize("n", [2304, 3072, 5120, 6144, 17408])  # Inkling and Qwen3.5/3.8 widths
def test_rht_paths_match_kron(n, rows):
    A, B = hadamard_factors_np(n)
    rng = np.random.default_rng(n + rows)
    s = rng.choice([-1.0, 1.0], size=(2, n))
    x = rng.standard_normal((2, rows, n))
    if n <= 3072:
        R = [np.kron(A, B) * si[None, :] / math.sqrt(n) for si in s]
        want_in = [x[i] @ R[i].T for i in range(2)]
        want_out = [x[i] @ R[i] for i in range(2)]
    else:
        # Materializing 17408x17408 float64 takes >2.4 GB per matrix; use the exact factored float64 Kronecker product.
        want_in = [_exact_hadamard_matmul(x[i], s[i], A, B, out=False) for i in range(2)]
        want_out = [_exact_hadamard_matmul(x[i], s[i], A, B, out=True) for i in range(2)]
    xs, ss = _t(x.astype(np.float32)), _t(s.astype(np.float32))
    assert np.abs(rht_in(xs[0], ss[0]).double().cpu().numpy() - want_in[0]).max() < 1e-4
    assert np.abs(rht_out(xs[0], ss[0]).double().cpu().numpy() - want_out[0]).max() < 1e-4
    got = rht_in_stack(xs, ss).double().cpu().numpy()
    assert max(np.abs(got[i] - want_in[i]).max() for i in range(2)) < 1e-4
    got = rht_out_stack(xs, ss).double().cpu().numpy()
    assert max(np.abs(got[i] - want_out[i]).max() for i in range(2)) < 1e-4


@pytest.mark.parametrize("n", [2304, 1152, 3072, 1024, 384])
def test_hadamard_is_hadamard_and_rht_matches_kron(n):
    A, B = hadamard_factors_np(n)
    H = np.kron(A, B)
    assert H.shape == (n, n)
    assert np.allclose(H @ H.T, n * np.eye(n))
    rng = np.random.default_rng(n)
    s = rng.choice([-1.0, 1.0], size=n)
    x = rng.standard_normal((3, n))
    R = H * s[None, :] / math.sqrt(n)
    want_in = x @ R.T
    got_in = rht_in(_t(x.astype(np.float32)), _t(s.astype(np.float32))).double().cpu().numpy()
    assert np.abs(got_in - want_in).max() < 1e-4
    got_out = rht_out(_t(x.astype(np.float32)), _t(s.astype(np.float32))).double().cpu().numpy()
    assert np.abs(got_out - x @ R).max() < 1e-4  # rht_out(y) = y @ R_out with R_out = H diag(s) / sqrt(n)
    back = rht_out(rht_in(_t(x.astype(np.float32)), _t(s.astype(np.float32))), _t(s.astype(np.float32)))
    assert np.abs(back.double().cpu().numpy() - x).max() < 1e-4


def _numpy_trellis_ref(x, codes, scales, lut, eids, m, n, k, g, K, hmult):
    """Verbatim logic of the `_selftest` trellis reference."""
    wpr = (n * k) // 32
    shift = np.uint32(32 - int(round(math.log2(K))))
    y_ref = np.zeros((len(eids), m), dtype=np.float64)
    for slot, eid in enumerate(eids):
        acc = np.zeros(m, dtype=np.float64)
        c_e = codes[eid]
        for j in range(0, n, g):
            last = j + g - 1
            bp = (n - 1 - last) * k
            wi, off = bp // 32, bp % 32
            w0 = c_e[:, wi].astype(np.uint64)
            w1 = c_e[:, wi + 1].astype(np.uint64) if wi + 1 < wpr else np.zeros(m, dtype=np.uint64)
            s = ((w0 >> np.uint64(off)) | (w1 << np.uint64(32 - off) if off > 0 else np.uint64(0))) & np.uint64(4095)
            idx = ((s.astype(np.uint32) * np.uint32(hmult)) >> shift).astype(np.int64) if hmult else s.astype(np.int64)
            if g == 1:
                acc += lut[idx].astype(np.float64) * float(x[slot, j])
            else:
                acc += lut[idx].astype(np.float64) @ x[slot, j : j + g].astype(np.float64)
        y_ref[slot] = acc * scales[eid].astype(np.float64)
    return y_ref


@pytest.mark.parametrize(
    "fmt,k,m,n,g,K,hmult",
    [
        ("ht2", 2, 256, 2304, 4, 512, HASH_MULT_U32),
        ("ht3", 3, 256, 1152, 2, 1024, HASH_MULT_U32),
        ("ht1", 1, 64, 2304, 4, 512, HASH_MULT_U32),
        ("rtr1", 1, 250, 2304, 1, 4096, 0),
        ("rtr2", 2, 100, 2304, 1, 4096, 0),
        ("rtr3", 3, 100, 2304, 1, 4096, 0),
        ("rtr4", 4, 128, 2304, 1, 4096, 0),
        ("rtr4", 4, 96, 1152, 1, 4096, 0),
    ],
)
def test_trellis_matches_selftest_reference(fmt, k, m, n, g, K, hmult):
    rng = np.random.default_rng(7)
    E = 3
    codes = rng.integers(0, 2**32, size=(E, m, (n * k) // 32), dtype=np.uint32)
    scales = rng.uniform(0.01, 0.05, size=(E, m)).astype(np.float16)
    lut = rng.standard_normal((K, g) if g > 1 else (K,)).astype(np.float16)
    eids = [0, 2]
    x = rng.standard_normal((len(eids), n)).astype(np.float32)
    want = _numpy_trellis_ref(x, codes, scales, lut, eids, m, n, k, g, K, hmult)
    W = decode_trellis(_t(codes), _t(scales), _t(lut), n, fmt)  # [E, m, n]
    got = torch.stack([_t(x)[i].double() @ W[e].double().T for i, e in enumerate(eids)]).cpu().numpy()
    err = np.linalg.norm(got - want) / np.linalg.norm(want)
    assert err < 1e-6, err


@pytest.mark.parametrize("k,m,n", [(6, 250, 2304), (8, 300, 2304), (6, 64, 3072)])
def test_lm_matches_selftest_reference(k, m, n):
    rng = np.random.default_rng(3)
    levels = np.sort(rng.standard_normal(1 << k)).astype(np.float32)
    idx = rng.integers(0, 1 << k, size=(m, n), dtype=np.uint8)
    if k == 8:
        packed = idx.reshape(-1)
    else:
        a = idx.reshape(-1, 4).astype(np.uint32)
        v = a[:, 0] | (a[:, 1] << 6) | (a[:, 2] << 12) | (a[:, 3] << 18)
        packed = np.stack([v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF], axis=-1).astype(np.uint8).reshape(-1)
    scales = rng.uniform(0.01, 0.05, size=(m,)).astype(np.float16)
    want = levels[idx].astype(np.float64) * scales.astype(np.float64)[:, None]
    got = decode_lm(_t(packed), _t(scales), _t(levels), m, n, k).double().cpu().numpy()
    assert np.abs(got - want).max() < 1e-6


def test_effective_weight_matches_linear_path():
    rng = np.random.default_rng(11)
    m, n = 384, 2304
    Q = _t(rng.standard_normal((m, n)).astype(np.float32))
    si = _t(rng.choice([-1.0, 1.0], size=n).astype(np.float32))
    so = _t(rng.choice([-1.0, 1.0], size=m).astype(np.float32))
    x = _t(rng.standard_normal((5, n)).astype(np.float32))
    y_path = rht_out(rht_in(x, si) @ Q.T, so)
    y_dense = x @ effective_weight(Q, si, so).T
    assert (y_path - y_dense).abs().max().item() < 1e-3 * y_path.abs().max().item()


def test_nvfp4_matches_upstream_reference():
    """runtime_mlx/test_inkling.py::test_nvfp4_unified_moe_all_modes builds its float64 reference this way."""
    from runtime_cuda.inkling.formats import decode_nvfp4, e4m3_table_np, E2M1

    rng = np.random.default_rng(4242)
    E, m, n = 3, 64, 1152
    c = rng.integers(0, 256, size=(E, m, n // 2), dtype=np.uint8)
    s = rng.integers(0, 256, size=(E, m, n // 16), dtype=np.uint8)
    o = rng.uniform(4e-5, 5e-4, size=(E,)).astype(np.float32)
    e2m1, e4m3 = np.array(E2M1, dtype=np.float64), e4m3_table_np().astype(np.float64)
    want = np.empty((E, m, n))
    for e in range(E):
        vals = np.stack([e2m1[c[e] & 0xF], e2m1[c[e] >> 4]], axis=-1).reshape(m, n // 16, 16)
        want[e] = (vals * e4m3[s[e]][..., None]).reshape(m, n) * float(o[e])
    got = decode_nvfp4(_t(c), _t(s), _t(o)).double().cpu().numpy()
    assert np.abs(got - want).max() <= 1e-6 * np.abs(want).max()
    # spot-check the E4M3 table against torch's own float8 decoding (NaN codes excepted)
    if hasattr(torch, "float8_e4m3fn"):
        b = torch.arange(256, dtype=torch.uint8)
        ref = b.view(torch.float8_e4m3fn).float().numpy()
        ok = ~np.isnan(ref)
        assert np.array_equal(ref[ok], e4m3_table_np()[ok])
