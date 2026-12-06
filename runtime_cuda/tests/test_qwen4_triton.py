"""GPU checks for the fused Qwen4 Triton kernels: sparse-gather attention and the GatedDeltaNet prefill recurrence.

Everything that needs CUDA and Triton is skipped where either is missing. Attention results are compared with a
brute-force float64 oracle that applies a dense `[B, T, cap]` mask, at FP32 output (`< 1e-4`) and BF16 output
(`< 2e-3`). Cache rows past the context are filled with NaN so that any read of a masked token fails the test.
"""
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from runtime_cuda.qwen4 import triton_kernels as tk

DEV = "cuda"
GPU = torch.cuda.is_available() and tk.HAS_TRITON
NEEDS_GPU = unittest.skipUnless(GPU, "needs CUDA and Triton")
MODES = {"bf16": 0, "q8_0": 1, "q4_0": 2}
FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "test_qwen4_runtime.py"


def quantize(x: torch.Tensor, mode_id: int):
    """Reference encoder written from the storage layout, independent of the runtime's own."""
    if mode_id == 0:
        return x.to(torch.bfloat16), None
    limit = 127 if mode_id == 1 else 7
    blocks = x.float().unflatten(-1, (-1, 32))
    scale = blocks.abs().amax(dim=-1).clamp_min(1e-8) / limit
    q = (blocks / scale.unsqueeze(-1)).round().clamp(-limit, limit).flatten(-2)
    if mode_id == 2:
        q = (q + 8).to(torch.uint8)
        return q[..., 0::2] | (q[..., 1::2] << 4), scale.half()
    return q.to(torch.int8), scale.half()


def dequantize(buf: torch.Tensor, scale: torch.Tensor | None, mode_id: int) -> torch.Tensor:
    """The exact FP32 values a stored row stands for."""
    if mode_id == 0:
        return buf.float()
    if mode_id == 2:
        buf = torch.stack(((buf & 15).to(torch.int16) - 8, (buf >> 4).to(torch.int16) - 8), dim=-1).flatten(-2)
    return (buf.float().unflatten(-1, (-1, 32)) * scale.float().unsqueeze(-1)).flatten(-2)


def poison(buf: torch.Tensor, scale: torch.Tensor | None, start: int) -> None:
    """Make every row from `start` on decode to NaN."""
    if scale is None:
        buf[:, :, start:] = float("nan")
    else:
        buf[:, :, start:] = 127 if buf.dtype == torch.int8 else 255
        scale[:, :, start:] = float("nan")


def oracle(q, k, v, top_g, pos, scale, gs, *, valid_groups=None, tail_base=None, dense=False):
    """Float64 attention under a dense token mask. `k` and `v` hold clean dequantized rows `[B, H_kv, n, D]`."""
    B, H, T, D = q.shape
    h_kv, n = k.shape[1], k.shape[2]
    pos = pos.long()
    if dense:
        mask = torch.arange(n, device=q.device) <= pos[:, None]
        mask = mask.expand(B, T, n)
    else:
        done = (pos + 1) // gs
        offs = torch.arange(gs, device=q.device)
        # Column n collects every token the kernel must skip.
        count = torch.zeros((B, T, n + 1), dtype=torch.int64, device=q.device)
        g = torch.broadcast_to(top_g, (B, T, top_g.shape[-1])).long()
        ok = (g >= 0) & (g < done[None, :, None]) if valid_groups is None else torch.broadcast_to(valid_groups, g.shape) & (g >= 0)
        tok = g[..., None] * gs + offs
        ok = ok[..., None] & (tok < n)
        count.scatter_add_(2, torch.where(ok, tok, n).flatten(2), torch.ones_like(tok).flatten(2))
        base = (done * gs).expand(B, T) if tail_base is None else torch.broadcast_to(tail_base, (B, T)).long()
        tok = base[..., None] + offs
        ok = (offs < ((pos + 1) % gs)[:, None]) & (tok < n)
        count.scatter_add_(2, torch.where(ok, tok, n), torch.ones_like(tok))
        assert int(count[..., :n].max()) <= 1, "a test selection repeats a token"
        mask = count[..., :n] > 0
    q5 = q.double().reshape(B, h_kv, H // h_kv, T, D)
    out = torch.empty((B, h_kv, H // h_kv, T, D), dtype=torch.float64, device=q.device)
    for t in range(0, T, 16):
        part = slice(t, t + 16)
        logits = torch.einsum("bhrtd,bhnd->bhrtn", q5[:, :, :, part], k.double()) * scale
        logits = logits.masked_fill(~mask[:, None, None, part], -torch.inf)
        # A query with no token to attend to is defined to return zeros.
        probs = torch.nan_to_num(logits.softmax(dim=-1), nan=0.0)
        out[:, :, :, part] = torch.einsum("bhrtn,bhnd->bhrtd", probs, v.double())
    return out.reshape(B, H, T, D)


def select_groups(gen, B, pos, n_groups, budget, gs):
    """Top-scoring completed groups per query, as the indexer picks them; padding IDs are not yet completed."""
    scores = torch.rand((B, pos.numel(), n_groups), generator=gen)
    done = ((pos.cpu() + 1) // gs)[None, :, None]
    scores = scores.masked_fill(torch.arange(n_groups) >= done, -torch.inf)
    return scores.topk(min(budget // gs, n_groups), dim=-1).indices.to(torch.int32)


def make_case(seed, mode, *, B=1, H=16, h_kv=2, D=256, T=1, kv_len=96, budget=16, gs=4, peak=2.0, spare=8):
    """Random queries at the last `T` of `kv_len` positions, a cache with `spare` poisoned rows, and selections."""
    gen = torch.Generator().manual_seed(seed)
    mode_id = MODES[mode]
    start = max(0, kv_len - T)
    n = start + T
    pos = torch.arange(start, n, dtype=torch.int32)
    q = (torch.randn((B, T, H, D), generator=gen) * peak).to(torch.bfloat16).to(DEV).transpose(1, 2)
    k_buf, k_scale = quantize(torch.randn((B, h_kv, n + spare, D), generator=gen).to(DEV), mode_id)
    v_buf, v_scale = quantize((torch.randn((B, h_kv, n + spare, D), generator=gen) * 0.08).to(DEV), mode_id)
    k_ref = dequantize(k_buf, k_scale, mode_id)[:, :, :n]
    v_ref = dequantize(v_buf, v_scale, mode_id)[:, :, :n]
    poison(k_buf, k_scale, n)
    poison(v_buf, v_scale, n)
    top_g = select_groups(gen, B, pos, n // gs, budget, gs).to(DEV)
    return SimpleNamespace(
        q=q, k=k_buf, v=v_buf, ks=k_scale, vs=v_scale, k_ref=k_ref, v_ref=v_ref, top_g=top_g, pos=pos.to(DEV),
        scale=D ** -0.5, gs=gs, mode_id=mode_id, n=n,
    )


def run_sparse(c, **kwargs):
    return tk.qsa_sparse_attn_fwd(c.q, c.k, c.v, c.ks, c.vs, c.top_g, c.pos, c.scale, c.gs, c.mode_id, **kwargs)


def delta_rule_loop(q, k, v, beta, decay, S):
    """The Python reference recurrence from `Qwen4DecoderLayer._run_gdn`; returns outputs and the final state."""
    rep = v.shape[2] // q.shape[2]
    q, k, v = q.float().repeat_interleave(rep, dim=2), k.float().repeat_interleave(rep, dim=2), v.float()
    outs = []
    for t in range(q.shape[1]):
        S = S * decay[:, t, :, None, None]
        delta = (v[:, t] - (S * k[:, t, :, :, None]).sum(dim=-2)) * beta[:, t, :, None]
        S = S + k[:, t, :, :, None] * delta[:, :, None, :]
        outs.append((S * q[:, t, :, :, None]).sum(dim=-2))
    return torch.stack(outs, dim=1), S


def delta_rule_case(seed, *, B=1, T=13, n_kh=16, n_vh=32, d_k=128, d_v=128):
    gen = torch.Generator().manual_seed(seed)
    unit = torch.nn.functional.normalize
    q = (unit(torch.randn((B, T, n_kh, d_k), generator=gen), dim=-1) * d_k ** -0.5).to(DEV)
    k = unit(torch.randn((B, T, n_kh, d_k), generator=gen), dim=-1).to(DEV)
    v = torch.randn((B, T, n_vh, d_v), generator=gen).to(torch.bfloat16).to(DEV)
    beta = torch.rand((B, T, n_vh), generator=gen).to(DEV)
    decay = torch.rand((B, T, n_vh), generator=gen).mul(0.5).add(0.5).to(DEV)
    S = (torch.randn((B, n_vh, d_k, d_v), generator=gen) * 0.1).to(DEV)
    return q, k, v, beta, decay, S


class KvCodecTests(unittest.TestCase):
    def test_runtime_encoder_matches_the_layout_the_kernel_decodes(self):
        from runtime_cuda.qwen4.attention import quantize_kv

        x = torch.randn((2, 2, 9, 64), generator=torch.Generator().manual_seed(7))
        x[0, 0, 0] = 0.0
        for mode, mode_id in (("q8_0", 1), ("q4_0", 2)):
            want_q, want_s = quantize(x, mode_id)
            got_q, got_s = quantize_kv(x, mode)
            self.assertEqual(got_q.dtype, want_q.dtype)
            self.assertTrue(torch.equal(got_q, want_q), mode)
            self.assertTrue(torch.equal(got_s, want_s), mode)
            limit = 127 if mode_id == 1 else 7
            error = (dequantize(got_q, got_s, mode_id) - x).abs().amax(dim=-1)
            self.assertTrue(bool((error <= x.abs().amax(dim=-1) / limit).all()), mode)


@NEEDS_GPU
class QsaSparseAttnTests(unittest.TestCase):
    def assert_close(self, c, ref, **kwargs):
        exact = run_sparse(c, out_dtype=torch.float32, **kwargs)
        rounded = run_sparse(c, **kwargs)
        self.assertEqual(rounded.dtype, c.q.dtype)
        self.assertEqual(tuple(rounded.shape), tuple(c.q.shape))
        self.assertTrue(bool(torch.isfinite(exact).all()))
        self.assertLess((exact.double() - ref).abs().max().item(), 1e-4)
        self.assertLess((rounded.double() - ref).abs().max().item(), 2e-3)
        return exact

    def test_matches_dense_oracle_across_modes_lengths_and_budgets(self):
        shapes = ((96, 16, dict(H=4, h_kv=2, D=64)), (4096, 2048, dict(H=16, h_kv=2, D=256)))
        seed = 0
        for mode in MODES:
            for kv_len, budget, dims in shapes:
                for T in (1, 4, 37, 128):
                    seed += 1
                    with self.subTest(mode=mode, kv_len=kv_len, budget=budget, T=T):
                        c = make_case(seed, mode, T=T, kv_len=kv_len, budget=budget, **dims)
                        self.assert_close(c, oracle(c.q, c.k_ref, c.v_ref, c.top_g, c.pos, c.scale, c.gs))

    def test_every_tail_length(self):
        for mode in MODES:
            for kv_len in range(93, 101):
                with self.subTest(mode=mode, kv_len=kv_len):
                    c = make_case(kv_len, mode, H=4, D=64, kv_len=kv_len)
                    self.assert_close(c, oracle(c.q, c.k_ref, c.v_ref, c.top_g, c.pos, c.scale, c.gs))

    def test_negative_and_uncompleted_ids_and_fully_masked_tiles(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                c = make_case(11, mode, H=4, D=64, T=3, kv_len=600, budget=256)
                groups = c.top_g.shape[-1]  # 64 groups = 8 tiles of 32 tokens, then the tail
                done = int((c.pos[0] + 1) // c.gs)
                c.top_g[:] = -1
                c.top_g[:, :, 40:44] = torch.tensor([3, done - 1, 17, 90], dtype=torch.int32, device=DEV)
                c.top_g[:, 1, 41] = done + 5      # not yet completed for any query
                c.top_g[:, 2, 60] = -7
                self.assertEqual(groups, 64)
                self.assert_close(c, oracle(c.q, c.k_ref, c.v_ref, c.top_g, c.pos, c.scale, c.gs))

    def test_query_with_nothing_to_attend_returns_zeros(self):
        c = make_case(12, "bf16", H=4, D=64, T=1, kv_len=96)
        self.assertEqual(int(c.pos[0] + 1) % c.gs, 0)
        c.top_g[:] = -1
        out = run_sparse(c)
        self.assertEqual(float(out.float().abs().max()), 0.0)

    def test_strided_and_expanded_inputs(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                c = make_case(21, mode, B=2, H=6, h_kv=2, D=64, T=5, kv_len=200, budget=64)
                ref = oracle(c.q, c.k_ref, c.v_ref, c.top_g, c.pos, c.scale, c.gs)
                base = self.assert_close(c, ref)

                def spread(x, dim):
                    """Same values, every other slot of a twice-as-long axis, so the stride doubles."""
                    shape = list(x.shape)
                    shape[dim] *= 2
                    wide = torch.zeros(shape, dtype=x.dtype, device=x.device)
                    index = [slice(None)] * x.ndim
                    index[dim] = slice(0, None, 2)
                    wide[tuple(index)] = x
                    return wide[tuple(index)]

                s = SimpleNamespace(**vars(c))
                s.q = spread(c.q.contiguous(), 3)
                s.k, s.v = spread(c.k, 1), spread(c.v, 3)
                if c.ks is not None:
                    s.ks, s.vs = spread(c.ks, 3), spread(c.vs, 1)
                s.top_g = spread(c.top_g, 2)
                for x in (s.q, s.k, s.v, s.top_g):
                    self.assertFalse(x.is_contiguous())
                self.assertTrue(torch.equal(run_sparse(s, out_dtype=torch.float32), base))

                same = torch.arange(c.n // c.gs, dtype=torch.int32, device=DEV).expand(2, 5, -1)
                self.assertEqual(same.stride()[:2], (0, 0))
                s.top_g = same
                self.assert_close(s, oracle(c.q, c.k_ref, c.v_ref, None, c.pos, c.scale, c.gs, dense=True))

    def test_head_group_and_dimension_shapes(self):
        shapes = (
            dict(H=2, h_kv=2, D=32), dict(H=6, h_kv=2, D=64), dict(H=8, h_kv=1, D=32), dict(H=32, h_kv=1, D=32),
            dict(H=4, h_kv=2, D=64, gs=3), dict(H=4, h_kv=2, D=64, gs=8), dict(H=4, h_kv=4, D=128, B=3),
        )
        for mode in MODES:
            for seed, dims in enumerate(shapes):
                with self.subTest(mode=mode, **dims):
                    c = make_case(30 + seed, mode, T=9, kv_len=131, budget=48, **dims)
                    self.assert_close(c, oracle(c.q, c.k_ref, c.v_ref, c.top_g, c.pos, c.scale, c.gs))
        c = make_case(40, "bf16", H=4, D=48, T=9, kv_len=131, budget=48)  # head_dim that is not a power of two
        self.assert_close(c, oracle(c.q, c.k_ref, c.v_ref, c.top_g, c.pos, c.scale, c.gs))

    def test_float32_queries_and_cache(self):
        c = make_case(41, "bf16", H=4, D=64, T=9, kv_len=131, budget=48)
        gen = torch.Generator().manual_seed(41)
        c.q = torch.randn(tuple(c.q.shape), generator=gen).to(DEV) * 2.0
        c.k, c.v = torch.randn(tuple(c.k.shape), generator=gen).to(DEV), torch.randn(tuple(c.v.shape), generator=gen).to(DEV) * 0.08
        ref = oracle(c.q, c.k[:, :, :c.n], c.v[:, :, :c.n], c.top_g, c.pos, c.scale, c.gs)
        out = run_sparse(c)
        self.assertEqual(out.dtype, torch.float32)
        self.assertLess((out.double() - ref).abs().max().item(), 1e-4)

    def test_staged_groups_with_remapped_ids(self):
        """What host-KV staging does: gather only the needed groups, then address them by staged index."""
        for mode in ("bf16", "q8_0", "q4_0"):
            with self.subTest(mode=mode):
                c = make_case(51, mode, H=4, D=64, T=6, kv_len=403, budget=64)
                c.top_g[:, 2, 5] = -1
                ref = oracle(c.q, c.k_ref, c.v_ref, c.top_g, c.pos, c.scale, c.gs)
                direct = self.assert_close(c, ref)

                done, tail = (c.pos + 1) // c.gs, (c.pos + 1) % c.gs
                valid = (c.top_g >= 0) & (c.top_g < done[None, :, None])
                union = torch.unique(torch.cat((c.top_g[valid], done[tail > 0])))
                tokens = (union[:, None] * c.gs + torch.arange(c.gs, device=DEV)).flatten()
                s = SimpleNamespace(**vars(c))
                s.k, s.v = c.k.index_select(2, tokens), c.v.index_select(2, tokens)
                if c.ks is not None:
                    s.ks, s.vs = c.ks.index_select(2, tokens), c.vs.index_select(2, tokens)
                s.top_g = torch.where(valid, torch.searchsorted(union, c.top_g.clamp_min(0)), 0).to(torch.int32)
                base = torch.where(tail > 0, torch.searchsorted(union, done) * c.gs, 0).to(torch.int32).expand(1, -1)
                staged = self.assert_close(s, ref, tail_base=base, valid_groups=valid)
                # Production host staging uses Q8 and must exactly match the device cache.
                torch.testing.assert_close(staged, direct, rtol=0, atol=0 if mode == "q8_0" else 1e-6)

    def test_dense_wrapper_is_causal_attention(self):
        for mode in MODES:
            for T, kv_len in ((1, 61), (37, 96), (5, 2048)):
                with self.subTest(mode=mode, T=T, kv_len=kv_len):
                    c = make_case(60 + T, mode, H=4, D=64, T=T, kv_len=kv_len)
                    ref = oracle(c.q, c.k_ref, c.v_ref, None, c.pos, c.scale, c.gs, dense=True)
                    args = (c.q, c.k, c.v, c.ks, c.vs, c.pos, c.scale, c.mode_id)
                    exact = tk.qwen4_dense_quant_attn_fwd(*args, out_dtype=torch.float32)
                    self.assertLess((exact.double() - ref).abs().max().item(), 1e-4)
                    self.assertLess((tk.qwen4_dense_quant_attn_fwd(*args).double() - ref).abs().max().item(), 2e-3)
                    c.top_g = torch.arange(c.n // c.gs, dtype=torch.int32, device=DEV).expand(1, T, -1)
                    self.assertLess((run_sparse(c, out_dtype=torch.float32) - exact).abs().max().item(), 1e-5)

    def test_cuda_graph_replay_with_changed_positions(self):
        """Capture once, then move the queries, selections and positions in place before each replay."""
        for mode in MODES:
            for T in (1, 4):
                for kv_len, budget, dims in ((96, 16, dict(H=4, D=64)), (4096, 2048, dict(H=16, D=256))):
                    with self.subTest(mode=mode, T=T, kv_len=kv_len):
                        c = make_case(70 + T, mode, T=T, kv_len=kv_len, budget=budget, **dims)
                        c.q = c.q.contiguous()
                        run_sparse(c)  # compile outside the capture
                        torch.cuda.synchronize()
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            out = run_sparse(c)
                        gen = torch.Generator().manual_seed(kv_len + T)
                        for first in (kv_len - T, kv_len - T - 1, kv_len - T - 2, kv_len - T - 3, 2 * c.gs, 0):
                            pos = torch.arange(first, first + T, dtype=torch.int32)
                            c.pos.copy_(pos)
                            c.q.copy_((torch.randn(tuple(c.q.shape), generator=gen) * 2.0).to(torch.bfloat16))
                            c.top_g.copy_(select_groups(gen, 1, pos, c.n // c.gs, budget, c.gs))
                            graph.replay()
                            ref = oracle(c.q, c.k_ref, c.v_ref, c.top_g, c.pos, c.scale, c.gs)
                            self.assertLess((out.double() - ref).abs().max().item(), 2e-3, f"first={first}")
                            self.assertTrue(torch.equal(out, run_sparse(c)), f"first={first}")

    def test_cuda_graph_replay_of_dense_wrapper(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                c = make_case(80, mode, H=4, D=64, T=4, kv_len=2048)
                c.q = c.q.contiguous()
                args = (c.q, c.k, c.v, c.ks, c.vs, c.pos, c.scale, c.mode_id)
                tk.qwen4_dense_quant_attn_fwd(*args)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = tk.qwen4_dense_quant_attn_fwd(*args)
                for first in (2044, 0, 29, 1000):
                    c.pos.copy_(torch.arange(first, first + 4, dtype=torch.int32))
                    graph.replay()
                    ref = oracle(c.q, c.k_ref, c.v_ref, None, c.pos, c.scale, c.gs, dense=True)
                    self.assertLess((out.double() - ref).abs().max().item(), 2e-3, f"first={first}")


@NEEDS_GPU
class DeltaNetPrefillTests(unittest.TestCase):
    def assert_matches_loop(self, case):
        q, k, v, beta, decay, S = case
        want, want_S = delta_rule_loop(q, k, v, beta, decay, S.clone())
        got_S = S.clone()
        got = tk.fused_qwen4_deltanet_prefill(q, k, v, beta, decay, got_S)
        self.assertEqual(got.dtype, torch.float32)
        self.assertLess((got - want).abs().max().item(), 1e-4)
        self.assertLess((got_S - want_S).abs().max().item(), 1e-4)

    def test_matches_python_loop_at_model_shape(self):
        for T in (13, 64, 512):
            with self.subTest(T=T):
                self.assert_matches_loop(delta_rule_case(T, T=T))

    def test_other_shapes_and_batches(self):
        shapes = (
            dict(B=2, T=5, n_kh=2, n_vh=6, d_k=24, d_v=40), dict(B=3, T=2, n_kh=4, n_vh=4, d_k=32, d_v=32),
            dict(B=1, T=33, n_kh=1, n_vh=2, d_k=8, d_v=16), dict(B=1, T=7, n_kh=2, n_vh=4, d_k=256, d_v=64),
        )
        for seed, dims in enumerate(shapes):
            with self.subTest(**dims):
                self.assert_matches_loop(delta_rule_case(100 + seed, **dims))

    def test_state_carries_across_chunks(self):
        q, k, v, beta, decay, S = delta_rule_case(5, T=64)
        whole_S, split_S = S.clone(), S.clone()
        whole = tk.fused_qwen4_deltanet_prefill(q, k, v, beta, decay, whole_S)
        parts = [
            tk.fused_qwen4_deltanet_prefill(q[:, part], k[:, part], v[:, part], beta[:, part], decay[:, part], split_S)
            for part in (slice(0, 13), slice(13, 64))
        ]
        self.assertTrue(torch.equal(torch.cat(parts, dim=1), whole))
        self.assertTrue(torch.equal(split_S, whole_S))


@NEEDS_GPU
@unittest.skipUnless(FIXTURE.exists(), "needs the mini Qwen4 fixture from tests/test_qwen4_runtime.py")
class Qwen4ModelGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("_qwen4_fixture", FIXTURE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls._tmp = tempfile.TemporaryDirectory()
        cls.packed = module._make_mini_qwen4_fixture(Path(cls._tmp.name))[0]

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def model(self, kv_mode, budget):
        from runtime_cuda.qwen4 import Qwen4CUDAModel

        model = Qwen4CUDAModel(self.packed, device=DEV, kv_mode=kv_mode)
        self.addCleanup(model.close)
        model.config.indexer_budget = budget
        return model

    def assert_same_direction(self, got, want, floor):
        got, want = got.float().flatten(), want.float().flatten()
        self.assertTrue(bool(torch.isfinite(got).all()))
        self.assertGreater(torch.nn.functional.cosine_similarity(got, want, dim=0).item(), floor)

    def test_prefill_recurrence_kernel_matches_python_loop_in_the_model(self):
        import runtime_cuda.qwen4.model as qwen4_model

        model = self.model("bf16", 16)
        ids = torch.randint(0, 200, (1, 77), generator=torch.Generator().manual_seed(3))

        def prefill():
            cache = model.make_cache(max_seq=128)
            logits, hidden = model.prefill(ids, cache, chunk=29)
            return logits, hidden, [cache.gdn_rec[li].clone() for li in sorted(cache.gdn_rec)]

        with patch.object(qwen4_model, "fused_qwen4_deltanet_prefill", wraps=tk.fused_qwen4_deltanet_prefill) as fused:
            logits, hidden, states = prefill()
        linear_layers = len(states)
        self.assertEqual(fused.call_count, 3 * linear_layers)  # chunks of 29, 29 and 19 tokens
        with patch.object(qwen4_model, "HAS_TRITON", False):
            want_logits, want_hidden, want_states = prefill()
        self.assert_same_direction(logits, want_logits, 0.9999)
        self.assert_same_direction(hidden, want_hidden, 0.9999)
        for got, want in zip(states, want_states):
            self.assert_same_direction(got, want, 0.999)

    def test_host_q8_matches_q8_0_at_4096_tokens(self):
        length, budget = 4096, 2048
        ids = torch.randint(0, 200, (1, length + 8), generator=torch.Generator().manual_seed(4))

        def run(kv_mode):
            model = self.model(kv_mode, budget)
            cache = model.make_cache(max_seq=length + 64)
            outputs = [model.prefill(ids[:, :length], cache, chunk=512)[0]]
            for step in range(4):  # single-token decode past the budget
                token = ids[:, length + step:length + step + 1]
                outputs.append(model.forward(token, cache=cache, use_cuda_graph=False))
            outputs.append(model.forward(ids[:, length + 4:length + 8], cache=cache, use_cuda_graph=False))
            self.assertEqual(cache.seen_tokens, length + 8)
            return cache, outputs

        with patch.object(tk, "qsa_sparse_attn_fwd", wraps=tk.qsa_sparse_attn_fwd) as kernel:
            host_cache, host = run("host_q8")
        staged = [call for call in kernel.call_args_list if call.kwargs.get("valid_groups") is not None]
        self.assertGreater(len(staged), 0)
        self.assertLessEqual(host_cache.host_staging.buffer.nbytes, 8 << 20)
        for call in staged:
            self.assertEqual(call.args[1].device.type, "cuda")
        for li, keys in host_cache.k_cache.items():
            self.assertEqual(keys.device.type, "cpu", li)
            self.assertEqual(keys.dtype, torch.int8, li)
            self.assertTrue(keys.is_pinned(), li)
            self.assertEqual(host_cache.qsa_k_cmp[li].device.type, "cuda", li)
            self.assertEqual(host_cache.qsa_k_raw[li].shape[1], 8)
            self.assertTrue(host_cache.v_cache[li].is_pinned())
            self.assertTrue(host_cache.k_scale[li].is_pinned())
            self.assertTrue(host_cache.v_scale[li].is_pinned())

        gpu_cache, gpu = run("q8_0")
        self.assertEqual(next(iter(gpu_cache.k_cache.values())).device.type, "cuda")
        for step, (got, want) in enumerate(zip(host, gpu)):
            self.assertTrue(torch.equal(got, want), f"output {step} differs between host_q8 and q8_0")
        _, exact = run("bf16")
        for got, want in zip(host, exact):
            self.assert_same_direction(got, want, 0.999)


if __name__ == "__main__":
    unittest.main()
