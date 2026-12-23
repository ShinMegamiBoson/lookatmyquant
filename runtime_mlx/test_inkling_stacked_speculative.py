"""Verify tree arithmetic, cache rollback and sampling independently of a release bundle."""

import os
from contextlib import closing
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from .inkling.fast_kernels import (
    build_fast_luts,
    gqa_relpos_sinks_sdpa_fast,
    make_tree_spec,
)
from .inkling.stacked import stream_stacked
from .inkling.stacked.rtr0p5_metal import route_top8
from .inkling.stacked.stacked_components import (
    StackedConditionalStore,
    StackedTwoStageLMHead,
)
from .test_inkling_stacked import _write_head
from .test_inkling_stacked import experts as experts  # noqa: PLC0414 - pytest fixture
from .test_inkling_stacked import luts as luts  # noqa: PLC0414 - pytest fixture
from .test_inkling_stacked import rng as rng  # noqa: PLC0414 - pytest fixture

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")


@pytest.mark.parametrize("length,sliding", [(43, False), (280, False), (1091, True), (2048, False)])
def test_tree_attention_is_bitwise_serial(length, sliding, rng):
    spec = make_tree_spec((-1, 0, 0, 1, 2, 2, 4))
    n = spec["T"]

    def rand(*shape, dtype=mx.float32):
        return mx.array(rng.standard_normal(shape, dtype=np.float32) / 4, dtype)

    q = rand(n, 24, 128)
    rel = rand(n, 24, 16)
    proj = rand(1024, 16, dtype=mx.float16)
    x = rand(n, 2304)
    sink = rand(24, 2304, dtype=mx.float16)
    kv = rand(2, 8, length + n, 128, dtype=mx.float16)
    actual = gqa_relpos_sinks_sdpa_fast(
        q, kv, rel, proj, x, sink, n, length + n, 0, length, length + n, sliding,
        tree_depth=spec["depth_mx"], tree_mask=spec["mask_mx"], match_decode=True,
    )
    for i, path in enumerate(spec["paths"]):
        end = length + len(path)
        retained = mx.concatenate([kv[:, :, :length], kv[:, :, length + mx.array(path)]], axis=2)
        expected = gqa_relpos_sinks_sdpa_fast(
            q[i], retained, rel[i], proj, x[i], sink, 1, end, 0, end - 1, end, sliding,
        )
        np.testing.assert_array_equal(np.asarray(actual[i]), np.asarray(expected[0]))


def test_indexed_head_preserves_lazy_outputs_and_tiled_dots(tmp_path, rng, luts):
    info, _ = _write_head(tmp_path, rng, 128, 2304, 37)
    tables = build_fast_luts(luts)
    with (
        closing(StackedTwoStageLMHead(tmp_path, info, luts, fast_luts=tables, resident=True)) as fast,
        closing(StackedTwoStageLMHead(tmp_path, info, luts, fast_luts=tables, cache_bytes=0)) as reference,
    ):
        x = mx.array(rng.standard_normal((5, 2304), dtype=np.float32))
        first, second = fast(x), fast(x[::-1])
        serial = mx.concatenate([reference(x[j:j + 1]) for j in range(len(x))])
        np.testing.assert_array_equal(np.asarray(first), np.asarray(serial))
        np.testing.assert_array_equal(np.asarray(second), np.asarray(serial)[::-1])
        assert not fast.pread_bytes
        ids = np.array([9, 6, 11, 4, 127, 11, 291, -1], dtype=np.int32)
        score = fast.draft_scorer(ids)
        assert score is fast.draft_scorer(ids)
        a = score(x[:2], 3)
        b = reference.draft_scorer(ids)(x[:2], 3)
        for actual, expected in zip(a, b, strict=True):
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
        assert set(np.asarray(a[0]).ravel()) <= {4, 6, 9, 11, 127}


def test_paired_tree_router_matches_two_independent_layers(rng):
    a, b = [mx.array(rng.normal(size=(3, 128)), mx.float32) for _ in range(2)]
    ca, cb = [mx.array(rng.normal(size=128), mx.float32) for _ in range(2)]
    params = mx.array([1.0, 1.0, 0.9, 1.0, 1.0, 0.0])
    paired = route_top8(a, ca, params, lookahead=(b, cb))
    for i, single in enumerate((route_top8(a, ca, params), route_top8(b, cb, params))):
        for combined, expected in zip(paired, single, strict=True):
            np.testing.assert_array_equal(np.asarray(combined)[3 * i:3 * i + 3], np.asarray(expected))


def test_demand_and_prediction_overlap_without_double_reserving(experts, monkeypatch):
    root, cfg, _, info, _, _ = experts
    monkeypatch.setenv("LAMQ_STACKED_READERS", "4")
    with closing(StackedConditionalStore(root, info, cfg, 0, 0, prefetch=True)) as store:
        demand = Event()
        prediction = Event()
        read = store._read_stripe

        def blocked(tasks):
            if tasks[0][0] == store.fds[0, 0]:
                demand.set()
                assert prediction.wait(3)
            else:
                assert demand.wait(3)
                prediction.set()
            return read(tasks)

        monkeypatch.setattr(store, "_read_stripe", blocked)
        store._stream_descriptors(0, [2], [False], 1, (1, [3, 3], [False, False]))
        assert store._pending is not None and prediction.is_set()
        buffer = store._next_descriptors(2)
        # Queue the indexing graph before the read finishes. Its input
        # must see the final promoted slot once we actually evaluate it.
        first_words = store.arena_u32[buffer[0][:, 1]]
        _, _, rows = store._stream_descriptors(1, [3, 3], [False, False], 2, buffer=buffer)
        expected = os.pread(store.fds[0, 1], 4, 3 * store.sizes[0])
        np.testing.assert_array_equal(np.asarray(first_words), np.frombuffer(expected * 2, "<u4"))
        np.testing.assert_array_equal(np.asarray(rows[0]), np.asarray(rows[1]))
        assert (store.prefetch_hits, store.base_disk_reads, store.base_lru_hits) == (1, 2, 1)
        assert store._pending is None


class _Cache:
    seq_len = 0

    def begin_spec_verify(self):
        self.start = self.seq_len

    def commit_tree_verify(self, path, size):
        self.seq_len = self.start + len(path)
        self.path = path

    def close(self):
        self.closed = True


class _Target:
    """Targets have a fixed transition distribution for each input token."""

    _fast = True
    cfg = SimpleNamespace(global_kv_mode="fp16")
    store = SimpleNamespace(resident=True, finish_token=lambda: None)
    drafter = None

    def __init__(self):
        self.weights = mx.eye(9)[mx.array([1, 2, 3, 4, 5, 6, 7, 8, 0])] * 3.0

    def make_cache(self):
        self.cache = _Cache()
        return self.cache

    def prefill(self, prompt, cache, **kwargs):
        cache.seq_len = len(prompt)
        return self.weights[prompt[-1]]

    def decode_step(self, token, cache):
        cache.seq_len += 1
        return self.weights[token]

    def forward_all_logits(self, tokens, *, cache, tap_visits, tree_spec):
        cache.seq_len += len(tokens)
        out = self.weights[mx.array(tokens)][None]
        return (out, cache, mx.array(tokens)[:, None, None]) if tap_visits else (out, cache)


@pytest.mark.parametrize("temp", [0, 0.8])
def test_suffix_copy_keeps_exact_draw_order_and_eos(temp):
    model = _Target()
    prompt = [*range(9)] * 3
    options = {"max_tokens": 40, "seed": 9, "temp": temp, "top_p": 0.97, "top_k": 6}
    baseline = list(stream_stacked(model, prompt, **options))
    chunks = list(stream_stacked(model, prompt, copy_only=True, **options))
    assert [t for group in chunks for t in group] == [t for group in baseline for t in group]
    assert model.cache.closed and model.cache.seq_len == len(prompt) + 39
    if temp == 0:
        assert max(map(len, chunks)) > 1
        stopped = list(stream_stacked(model, prompt, copy_only=True, eos_ids=(3,), **options))
        assert [t for group in stopped for t in group] == [0, 1, 2, 3]


def test_nonprefix_commit_gathers_only_accepted_taps():
    from .inkling.stacked.speculative import StackedSpeculator

    model = _Target()
    model.lm_head = SimpleNamespace(draft_scorer=lambda _: None)
    accepted = []
    drafter = SimpleNamespace(
        target_layer_ids=(0,), shortlist_ids=None,
        push_context=lambda x, pos: accepted.append((x.reshape(-1).tolist(), pos)),
    )
    spec = StackedSpeculator(model, drafter, [7, 8], 4)
    spec.propose = lambda *_: ([0, 6, 1, 2], (-1, 0, 0, 2), False)
    cache = model.make_cache()
    cache.seq_len = 2
    got = spec.step(0, cache, 8, lambda _, choice: choice, set(), True)
    assert got == [1, 2, 3] and accepted == [([0, 1, 2], 2)]
    assert cache.path == [0, 2, 3] and cache.seq_len == 5 and spec.branches == 1


@pytest.mark.parametrize("n", [1152, 2304])
def test_paired_trellis_matches_original_lane_order(rng, luts, n):
    from .inkling.fast_kernels import build_rtr_multitable
    from .inkling.stacked.rtr0p5_metal import (
        _stacked_kernel,
        paired_base_table,
        stacked_moe_matvec,
    )

    rows = 2304
    offsets = (0, rows * n // 16, 0, rows * n // 4)
    x, xr = [mx.array(rng.normal(size=(1, n)), mx.float16) for _ in range(2)]

    def record(offset):
        codes = rng.integers(0, 2**32, offset // 4, dtype=np.uint32)
        scales = rng.uniform(0.05, 0.1, size=rows).astype(np.float16)
        return mx.array(np.concatenate([codes, scales.view(np.uint32)]))

    pin, arena = record(offsets[1]), record(offsets[3])
    desc = mx.array([[0, 0, 1, 0], [0, 0, 0, 0]], mx.uint32)
    base, res = luts["rtr0p5"], build_rtr_multitable(luts["rtr2"], 2, 2)
    expected = _stacked_kernel(n, rows, offsets, 2, 8, 2, 4)(
        inputs=[x, xr, pin, arena, desc, base, res],
        grid=(rows * 4, 2, 1), threadgroup=(128, 1, 1),
        output_shapes=[(2, rows)], output_dtypes=[mx.float32],
    )[0]
    for table in (base, paired_base_table(base)):
        actual = stacked_moe_matvec(x, xr, pin, arena, desc, table, res, rows, offsets, 2)
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


@pytest.mark.parametrize("tokens", [1, 4, 8])
def test_dual_swiglu_keeps_both_rotations(rng, tokens):
    from .inkling.kernels import rht_apply_in
    from .inkling.model import softcapped_swiglu
    from .inkling.stacked.rtr0p5_metal import dual_swiglu_rht

    gu = mx.array(rng.normal(size=(8 * tokens, 2304)), mx.float32)
    signs = [mx.array(rng.choice([-1, 1], 1152), mx.float32) for _ in range(2)]
    got = dual_swiglu_rht(gu, *signs, mx.array([4.0, 0.25, 25.0, 0.04]))
    actual = softcapped_swiglu(gu)
    for y, sign in zip(got, signs, strict=True):
        expected = rht_apply_in(actual, sign)
        np.testing.assert_allclose(np.asarray(y), np.asarray(expected), atol=0.002, rtol=0.002)


@pytest.mark.parametrize("tokens", [1, 8, 64, 128])
def test_rotation_widens_half_inputs_before_vector_load(tokens, rng):
    from .inkling.fast_kernels import rht_in_2304_fast

    x = mx.array(rng.normal(size=(tokens, 2304)), mx.float16)
    signs = mx.array(rng.choice([-1, 1], 2304), mx.float16)
    output = rht_in_2304_fast(x, signs)
    reference = rht_in_2304_fast(x.astype(mx.float32), signs.astype(mx.float32))
    np.testing.assert_array_equal(np.asarray(output), np.asarray(reference))


@pytest.mark.parametrize("preset", ["all", "1.6gb"])
def test_release_drafter_greedy_and_seeded_reuse(preset):
    from .inkling.stacked import StackedPromptCache
    from .runtime import Runtime

    bundle, path = os.getenv("LAMQ_STACKED_BUNDLE"), os.getenv("LAMQ_STACKED_DRAFTER")
    if not bundle or not path:
        pytest.skip("set LAMQ_STACKED_BUNDLE and LAMQ_STACKED_DRAFTER for release speculation")
    rt = Runtime.load(bundle, memory_preset=preset, drafter=path)
    with rt.model as m:
        ids = m.manifest["parity_check"]["prompt_ids"]
        prompts = StackedPromptCache()
        for temp, reused in ((0.0, 0), (0.75, 8)):
            options = {"max_tokens": 16, "temp": temp, "seed": 241, "top_k": 32, "top_p": 0.95, "prefill_chunk": 8}
            reference = [t for group in stream_stacked(m, ids, **options) for t in group]
            stats = {}
            chunks = list(stream_stacked(
                m, ids, drafter=rt.drafter, prompt_cache=prompts, stats_out=stats, **options,
            ))
            assert [t for group in chunks for t in group] == reference
            assert stats["prompt_cached_tokens"] == reused
            assert stats["mode"] == "dspark_eagle2"
            assert rt.drafter.ctx_len == len(ids) + 15
            assert m.store._pending is None
