"""Offline checks for Nano expert streaming and four-token verification."""

import json
import sys
from contextlib import ExitStack, closing
from unittest.mock import Mock

import numpy as np
import pytest
import test_mistral5_runtime as fixtures

from runtime_mlx.mistral5 import MENUS, TIER2

mx = pytest.importorskip("mlx.core")
from runtime_mlx.mistral5 import metal_kernels as metal
from runtime_mlx.mistral5 import model

text_pack, tiny = fixtures.text_pack, fixtures.tiny


@pytest.fixture
def bundle(tiny):
    # The shared fixture normally enters sparse attention after five tokens.
    # Keep the decode test inside the compiled window through a K/V resize.
    path = tiny / "params.json"
    params = json.loads(path.read_bytes())
    params["dsa"]["topk"] = 128
    path.write_text(json.dumps(params))
    path = tiny / "manifest.json"
    data = json.loads(path.read_bytes())
    data["presets"].pop("24gb_mac", None)
    path.write_text(json.dumps(data))
    return tiny


@pytest.mark.parametrize(
    "options, budget",
    [
        (["--preset", "24gb_mac"], 11_500_000_000),
        (["--cache-gb", "7.123456789"], 7_123_456_789),
        (["--preset", "16gb", "--cache-gb", "9.25"], 9_250_000_000),
        (["--cache-gb", "0"], 0),
    ],
)
def test_legacy_manifest_and_session_budget(bundle, options, budget):
    from runtime_mlx.cli import build_parser
    from runtime_mlx.mistral5.session import NanoSession

    args = build_parser().parse_args(["run", str(bundle), *options])
    with closing(NanoSession(bundle, args)) as session:
        assert session.model.cache.capacity == budget
        assert session.model.cache.slab.nbytes <= session.model.meta["expert_bytes"]


@pytest.mark.parametrize("gb", [-0.1, float("nan"), float("inf")])
def test_invalid_budget(bundle, gb):
    with pytest.raises(ValueError, match="cache_gb"):
        model.load_tier(bundle, cache_gb=gb)


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin file caching")
@pytest.mark.parametrize(
    "options, expected",
    [
        ({}, False),
        ({"preset": "16gb"}, True),
        ({"cache_gb": 0}, True),
        ({"preset": "24gb_mac", "nocache": False}, False),
        ({"nocache": True}, True),
    ],
)
def test_nocache_fd_default(bundle, monkeypatch, options, expected):
    calls = Mock(wraps=model.fcntl.fcntl)
    monkeypatch.setattr(model.fcntl, "fcntl", calls)
    with model.load_tier(bundle, **options) as runtime:
        handles = set(runtime.target.bank.fds.values())
        modified = {
            fd
            for (fd, flag, value), _ in calls.call_args_list
            if flag == model.fcntl.F_NOCACHE and value == 1
        }
        assert runtime.fd not in modified
        assert bool(modified) == expected
        if expected:
            assert handles <= modified


def test_mixed_rates_recycle_one_slab(tmp_path, monkeypatch):
    sizes = (32, 36, 40, 44, 48)
    with ExitStack() as stack:
        arena = model._Arena(stack, 2048, None)
        arena.reserve(sizes, 100)
        files = []
        for layer, size in enumerate(sizes):
            path = tmp_path / str(layer)
            rows = np.arange(1, 101, dtype=np.uint32) + layer * 100
            path.write_bytes(rows.repeat(size // 4).tobytes())
            files.append(stack.enter_context(path.open("rb")).fileno())
        slab = arena.slab

        def forbidden(*args, **kwargs):
            pytest.fail("decode allocated or evaluated a Metal slot")

        for name in ("empty", "zeros", "array", "eval"):
            monkeypatch.setattr(mx, name, forbidden)
        for turn in range(20):
            layer = turn % len(sizes)
            for start in range(0, 90, 10):
                active, jobs = arena.prefetch(
                    layer, files[layer], sizes[layer], range(start, start + 10)
                )
                if jobs:
                    arena.join()
                assert arena.slab is slab
                assert arena.used == sum(buf.nbytes for buf in arena.hot.values())
                assert arena.used <= arena.capacity
                assert (
                    set(arena.hot) == set(arena.offsets) == set(arena.owners.values())
                )
                for e, data in active.items():
                    assert np.shares_memory(data, arena.host)
                    assert (data == 1 + e + 100 * layer).all()
                for (i, e), data in arena.hot.items():
                    assert (data == 1 + e + 100 * i).all()
        assert arena.moves


def test_hit_then_failed_fill_retries_without_stale_slots(tmp_path):
    path = tmp_path / "records"
    path.write_bytes(np.arange(1, 4, dtype=np.uint32).tobytes())
    with ExitStack() as stack:
        fd = stack.enter_context(path.open("rb")).fileno()
        arena = model._Arena(stack, 12, None)
        arena.prefetch(0, fd, 4, [0, 1, 2])
        arena.join()
        arena.prefetch(0, fd, 4, [1, 3, 1])
        with pytest.raises(EOFError):
            arena.join()
        assert not arena.jobs and not arena.staged
        assert (0, 3) not in arena.hot
        assert set(arena.hot) == set(arena.offsets)
        path.write_bytes(np.arange(1, 5, dtype=np.uint32).tobytes())
        active, _ = arena.prefetch(0, fd, 4, [2, 3, 1])
        arena.join()
        assert [active[e].item() for e in (2, 3, 1)] == [3, 4, 2]
        assert list(arena.hot) == [(0, 2), (0, 3), (0, 1)]


def test_all_hits_skip_barriers(bundle, monkeypatch):
    with model.load_tier(bundle, preset="24gb_mac") as runtime:
        _, state = runtime.prefill([1, 2, 3, 4])
        arena = runtime.cache
        bank = runtime.target.bank
        arena.prefetch(1, bank.fds[1], bank.sizes[1], [0, 1, 2])
        arena.join()
        fence = Mock(side_effect=AssertionError("unexpected synchronization"))
        monkeypatch.setattr(arena, "join", fence)
        monkeypatch.setattr(mx, "async_eval", fence)
        monkeypatch.setattr(arena.pool, "submit", fence)
        mx.eval(runtime.decode([5], state))
        assert runtime.target.graphs
        fence.assert_not_called()


def test_streaming_miss_overlaps_mixer_before_join(bundle, monkeypatch):
    with model.load_tier(bundle, cache_gb=0) as runtime:
        _, state = runtime.prefill([1, 2, 3, 4])
        arena = runtime.cache
        events = []

        def trace(obj, name):
            original = getattr(obj, name)

            def call(*args, **kwargs):
                events.append(name)
                return original(*args, **kwargs)

            monkeypatch.setattr(obj, name, call)

        trace(arena.pool, "submit")
        trace(runtime.target, "_mixer")
        trace(mx, "async_eval")
        trace(arena, "join")
        trace(metal, "moe")
        mx.eval(runtime.decode([5], state))
        # The fixture has a dense mixer followed by one routed layer.
        assert events == [
            "_mixer",
            "submit",
            "submit",
            "_mixer",
            "async_eval",
            "join",
            "moe",
        ]
        assert not arena.hot and arena.used == 0


@pytest.mark.parametrize("length", [1, 2, 3, 4])
def test_compiled_draft_matches_eager_with_dynamic_cursor(bundle, length):
    with model.load_tier(bundle, mtp=bundle / "mtp_rtr2") as runtime:
        draft = runtime.mtp
        _, _, state, _ = runtime.prefill_prompt([1, 2, 3, 4])
        eager = state.snapshot()
        for start in (5, 19):
            x = runtime.embed([list(range(start, start + length))])
            h = runtime.embed([list(range(start + 5, start + 5 + length))])
            actual = draft.draft_step(x, h, state)
            expected = draft._draft(x, h, eager)
            assert "draft" in draft.graphs
            assert state.position == eager.position
            assert mx.array_equal(actual, expected).item()
            for k, v in state.cache.items():
                assert mx.array_equal(v, eager.cache[k]).item(), k


@pytest.mark.parametrize("rate", MENUS[TIER2])
def test_grouped_moe_exact_for_banks_offsets_and_lists(rate):
    # Use the shipped dimensions to exercise both the register rotation
    # in the first projection and the long reduction in the second.
    d, inter = 768, 4096
    size = metal.expert_bytes(d, inter, rate)
    rng = np.random.default_rng(87)
    buf = rng.integers(0, 256, size=(28, size), dtype=np.uint8)
    half = buf.view(np.float16)
    first = metal._matrix_bytes(rate, inter, d) // 2
    half[:, first - inter : first] = 0.05
    half[:, -d:] = 0.05
    bank = mx.array(buf.view(np.uint32))
    records = dict(enumerate(bank))
    x = mx.array(rng.normal(size=(1, 4, d)), mx.bfloat16)
    routes = [[0, *range(j, j + 9)] for j in (1, 1, 10, 19)]
    ids = mx.array([routes], mx.uint32)
    table = mx.linspace(-1, 1, 4096).astype(mx.float16)
    pairs = metal.paired_table(rate, table)

    def run(x, weights, ids, **options):
        return metal.moe(x, weights, ids, rate, table, inter, pairs=pairs, **options)

    ref = mx.concatenate(
        [run(x[:, j : j + 1], bank, ids[:, j : j + 1]) for j in range(4)], axis=1
    )
    assert mx.isfinite(ref).all().item() and mx.any(ref != 0).item()
    for length in (2, 3, 4):
        z, idx = x[:, :length], ids[:, :length]
        offsets = idx.astype(mx.uint64) * (size // 4)
        for out in (
            run(z, bank, idx),
            run(z, records, idx),
            run(z, bank, offsets, offsets=True),
        ):
            assert mx.array_equal(out, ref[:, :length]).item()


@pytest.mark.parametrize("preset", ["all", "24gb_mac", "16gb"])
def test_mtp_matches_greedy_across_cache_growth(bundle, preset, monkeypatch):
    # This test inspects the MLX graph cache, including the resident reference.
    monkeypatch.setenv("LAMQ_DISABLE_NATIVE_M4", "1")
    prompt = [1, 7, 17]
    with model.load_tier(bundle) as resident:
        baseline = list(resident.generate(prompt, max_tokens=70))
    with model.load_tier(bundle, preset=preset, mtp=bundle / "mtp_rtr2") as runtime:
        assert list(runtime.generate(prompt, max_tokens=70)) == baseline
        assert runtime.stats.blocks and runtime.mtp.graphs
        assert runtime.target.graphs
