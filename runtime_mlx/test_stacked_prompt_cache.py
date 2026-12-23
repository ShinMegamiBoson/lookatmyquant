"""Single-stream stacked prompt snapshots, using the tiny local bundle."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from . import server
from .cli import build_parser
from .inkling.stacked import Inkling2StackedMLX, StackedPromptCache, stream_stacked
from .inkling.stacked.model import StackedCache
from .test_inkling_stacked import tiny as tiny  # noqa: PLC0414 - pytest fixture

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")


@pytest.fixture
def model(tiny):
    with Inkling2StackedMLX(tiny, cache_bytes=150_000) as model:
        yield model


def test_growth_edits_and_retries_match_cold_logits(model):
    prompts = StackedPromptCache(1)
    ids = list(range(20))
    edited = [30, *ids[1:]]
    for tokens, expected in [
        (ids[:5], 0), (ids[:7], 4), (ids[:8], 4), (ids[:9], 4),
        (ids[:13], 8), (ids[:13], 12), (ids[:12] + [31], 12),
        (ids[:3], 0), (ids[:13], 12), (ids[:12], 0), (ids[:11], 8),
        (edited[:13], 0), (edited[:16], 12), (ids[:13], 0),
    ]:
        before = model.embed.lookups
        logits, cache, reused = prompts.prefill(model, tokens, prefill_chunk=4)
        assert type(cache) is StackedCache and cache.seq_len == len(tokens)
        assert reused == expected and model.embed.lookups - before == len(tokens) - reused
        assert len(prompts) == 1
        with closing(cache), closing(model.make_cache()) as cold:
            reference = model.prefill(tokens, cold, prefill_chunk=4)
            np.testing.assert_array_equal(np.asarray(logits), np.asarray(reference))
            token = int(mx.argmax(reference))
            np.testing.assert_array_equal(
                np.asarray(model.decode_step(token, cache)), np.asarray(model.decode_step(token, cold))
            )


def test_default_chunk_planning(model, monkeypatch):
    calls = []

    def record(ids, cache, *, skip_logits, **kwargs):
        calls.append((cache.seq_len, len(ids), skip_logits))
        cache.seq_len += len(ids)
        return (mx.zeros((1, 1, 1)),)

    monkeypatch.setattr(model, "_forward_core", record)
    cache = StackedPromptCache()
    for n, expected in [
        (512, [(0, 512, False)]),
        (1024, [(0, 512, True), (512, 512, False)]),
        (1025, [(512, 512, True), (1024, 1, False)]),
        (1030, [(1024, 6, False)]),
    ]:
        calls.clear()
        _, live, reused = cache.prefill(model, [1] * n, prefill_chunk=-1)
        live.close()
        assert calls == expected and reused == expected[0][0]


def test_slots_invalidation_and_abort(model, tiny):
    cache = StackedPromptCache(2)

    def first(token, *, m=model, chunk=2, entries=cache):
        stats = {}
        stream = stream_stacked(m, [token] * 5, max_tokens=3, prompt_cache=entries,
                                prefill_chunk=chunk, stats_out=stats)
        with closing(stream):
            next(stream)
        assert stats["tokens"] == 1
        return stats["prompt_cached_tokens"]

    assert [first(i) for i in (1, 2, 1, 3, 1, 2)] == [0, 0, 4, 0, 4, 0]
    assert len(cache) == 2
    assert first(2, chunk=4) == 0
    model.set_gate("base_only")
    assert first(2, chunk=4) == 0
    assert first(2, chunk=4) == 4
    with Inkling2StackedMLX(tiny, gate_kind="base_only", cache_bytes=150_000) as other:
        assert first(2, m=other, chunk=4) == 0
    cache.clear()
    assert len(cache) == 0
    disabled = StackedPromptCache(0)
    assert first(1, entries=disabled) == first(1, entries=disabled) == len(disabled) == 0


def test_failed_extension_cannot_reuse_partial_state(model, monkeypatch):
    cache = StackedPromptCache(1)
    ids = list(range(9))
    _, live, _ = cache.prefill(model, ids[:5], prefill_chunk=4)
    live.close()
    forward = model._forward_core

    def fail_after_write(tokens, live, **kwargs):
        forward(tokens, live, **kwargs)
        raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(model, "_forward_core", fail_after_write)
        with pytest.raises(RuntimeError, match="interrupted"):
            cache.prefill(model, ids, prefill_chunk=4)
    assert len(cache) == 0
    logits, live, reused = cache.prefill(model, ids, prefill_chunk=4)
    with closing(live), closing(model.make_cache()) as cold:
        assert reused == 0
        np.testing.assert_array_equal(np.asarray(logits), np.asarray(model.prefill(ids, cold, prefill_chunk=4)))


def test_working_set_limit_skips_snapshot(model, monkeypatch):
    cache = StackedPromptCache(2)
    monkeypatch.setattr(mx, "device_info", lambda: {"max_recommended_working_set_size": 1})
    for _ in range(2):
        _, live, reused = cache.prefill(model, [1, 2, 3], prefill_chunk=2)
        live.close()
        assert len(cache) == reused == 0


def _args(tiny, *flags):
    return build_parser().parse_args(["serve", str(tiny), "--prompt-cache", "2", *flags])


def test_server_usage_opt_out_and_concurrent_requests(tiny, monkeypatch):
    monkeypatch.delenv("LAMQ_API_KEY", raising=False)
    args = _args(tiny, "--prefill-chunk", "3", "--max-tokens", "1", "--global-kv", "auto",
                 "--cache-mb", "0", "--automaton-profile", "stock")
    with closing(server.Engine(args)) as engine:
        assert engine.scheduler is None and engine.max_concurrent == 1
        assert engine.prompt_cache.max_entries == 2

        def run(text, enabled=True):
            job = engine.prepare({"messages": [{"role": "user", "content": text}], "cache_prompt": enabled})
            usage, _ = engine.run(job, lambda *args: None, lambda: False)
            assert usage["prompt_tokens"] == len(job["ids"])
            return usage["prompt_tokens_details"]["cached_tokens"]

        assert run("1 2 3 4", False) == 0 and len(engine.prompt_cache) == 0
        assert run("1 2 3 4") == 0
        assert run("1 2 3 4 5 6 7", False) == 0
        assert run("1 2 3 4 5 6 7") == 3
        with ThreadPoolExecutor(max_workers=2) as clients:
            assert list(clients.map(run, ["1 2 3 4 5 6 8", "1 2 3 4 5 6 9"])) == [6, 6]
    assert len(engine.prompt_cache) == 0


@pytest.mark.parametrize("flags", [
    ("--prompt-cache", "0"), ("--no-prefix-cache",), ("--host", "0.0.0.0"), (),
])
def test_server_disables_shared_snapshots(tiny, flags, monkeypatch):
    monkeypatch.delenv("LAMQ_API_KEY", raising=False)
    if not flags:
        monkeypatch.setenv("LAMQ_API_KEY", "test")
    assert server._stacked_prompt_cache(_args(tiny, *flags)) is None


@pytest.mark.parametrize("flag,value", [
    ("--global-kv", "k2v1"), ("--global-kv", "k2v1_disk"), ("--prompt-cache-dir", "unused"),
    ("--prompt-cache-gb", "20"), ("--automaton-profile", "auto"),
])
def test_unsupported_options_fail_explicitly(tiny, monkeypatch, flag, value):
    monkeypatch.delenv("LAMQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match=flag):
        server.Engine(_args(tiny, flag, value))


def test_cuda_keeps_its_own_cache_options(tiny, monkeypatch):
    from runtime_cuda import server as cuda_server

    monkeypatch.delenv("LAMQ_API_KEY", raising=False)
    args = _args(tiny, "--device", "cuda", "--prompt-cache-dir", "unused", "--prompt-cache-gb", "1")

    def check(received):
        assert received.prompt_cache == 2 and received.prompt_cache_dir == "unused"
        assert received.prompt_cache_gb == 1
        raise RuntimeError("reached CUDA")

    monkeypatch.setattr(cuda_server, "Engine", check)
    with pytest.raises(RuntimeError, match="reached CUDA"):
        server.serve(args)


def test_draft_snapshots_follow_exact_prefix_and_drafter_identity(model):
    class TapHistory:
        target_layer_ids = (0, model.cfg.total_visits)

        def reset(self):
            self.ctx_k = []
            self.ctx_v = []

        def push_context(self, taps, start):
            assert start == sum(len(x) for x in self.ctx_k)
            self.f_rnn = taps[-1]
            self.ctx_k.append(taps)

        def context_state(self):
            return list(self.ctx_k)

        def restore_context(self, state):
            self.ctx_k = list(state)
            self.ctx_v = []

    entries = StackedPromptCache()
    a, b = TapHistory(), TapHistory()
    for drafter, expected in [(a, 0), (a, 8), (a, 8), (b, 0), (None, 0)]:
        _, cache, reused = entries.prefill(model, list(range(10)), prefill_chunk=4, drafter=drafter)
        with closing(cache):
            assert reused == expected
            if drafter is not None:
                assert [len(t) for t in drafter.ctx_k] == [4, 4, 2]
                assert len(entries._entries[0]["drafter"]) == 2
