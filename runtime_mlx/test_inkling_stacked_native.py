"""The native plan must agree with the original MLX computation at every tree node."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from .inkling.fast_kernels import make_tree_spec
from .inkling.stacked import StackedPromptCache, load_inkling_stacked, stream_stacked
from .inkling.stacked import native_m4 as native


def _model():
    return SimpleNamespace(
        active_memory_preset="all", _fast=True, store=SimpleNamespace(resident=True),
        cfg=SimpleNamespace(global_kv_mode="fp16"), split=None, l18_memory=None,
        layers=[SimpleNamespace(user_loras=())], _native_error=None, _native=None, lm_head=None,
    )


def test_unsupported_modes_do_not_load_metal(monkeypatch):
    cache = SimpleNamespace(seq_len=20, _spec_recording=False)
    monkeypatch.setattr(native, "_library", lambda: pytest.fail("unexpected native initialization"))
    monkeypatch.setenv("LAMQ_DISABLE_NATIVE_M4", "1")
    assert native.get_runner(_model(), cache, 1) is None
    monkeypatch.delenv("LAMQ_DISABLE_NATIVE_M4")
    for mode in ("k2v1", "k2v1_disk", "q8"):
        m = _model()
        m.cfg.global_kv_mode = mode
        assert native.get_runner(m, cache, 1) is None
    m = _model()
    m.store.resident = False
    assert native.get_runner(m, cache, 1) is None
    m = _model()
    m.layers[0].user_loras = {"o_lin": [object()]}
    assert native.get_runner(m, cache, 8) is None
    assert native.get_runner(_model(), cache, 17) is None
    monkeypatch.setattr(native.platform, "mac_ver", lambda: ("26.0",))
    monkeypatch.setattr(native.mx, "device_info", lambda: {"memory_size": 23 * 2**30})
    assert native.get_runner(_model(), cache, 1) is None


def test_failed_build_falls_back_once(monkeypatch):
    attempts = []

    def fail():
        attempts.append(True)
        raise OSError("compiler unavailable")

    monkeypatch.delenv("LAMQ_DISABLE_NATIVE_M4", raising=False)
    monkeypatch.delenv("LAMQ_FUSED_SDPA", raising=False)
    monkeypatch.setattr(native, "_supported", lambda m: True)
    monkeypatch.setattr(native, "_library", fail)
    m = _model()
    cache = SimpleNamespace(seq_len=20, _spec_recording=False)
    for _ in range(2):
        assert native.get_runner(m, cache, 1) is None
    assert attempts == [True]
    assert "compiler unavailable" in m._native_error


@pytest.fixture(scope="module")
def release():
    bundle = os.environ.get("LAMQ_STACKED_BUNDLE")
    if not bundle or os.getenv("LAMQ_DISABLE_NATIVE_M4") == "1":
        pytest.skip("enable native Metal 4 and set LAMQ_STACKED_BUNDLE for release parity")
    m, _ = load_inkling_stacked(bundle, memory_preset="all")
    with m:
        if not native._supported(m):
            pytest.skip("requires the resident Inkling-2-Mini geometry and Metal 4")
        yield m
        runner = m._native
    assert runner is not None and runner._handle is None


def _check_state(cache, reference):
    assert cache.seq_len == reference.seq_len
    assert cache.kv_len == reference.kv_len
    assert cache.kv_start == reference.kv_start
    for i, n in enumerate(cache.kv_len):
        np.testing.assert_array_equal(np.asarray(cache.kv_f16[i])[:, :, :n],
                                      np.asarray(reference.kv_f16[i])[:, :, :n])
        for a, b in zip(cache.conv_states[i], reference.conv_states[i], strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("width", [1, 2, 3, 8, 16])
def test_native_logits_taps_and_branch_commit(release, width):
    m = release
    cache = m.make_cache()
    prompt = m.manifest["parity_check"]["prompt_ids"]
    if width == 16:
        prompt = (prompt * (257 // len(prompt) + 1))[:257]
    token = mx.argmax(m.prefill(prompt, cache)).item()
    reference = cache.clone()
    taps = tuple(range(49))
    tokens = [token, *range(1, width)]
    spec = make_tree_spec((-1, *((i-1)//2 for i in range(1, width))))
    reference.begin_spec_verify()
    logits, _, states = m.forward_all_logits(tokens, cache=reference, tap_visits=taps, tree_spec=spec)
    mx.eval(logits, states)
    runner = native.get_runner(m, cache, width)
    assert runner is not None, m._native_error
    got, hidden = runner.step(tokens, cache, spec, taps, greedy=False, defer=True)
    path = spec["paths"][-1]
    runner.accept(path)
    reference.commit_tree_verify(path, width)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(logits[0]))
    np.testing.assert_array_equal(np.asarray(hidden), np.asarray(states))
    # Snapshot before another forward must drain the sampled commit.
    snapshot = cache.clone()
    assert snapshot._native is cache._native is None
    _check_state(snapshot, reference)
    cache.close()
    snapshot.close()
    reference.close()


def test_native_disable_and_cache_switch(release, monkeypatch):
    m = release
    cache = m.make_cache()
    token = int(mx.argmax(m.prefill(m.manifest["parity_check"]["prompt_ids"], cache)))
    other = cache.clone()
    expected = cache.clone()
    first = m.decode_step(token, cache)
    runner = m._native
    assert cache._native is runner is not None
    second = m.decode_step(token, other)
    assert cache._native is None and other._native is runner
    monkeypatch.setenv("LAMQ_DISABLE_NATIVE_M4", "1")
    reference = m.decode_step(token, expected)
    np.testing.assert_array_equal(np.asarray(first), np.asarray(reference))
    np.testing.assert_array_equal(np.asarray(second), np.asarray(reference))
    next_token = int(mx.argmax(reference))
    got = m.decode_step(next_token, other)
    assert other._native is None
    wanted = m.decode_step(next_token, expected)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(wanted))
    _check_state(other, expected)
    for c in (cache, other, expected):
        c.close()


@pytest.mark.parametrize("temp", [0.0, 0.78])
def test_native_turbo_prompt_restore_matches_serial(release, monkeypatch, temp):
    drafter = os.environ.get("LAMQ_STACKED_DRAFTER")
    if not drafter:
        pytest.skip("set LAMQ_STACKED_DRAFTER to exercise EAGLE-2")
    m = release
    prompt = m.manifest["parity_check"]["prompt_ids"]
    settings = {"max_tokens": 20, "seed": 832, "temp": temp, "top_k": 50, "top_p": 0.92, "prefill_chunk": 8}

    def run(**kw):
        return [tok for chunk in stream_stacked(m, prompt, **settings, **kw) for tok in chunk]

    with monkeypatch.context() as off:
        off.setenv("LAMQ_DISABLE_NATIVE_M4", "1")
        baseline = run()
    pc = StackedPromptCache()
    for restore in (False, True):
        stats = {}
        assert run(drafter=drafter, prompt_cache=pc, stats_out=stats) == baseline
        assert bool(stats["prompt_cached_tokens"]) == restore
        assert stats["native_m4_steps"] == stats["rounds"] > 0
    pc.clear()
