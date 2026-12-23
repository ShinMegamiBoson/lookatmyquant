"""Native and MLX Nano decoding share weights and immutable cache snapshots."""

import json
import weakref
from unittest.mock import patch

import pytest
import test_mistral5_mixed as mixed_fixtures
import test_mistral5_runtime as fixtures

mx = pytest.importorskip("mlx.core")
from runtime_mlx.mistral5 import PromptCache
from runtime_mlx.mistral5.model import ModelState, load_tier

text_pack, tiny = fixtures.text_pack, fixtures.tiny
mixed = mixed_fixtures.mixed


@pytest.fixture(params=["tiny", "mixed"])
def pack(request):
    path = request.getfixturevalue(request.param)
    params = json.loads((path / "params.json").read_text())
    params["dsa"]["topk"] = 128
    (path / "params.json").write_text(json.dumps(params))
    return path


@pytest.fixture
def native(pack, monkeypatch):
    if mx.__version__ != "0.32.4" or not mx.device_info().get(
        "architecture", ""
    ).startswith("applegpu_g17"):
        pytest.skip("requires Metal 4 on M5 and MLX 0.32.4")
    monkeypatch.delenv("LAMQ_DISABLE_NATIVE_M4", raising=False)
    with load_tier(pack, mtp=pack / "mtp_rtr2") as model:
        yield model


def same(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert mx.array_equal(a, b).item(), mx.max(
        mx.abs(a.astype(mx.float32) - b.astype(mx.float32))
    ).item()


def compare(a, b):
    assert a.position == b.position
    assert a.cache.keys() == b.cache.keys()
    for k, x in a.cache.items():
        y = b.cache[k]
        if x.ndim == 3 and not k.endswith("window"):
            x, y = x[:, : a.position], y[:, : a.position]
        same(x, y)


def test_native_verify_and_rollback(native, monkeypatch):
    cache = PromptCache()
    prompt = [3, 12, 2, 20]
    _, s, _, _ = native.prefill_prompt(prompt, prompt_cache=cache)
    for t in (1, 2, 3, 4):
        tokens = [5, 13, 27, 44][:t]
        with monkeypatch.context() as env:
            env.setenv("LAMQ_DISABLE_NATIVE_M4", "1")
            h, ref, y = native._verify(tokens, s, with_logits=True)
            mx.eval(y, ref.cache)
        a, state, actual = native._verify(tokens, s, with_logits=True)
        assert native._native_m4 is not None, native._native_m4_error
        assert native._native_m4.device.submissions == t
        same(a, h)
        same(actual, y)
        compare(state, ref)
        for key, frames in state.journal.items():
            same(frames, ref.journal[key])
        if t > 1:
            _, state = native._commit(s, state, tokens, t - 1, a)
            _, ref = native._commit(s, ref, tokens, t - 1, h)
            compare(state, ref)
            with monkeypatch.context() as env:
                env.setenv("LAMQ_DISABLE_NATIVE_M4", "1")
                same(native.decode([21], state)[0], native.decode([21], ref)[0])
    _, restored, _, hit = native.prefill_prompt(prompt, prompt_cache=cache)
    assert hit == len(prompt)
    compare(s, restored)
    same(native.decode([8], restored)[0], native.decode([8], s)[0])


def test_native_draft_repair_and_close(native, monkeypatch):
    h, _, ds, _ = native.prefill_prompt([1, 5, 7], speculative=True)
    table = native._gpu_embeddings()
    same(table[mx.array([[15, 8]])], native.embed([[15, 8]]))
    for depth in (1, 2, 3):
        a, b = ds.snapshot(), ds.snapshot()
        repair = ([20, 31], mx.concatenate([h, h], axis=1))
        with monkeypatch.context() as env:
            env.setenv("LAMQ_DISABLE_NATIVE_M4", "1")
            b0, _, y = native._draft_block(
                h, 15, b, depth, 0.0, 0.0, 1.0, 0, None, repair
            )
            mx.eval(y, b.cache)
        with patch.object(native, "embed", side_effect=AssertionError("host lookup")):
            a0, _, z = native._draft_block(
                h, 15, a, depth, 0.0, 0.0, 1.0, 0, None, repair
            )
        assert native._native_m4 is not None, native._native_m4_error
        assert a0 == b0
        same(y, z)
        compare(a, b)
        device = native._native_m4.device
        assert device.submissions == depth
    runner = weakref.ref(native._native_m4)
    native.close()
    assert not device.handle and not device.weights and not device.scratch
    assert runner() is None and native.embed_gpu is None
    same(y, z)


def test_native_generation(native, monkeypatch):
    for temp in (0.0, 0.7):
        for spec in (False, True):

            def generate(temp=temp, spec=spec):
                return list(
                    native.generate(
                        [1, 2, 7], 14, temp=temp, seed=187, top_k=16, speculative=spec
                    )
                )

            with monkeypatch.context() as env:
                env.setenv("LAMQ_DISABLE_NATIVE_M4", "1")
                with patch.object(native, "_gpu_embeddings", return_value=None):
                    expected = generate()
                assert generate() == expected
            assert generate() == expected
            assert native._native_m4 is not None, native._native_m4_error


def test_native_growth_and_limits(native):
    _, state = native.prefill([1, 2])
    native.decode([8], state)
    assert native._native_m4 is not None, native._native_m4_error
    dev = native._native_m4.device
    state.position = 64
    native.decode([3], state)
    assert dev.submissions == 1
    native.decode([4], state)
    assert dev.submissions == 2
    state.position = 128
    native.decode([3], state)
    assert dev.submissions == 2
    native.decode([1, 1], ModelState())
    assert dev.submissions == 2


def test_disabled_and_streaming(pack, monkeypatch):
    for preset in ("all", "24gb_mac"):
        if preset == "all":
            monkeypatch.setenv("LAMQ_DISABLE_NATIVE_M4", "1")
        else:
            monkeypatch.delenv("LAMQ_DISABLE_NATIVE_M4", raising=False)
        with load_tier(
            pack,
            preset=preset,
            cache_bytes=0 if preset != "all" else None,
            mtp=pack / "mtp_rtr2",
        ) as model:
            assert len(list(model.generate([5, 11, 3], 6))) == 6
            assert model._native_m4 is None
            if preset != "all":
                assert model.embed_gpu is None


def test_sampled_draft_one_fence_and_early_end(native, monkeypatch):
    monkeypatch.setenv("LAMQ_DISABLE_NATIVE_M4", "1")
    h, _, state, _ = native.prefill_prompt([4, 6, 8], speculative=True)
    native._gpu_embeddings()

    def sample(eos):
        mx.random.seed(77)
        s = state.snapshot()
        tokens, proposal, _ = native._draft_block(h, 11, s, 3, 0.8, 0.005, 1.0, 8, eos)
        return tokens, proposal, s

    with patch.object(native, "_gpu_embeddings", return_value=None):
        first = sample(None)[0][0]
        expected, probabilities, ref = sample(first)
        next_draw = mx.random.uniform().item()
    with patch.object(mx, "eval", wraps=mx.eval) as evaluate:
        with patch.object(native, "embed", side_effect=AssertionError("host lookup")):
            tokens, proposal, s = sample(first)
        assert evaluate.call_count == 1
    assert expected == tokens == [first] and len(proposal) == 1
    assert mx.random.uniform().item() == next_draw
    same(proposal[0], probabilities[0])
    compare(s, ref)


def test_unsupported_device_and_low_memory(native, monkeypatch):
    from runtime_mlx.mistral5 import native_m4

    info = mx.device_info()
    with monkeypatch.context() as env:
        env.setattr(
            mx, "device_info", lambda: {**info, "architecture": "applegpu_g16s"}
        )
        assert not native_m4._supported(native)
    monkeypatch.setattr(
        mx, "device_info", lambda: {**info, "max_recommended_working_set_size": 1}
    )
    assert native._gpu_embeddings() is None
    assert not native_m4._supported(native)
    _, s = native.prefill([3, 4])
    native.decode([6], s)
    assert native._native_m4 is None


def test_native_failure_preserves_snapshot(native, monkeypatch):
    from runtime_mlx.mistral5 import native_m4

    _, s = native.prefill([3, 4])
    frozen = s.snapshot()
    with monkeypatch.context() as env:
        env.setenv("LAMQ_DISABLE_NATIVE_M4", "1")
        expected, ref = native.decode([7], s.snapshot())
    with patch.object(
        native_m4.Plan, "run", side_effect=RuntimeError("submission failed")
    ):
        actual, updated = native.decode([7], s.snapshot())
    assert native._native_m4 is None and "submission failed" in native._native_m4_error
    same(actual, expected)
    compare(updated, ref)
    compare(frozen, s)


def test_last_only_single_token_chunks(native):
    ids = [11, 31, 20, 7]
    all_rows, state = native.prefill(ids, chunk_size=1)
    last, resumed = native.prefill(ids, chunk_size=1, last_only=True)
    same(last, all_rows[:, -1:])
    compare(state, resumed)


def _attention_bytes(state):
    # Include the unused tail. Comparing just the visible prefix would miss
    # an append through a shared buffer, even after the cursor is rewound.
    return {
        key: bytes(memoryview(value.view(mx.uint8)))
        for key, value in state.cache.items()
        if value.ndim == 3 and not key.endswith("window")
    }


def test_exclusive_append_snapshot_and_rollback(native):
    from runtime_mlx.mistral5.cache import Prefix

    prompt = [1, 7, 15]
    h, target, draft, _ = native.prefill_prompt(prompt, speculative=True)
    native.decode([11], target)
    native.draft(h, 11, draft, 1)
    assert native._native_m4, native._native_m4_error
    cache = PromptCache()
    cache.store(prompt + [11], Prefix(target, h, draft))
    stored = cache.entries[tuple(prompt + [11])]
    saved = _attention_bytes(stored.target), _attention_bytes(stored.draft)
    assert len(saved[0]) == 6 and len(saved[1]) == 4
    _, branch = cache.match(prompt + [11])
    assert branch.target is not stored.target and branch.draft is not stored.draft
    for live, companion in ((target, draft), (branch.target, branch.draft)):
        seq = [8, 9, 10, 11]
        a, w, _ = native._verify(seq, live, with_logits=True, consume=True)
        assert w is live
        active = {k: w.cache[k] for k in saved[0]}
        assert all(v is not stored.target.cache[k] for k, v in active.items())
        _, live = native._commit(live, w, seq, 2, a)
        assert live.position == 6
        native.decode([17], live)
        assert all(live.cache[k] is v for k, v in active.items())
        native.draft(h, 19, companion, 3)
        dsa = {k: companion.cache[k] for k in saved[1]}
        companion.position -= 2
        native.draft(h, 22, companion, 2)
        assert all(companion.cache[k] is v for k, v in dsa.items())
        assert _attention_bytes(stored.target) == saved[0]
        assert _attention_bytes(stored.draft) == saved[1]
    # A fork also revokes the parent's right to mutate the shared storage.
    sibling = target.snapshot()
    old = _attention_bytes(sibling)
    native.decode([23], target)
    assert _attention_bytes(sibling) == old
    old = _attention_bytes(target)
    native.decode([30], sibling)
    assert _attention_bytes(target) == old


def test_residency_and_leases_reused(native):
    h, s, ds, _ = native.prefill_prompt([7, 17, 31], speculative=True)
    for t in (1, 4, 2, 3):
        for j in range(5):
            z = native._forward([[11] * t], s)
            if j == 3:
                dev = native._native_m4.device
                before = dev.residency()
                assert before["pooled"] and not before["external"]
        assert dev.residency() == before
        assert z[1].shape[1] == t
    for j in range(6):
        native.draft(h, 11, ds, 3)
        if j == 4:
            before = dev.residency()
    assert dev.residency() == before
    assert before["external"] == 1
    native.decode([8], s)
    assert dev.residency()["external"] == 0
    assert dev.residency()["transient_commits"] == before["transient_commits"] + 1
    native.close()
    assert not any(dev.residency().values())
    assert mx.isfinite(z[1]).all().item()


def test_repeated_width_rebinds_after_partial_commit(native, monkeypatch):
    _, live = native.prefill([5, 6, 7])
    reference = live.snapshot()
    for count in (4, 1, 2, 3, 4):
        tokens = [9, 4, 12, count]
        with monkeypatch.context() as env:
            env.setenv("LAMQ_DISABLE_NATIVE_M4", "1")
            h, w, y = native._verify(tokens, reference, with_logits=True)
            _, reference = native._commit(reference, w, tokens, count, h)
            mx.eval(y, reference.cache)
        h, w, actual = native._verify(tokens, live, with_logits=True, consume=True)
        assert w is live
        same(y, actual)
        _, live = native._commit(live, w, tokens, count, h)
        compare(reference, live)
    assert native._native_m4.device.submissions == 5


@pytest.mark.parametrize("rate", ["lm6", "lm8"])
def test_two_row_projection_matches_single_row(rate):
    import numpy as np

    from runtime_mlx.mistral5 import metal_kernels as metal

    rng = np.random.default_rng(92)
    n, rows = 3072, 128
    p = {
        "codes": mx.array(
            rng.integers(0, 256, (rows, metal._row_bytes(rate, n)), np.uint8)
        ),
        "scales": mx.array(rng.uniform(0.01, 0.2, rows), mx.float16),
    }
    book = mx.array(rng.normal(size=1 << int(rate[2:])), mx.float16)
    x = mx.array(rng.normal(size=(4, n)), mx.float32)
    for t in (1, 2, 3, 4):
        ref = metal._projection(rate, rows, n, 0, 0, False, False, False, False, False)(
            inputs=[x[:t], p["codes"], p["scales"], book],
            template=[("REPEAT", 1), ("T", mx.float32), ("BATCH", t)],
            grid=(rows * 32, 1, 1),
            threadgroup=(metal._projection_threads(rate, n), 1, 1),
            output_shapes=[(t, rows)],
            output_dtypes=[mx.float32],
        )[0]
        same(ref, metal._apply(p, book, rate, rows, n, x=x[:t], dtype=mx.float32))
