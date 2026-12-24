"""End-to-end MLX and native Metal conformance on a two-layer 128-expert model."""

import gc
import subprocess
import sys
from contextlib import ExitStack, closing
from unittest.mock import patch

import numpy as np
import pytest
from gemma4_fixture import bf, image_probe, make_pack, packed_fixture  # noqa: F401

mx = pytest.importorskip("mlx.core")

from runtime_mlx.gemma4 import (
    DRAFTER_VARIANTS,
    FULL,
    PERIODS,
    PRESETS,
    SLIDING,
    VERIFY_K,
    VISION_VARIANTS,
)
from runtime_mlx.gemma4.bundle import resolve_preset
from runtime_mlx.gemma4.cache import PromptCache
from runtime_mlx.gemma4.generation import Sampler, _StreamingDraftController
from runtime_mlx.gemma4.layout import TextConfig, layout
from runtime_mlx.gemma4.metal_kernels import Ops, Transformer, rotate, signs
from runtime_mlx.gemma4.model import G4RuntimeMLX, _mlx_cache_limit
from runtime_mlx.gemma4.native_m4 import supported


def test_isolated():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules['torch']=sys.modules['opgraph']=None
from runtime_mlx.gemma4 import G4RuntimeMLX,G4Session
from runtime_mlx.gemma4 import vision,native_m4
assert not any(name.startswith(('torch.', 'opgraph.')) for name in sys.modules)
""",
        ],
        check=True,
    )


def _bf(x):
    return (bf(x).astype("u4") << 16).view("f")


def _rotate(x):
    n = x.shape[-1]
    s = np.random.RandomState(0).randint(0, 2, n).astype("f") * 2 - 1
    b = min(256, n & -n)
    h = np.ones((1, 1), dtype="f")
    while len(h) < b:
        h = np.block([[h, h], [h, -h]])
    return (((x * s).reshape(-1, b) @ h) / np.float32(b**0.5)).reshape(x.shape)


@pytest.mark.parametrize("width", [64, 704, 2112, 2816, 4096, 8192, 1024, 2048, 5632])
def test_signed_blocks(width):
    x = np.random.default_rng(7).standard_normal((2, width), dtype=np.float32)
    np.testing.assert_allclose(
        np.array(rotate(mx.array(x))), _rotate(x), rtol=1e-5, atol=2e-6
    )


def _reference(model, ids):
    """NumPy oracle. Decode each route with a bit-at-a-time trellis reader."""
    c = model.config

    def array(t):
        return np.asarray(t.astype(mx.float32) if t.dtype == mx.bfloat16 else t)

    weights = {k: array(v) for k, v in model.w.tensors.items()}

    def linear(name, x):
        if name not in model.meta["packed"]:
            return _bf(x @ weights[name].T)
        p = model.meta["packed"][name]
        codes = weights[name + ".codes"]
        scale = weights[name + ".scales"].astype("f")
        rate = p["rate"]
        if rate == "q4_g64":
            q = (
                ((codes[:, :, None] >> (np.arange(8) * 4)) & 15)
                .reshape(p["shape"])
                .astype("f")
            )
            return _bf(x @ (scale * q + weights[name + ".biases"]).T)
        bits = int(rate[-1])
        seq = np.unpackbits(codes, axis=-1, bitorder="little").reshape(
            *p["shape"], bits
        )
        idx = (seq * (1 << np.arange(bits))).sum(-1)
        return _bf(_rotate(x) @ weights["table." + rate][idx].T * scale)

    def norm(x, name=None):
        y = x / np.sqrt((x * x).mean(-1, keepdims=True) + np.float32(1e-6))
        return _bf(y if name is None else y * weights[name])

    def gelu(x):
        return _bf(
            0.5 * x * (1 + np.tanh(0.7978845608028654 * x * (1 + 0.044715 * x * x)))
        )

    def expert(rec, raw, x):
        rate = rec["rate"]
        parts, _ = layout(64, 64, rate)

        def mat(z, j):
            off, _, _, (rows, stride) = parts[j]
            s = np.frombuffer(raw, "f2", rows, rec["offset"] + parts[j + 1][0]).astype(
                "f"
            )
            packed = np.frombuffer(
                raw, "u1", rows * stride * 4, rec["offset"] + off
            ).reshape(rows, -1)
            bits = np.unpackbits(packed, axis=1, bitorder="little")
            steps = np.resize(PERIODS[rate], 64)
            bits = bits[:, : steps.sum()]
            pos = steps.sum() - steps.cumsum()
            seq = np.pad(bits, ((0, 0), (0, 12)))[:, pos[:, None] + np.arange(12)]
            idx = (seq * (1 << np.arange(12))).sum(-1)
            # Each dot product accumulates in column order with one FP32
            # rounding per fused multiply-add, independent of the host BLAS.
            xrot = _rotate(z).astype(np.float64)
            values = weights["table." + rate][idx]
            acc = np.zeros(rows, np.float32)
            for xj, column in zip(xrot, values.T, strict=True):
                acc = (acc + xj * column).astype(np.float32)
            return _bf(acc * s)

        gate, up = np.split(mat(x, 0), 2, -1)
        return mat(_bf(gelu(gate) * up), 2)

    t = len(ids)
    embed = np.fromfile(model.folder / "embed_bf16/embed.bin", "u2").reshape(-1, 64)
    x = (embed[ids].astype("u4") << 16).view("f") * 8
    for i, kind in enumerate(c.layer_types):
        p = f"layers.{i}."
        d = c.dim(kind)
        a = p + "self_attn."
        theta, frac = c.rope(kind)
        freq = 1.0 / (theta ** (np.arange(int(d * frac / 2), dtype="f") * 2 / d))
        angles = np.arange(t, dtype="f")[:, None, None] * np.pad(
            freq, (0, d // 2 - len(freq))
        )

        def rope(z, angles=angles):
            u, v = np.split(z, 2, -1)
            cs, sn = _bf(np.cos(angles)), _bf(np.sin(angles))
            return _bf(
                np.concatenate(
                    [_bf(u * cs) - _bf(v * sn), _bf(v * cs) + _bf(u * sn)], axis=-1
                )
            )

        h = norm(x, p + "input_layernorm.weight")
        q = rope(
            norm(linear(a + "q_proj.weight", h).reshape(t, -1, d), a + "q_norm.weight")
        )
        raw = linear(a + "k_proj.weight", h)
        k = rope(norm(raw.reshape(t, -1, d), a + "k_norm.weight"))
        v = norm(
            (raw if kind == FULL else linear(a + "v_proj.weight", h)).reshape(t, -1, d)
        )
        repeat = q.shape[1] // k.shape[1]
        scores = _bf(np.einsum("thd,shd->hts", q, k.repeat(repeat, 1)))
        delta = np.arange(t)[:, None] - np.arange(t)
        mask = delta >= 0
        if kind != FULL:
            mask &= delta < c.sliding_window
        scores[:, ~mask] = -np.inf
        prob = np.exp(scores - scores.max(-1, keepdims=True))
        att = _bf(
            np.einsum(
                "hts,shd->thd", prob / prob.sum(-1, keepdims=True), v.repeat(repeat, 1)
            )
        )
        x = _bf(
            x
            + norm(
                linear(a + "o_proj.weight", att.reshape(t, -1)),
                p + "post_attention_layernorm.weight",
            )
        )
        h = norm(x, p + "pre_feedforward_layernorm.weight")
        act = _bf(
            gelu(linear(p + "mlp.gate_proj.weight", h))
            * linear(p + "mlp.up_proj.weight", h)
        )
        f = norm(
            linear(p + "mlp.down_proj.weight", act),
            p + "post_feedforward_layernorm_1.weight",
        )
        logits = linear(p + "router.proj.weight", norm(x) / 8)
        top = np.argsort(-logits, axis=-1, kind="stable")[:, :8]
        prob = np.exp(np.take_along_axis(logits, top, -1))
        prob = (
            prob
            / prob.sum(-1, keepdims=True)
            * weights[p + "router.per_expert_scale"][top]
        )
        raw = (model.folder / f"experts/{i}.bin").read_bytes()
        y = np.zeros_like(x)
        z = norm(x, p + "pre_feedforward_layernorm_2.weight")
        for row, routes in enumerate(top):
            for e, s in zip(routes, prob[row], strict=True):
                y[row] += s * expert(model.meta["experts"][i][e], raw, z[row])
        h = _bf(f + norm(_bf(y), p + "post_feedforward_layernorm_2.weight"))
        x = _bf(
            _bf(x + norm(h, p + "post_feedforward_layernorm.weight"))
            * weights[p + "layer_scalar"]
        )
    logits = linear("lm_head.weight", norm(x, "norm.weight"))
    return _bf(_bf(np.tanh(_bf(logits / 30))) * 30)


@pytest.mark.parametrize("rate", ["lm6", "lm8"])
def test_numpy_oracle(tmp_path, rate):
    with G4RuntimeMLX(make_pack(tmp_path, rate)) as model:
        ids = [2, 7, 19, 15, 36, 11, 23]
        model.reset(40)
        out = model.block(ids, native=False)
        expected = _reference(model, ids)
        np.testing.assert_array_equal(np.asarray(out.logits), expected)


@pytest.mark.parametrize("preset", PRESETS[1:])
def test_stream_and_cleanup(pack, preset):
    gc.collect()
    baseline = mx.get_active_memory()

    def run(mode):
        with G4RuntimeMLX(pack, mode) as m:
            ids = list(range(2, 46))
            output = [np.array(m.prefill(ids, 80).logits)]
            for _ in range(3):
                output.append(np.array(m.block([3, 6, 2, 9]).logits))
            if mode != "all":
                assert m.runner is None
                stats = m.bank.stats()
                assert (
                    stats["hits"]
                    and stats["misses"]
                    and stats["resident_bytes"] <= 90000
                )
            return np.concatenate(output)

    np.testing.assert_array_equal(run("all"), run(preset))
    gc.collect()
    assert mx.get_active_memory() == baseline


def test_stream_routes_before_dense_and_verifies_exactly(pack, monkeypatch):
    prompt = list(range(2, 27))
    with G4RuntimeMLX(pack) as resident, G4RuntimeMLX(pack, "4gb") as stream:
        bank = stream.bank
        events = []
        evaluate = mx.async_eval
        linear = stream.ops.linear
        start, finish = bank.start_select, bank.finish_select

        def submit(a, b):
            events.append("routes" if a.dtype == mx.uint32 else "dense")
            evaluate(a, b)

        def project(w, name, x, t):
            if name.endswith("mlp.gate_proj.weight"):
                events.append("gate")
            return linear(w, name, x, t)

        def begin(layer, ids, *, admit_prefix=None):
            active = start(layer, ids, admit_prefix=admit_prefix)
            assert bank.cache.jobs
            events.append(("read", admit_prefix))
            return active

        def end(layer, active):
            selected = finish(layer, active)
            assert not bank.cache.jobs
            events.append("ready")
            return selected

        monkeypatch.setattr(mx, "async_eval", submit)
        monkeypatch.setattr(stream.ops, "linear", project)
        monkeypatch.setattr(bank, "start_select", begin)
        monkeypatch.setattr(bank, "finish_select", end)

        def check(expected, actual, admitted):
            assert mx.array_equal(expected.logits, actual.logits).item()
            assert mx.array_equal(expected.hidden, actual.hidden).item()
            assert events == [
                "routes",
                "gate",
                "dense",
                ("read", admitted),
                "ready",
            ] * len(stream.config.layer_types)
            events.clear()

        check(resident.prefill(prompt, 64), stream.prefill(prompt, 64), None)
        for width in range(1, VERIFY_K + 2):
            ids = list(range(31, 31 + width))
            check(
                resident.block(ids, native=False),
                stream.verify_tokens(ids),
                stream.config.top_k_experts if width > 1 else None,
            )
            assert stream.runner is None


def test_speculative_misses_keep_hot_records(tmp_path):
    from runtime_mlx.mistral5.model import _Arena

    sizes = [16, 32, 16, 32, 16, 16]
    starts = np.cumsum([0, *sizes[:-1]]).tolist()
    path = tmp_path / "records"
    path.write_bytes(b"".join(bytes([i]) * n for i, n in enumerate(sizes)))
    with ExitStack() as stack:
        fd = stack.enter_context(path.open("rb")).fileno()
        arena = _Arena(stack, 64, None, workers=8)
        arena.reserve(sizes, 1, min_bytes=sum(sizes))

        def load(routes, prefix=None):
            active, jobs = arena.prefetch(
                0, fd, sizes, routes, starts, admit_prefix=prefix
            )
            if jobs:
                arena.join()
            for i, buf in active.items():
                assert (buf.view(np.uint8) == i).all()
            assert (
                arena.used
                == sum(x.nbytes for x in arena.hot.values())
                <= arena.capacity
            )
            return [i for _, i in arena.hot]

        # Fill empty space even with unverified routes, but never evict for one.
        assert load([0, 1, 2], 1) == [0, 1, 2]
        original = dict(arena.offsets)
        assert load([0, 3, 1, 4, 3], 1) == [2, 0, 1]
        assert set(arena.transient) == {(0, 3), (0, 4)}
        assert all(arena.offsets[key] == pos for key, pos in original.items())
        assert arena.reads == arena.misses == 5
        assert load([1], 1) == [2, 0, 1]
        assert not arena.transient and set(arena.offsets) == set(arena.hot)
        # The verified miss can evict the oldest entry. The tail cannot.
        assert load([5, 4, 3], 1) == [0, 1, 5]
        assert set(arena.transient) == {(0, 4), (0, 3)}
        assert load([4]) == [1, 5, 4]
        assert not arena.transient


def test_lazy_arena_has_space_for_verified_and_transient_records(tmp_path):
    from runtime_mlx.mistral5.model import _Arena

    path = tmp_path / "experts"
    path.write_bytes(np.arange(8, dtype=np.uint32).tobytes())
    with ExitStack() as stack:
        fd = stack.enter_context(path.open("rb")).fileno()
        arena = _Arena(stack, 12, 3)
        arena.prefetch(0, fd, 4, [0, 1, 2])
        arena.join()
        active, _ = arena.prefetch(0, fd, 4, [1, 3, 4, 2], admit_prefix=1)
        arena.join()
        assert list(arena.hot) == [(0, 0), (0, 1), (0, 2)]
        assert set(arena.transient) == {(0, 3), (0, 4)}
        for i, buf in active.items():
            assert buf.item() == i and np.shares_memory(buf, arena.host)
        slab = arena.slab
        arena.prefetch(0, fd, 4, [5, 6, 7], admit_prefix=1)
        arena.join()
        assert arena.slab is slab and arena.used == 12
        assert list(arena.hot) == [(0, 1), (0, 2), (0, 5)]
        assert set(arena.transient) == {(0, 6), (0, 7)}


def test_streaming_draft_controller():
    assert _StreamingDraftController(VERIFY_K).steps == 2
    assert _StreamingDraftController(1).steps == 1
    for cold in ((60, 40, 4, 4), (99, 1, 0, 4)):
        controller = _StreamingDraftController(VERIFY_K, warm=True)
        assert controller.steps == 4
        for expected in (2, 1):
            controller.update(*cold)
            assert controller.steps == expected
        for _ in range(12):
            previous = controller.steps
            controller.update(99, 1, 1, 1)
            assert controller.steps <= previous + 1
        assert controller.steps == VERIFY_K
        assert controller.hit_ema >= 0.85 and controller.accept_ema >= 0.45
        controller.update(50, 50, 0, 4)
        assert controller.steps == VERIFY_K  # One bad observation is smoothed.


def test_adaptive_rejection_and_recovery_match_serial(pack, monkeypatch):
    # A full working set keeps hit rate high. Use the serial trace to exercise
    # both guaranteed rejection and acceptance independently of assistant quality.
    ids = np.random.default_rng(221).integers(1, 256, size=32).tolist()
    with G4RuntimeMLX(pack, "4gb", cache_gb=0.01) as model:
        reference = model.prefill(ids, 96)
        expected = list(model.generate(ids, max_tokens=48, eos_id=()))
        model.drafter = "assistant_q4"
        assisted = model.prefill(ids, 96)
        assert mx.array_equal(reference.logits, assisted.logits).item()
        assert mx.array_equal(reference.hidden, assisted.hidden).item()
        depths = []

        def propose(token, hidden, n, **kwargs):
            i = model.cache.length - len(ids)
            assert token == expected[i]
            choices = expected[i + 1 : i + n + 1]
            if len(depths) < 2:
                choices[0] = (choices[0] + 1) % model.config.vocab_size
            depths.append(n)
            return choices, [None] * n

        monkeypatch.setattr(model, "draft", propose)
        actual = list(model.generate(ids, max_tokens=len(expected), eos_id=()))
        assert actual == expected
        assert depths[:3] == [4, 2, 1] and 4 in depths[3:]
        assert model.stats.accepted > 0


def test_adaptive_sampled_output_law():
    from types import SimpleNamespace

    from runtime_mlx.gemma4.generation import stream_tokens

    # Vary the hit rate independently of two known categorical distributions.
    arena = SimpleNamespace(hits=0, misses=0, transferred=0)
    bank = SimpleNamespace(resident=False, cache=arena, preset="4gb")
    cache = SimpleNamespace(length=1, seek=lambda n: setattr(cache, "length", n))
    p, q = np.log([0.25, 0.75]), np.log([0.65, 0.35])
    depths = []

    def target(ids, *args, **kwargs):
        if len(depths) % 24 < 6:
            arena.misses += 8
        else:
            arena.hits += 8
        return SimpleNamespace(
            logits=np.tile(p, (len(ids), 1)), hidden=np.zeros((len(ids), 1))
        )

    def draft(token, hidden, n, *, variant, sampler):
        depths.append(n)
        return [sampler.draw(q) for _ in range(n)], np.tile(q, (n, 1))

    model = SimpleNamespace(
        bank=bank,
        cache=cache,
        drafter="assistant",
        draft=draft,
        prefill_tokens=target,
        verify_tokens=target,
    )
    tokens = list(
        stream_tokens(model, [2], max_tokens=8192, eos_id=(), temp=1, seed=37)
    )
    assert min(depths) == 1 and max(depths) == VERIFY_K
    assert abs(np.mean(tokens) - 0.75) < 0.02


@pytest.mark.parametrize("flags", [[], ["--draft-steps", "4"], ["--no-adaptive"]])
def test_streaming_depth_and_request_stats(pack, flags):
    from runtime_mlx import cli
    from runtime_mlx.gemma4.session import G4Session

    args = cli.build_parser().parse_args(
        [
            "generate",
            str(pack),
            "-p",
            "Hi",
            "--preset",
            "4gb",
            "--drafter",
            "assistant_q4",
            "--stats",
            "-n",
            "12",
            *flags,
        ]
    )
    with closing(G4Session(pack, args)) as session:
        model = session.model
        arena = model.bank.cache
        with patch.object(model, "draft", wraps=model.draft) as draft:
            chunks = list(
                session.stream_cli([{"role": "user", "content": "Hi"}], prompt="Hi")
            )
            depths = [c.args[2] for c in draft.call_args_list]
        assert depths[:2] == ([4, 4] if flags else [2, 1])
        last = chunks[-1]
        assert last.stats["expert_hits"] == arena.hits
        assert last.stats["expert_misses"] == arena.misses
        assert last.stats["expert_read_bytes"] == arena.transferred
        assert last.stats["ssd_mb_per_tok"] == pytest.approx(
            arena.transferred / last.generation_tokens / 1e6
        )
        assert last.stats["l1_hit_rate"] == pytest.approx(
            arena.hits / (arena.hits + arena.misses)
        )
        assert "ssd=" in cli._format_stats(last) and "hit=" in cli._format_stats(last)
        before = arena.transferred
        ids = [2, 11, 6, 7]
        expected = list(model.generate(ids, max_tokens=16, eos_id=()))
        assert model.stats.expert_read_bytes == arena.transferred - before
        fixed = list(
            model.generate(ids, max_tokens=16, eos_id=(), adaptive_draft=False)
        )
        model.drafter = None
        serial = list(model.generate(ids, max_tokens=16, eos_id=()))
        assert expected == fixed == serial


@pytest.mark.parametrize("width", [1, 2, 3, 4, 5])
def test_metal4(pack, width, monkeypatch):
    monkeypatch.delenv("LAMQ_DISABLE_NATIVE_M4", raising=False)
    if not supported():
        pytest.skip("requires an M5 Metal 4 device")
    with G4RuntimeMLX(pack) as m:
        tokens = [4, 5, 6, 7, 8][:width]
        m.prefill([2, 3, 4], 128)
        ref = m.block(tokens, native=False)
        m.cache.seek(3)
        # Verify grouped expert tiles against independent one-row dispatches.
        serial = [m.block([token], native=False) for token in tokens]
        assert mx.array_equal(
            ref.logits, mx.concatenate([s.logits for s in serial])
        ).item()
        assert mx.array_equal(
            ref.hidden, mx.concatenate([s.hidden for s in serial])
        ).item()
        m.cache.seek(3)
        actual = m.block(tokens)
        device = m.runner.device
        assert device.submissions == 1
        assert mx.array_equal(ref.logits, actual.logits).item()
        assert mx.array_equal(ref.hidden, actual.hidden).item()
        del actual
        for _ in range(3):
            m.block(tokens)
        warm = device.residency()
        # A caller may retain outputs or consume them on an MLX stream.
        # Neither should pin a resident lease after the synchronous replay.
        outputs = [m.block(tokens) for _ in range(8)]
        assert all(mx.isfinite(out.logits).all().item() for out in outputs)
        del outputs
        mx.synchronize()
        assert device.residency() == warm
        monkeypatch.setenv("LAMQ_DISABLE_NATIVE_M4", "1")
        m.block(tokens)
        assert device.submissions == 12


@pytest.mark.parametrize("variant", DRAFTER_VARIANTS)
def test_draft(pack, variant):
    with G4RuntimeMLX(pack, drafter=variant) as model:
        x = model.prefill([2, 11, 6, 7], 64)
        tokens, logits = model.draft(13, x.hidden, 4, native=False)
        assert model.cache.length == 4
        other, scores = model.draft(13, x.hidden, 4)
        if supported():
            assert model.runner.device.submissions == 1
        assert tokens == other and mx.array_equal(logits, scores).item()
        # Non-thinking chat masks the channel opener on every greedy draft.
        unused = next(i for i in range(model.config.vocab_size) if i not in tokens)
        masked, _ = model.draft(13, x.hidden, 4, sampler=Sampler(blocked=unused))
        assert masked == tokens
        if supported():
            assert model.runner.device.submissions == 2
        mask = Sampler(blocked=tokens[0])
        expected, _ = model.draft(13, x.hidden, 4, sampler=mask, native=False)
        masked, _ = model.draft(13, x.hidden, 4, sampler=mask)
        assert tokens[0] not in masked and masked == expected
        assert model.cache.length == 4
        prompt = [2, 11, 6, 7]
        proposed = list(model.generate(prompt, max_tokens=12, eos_id=()))
        assert model.stats.proposed > 0
        model.drafter = None
        assert list(model.generate(prompt, max_tokens=12, eos_id=())) == proposed


def test_sampling_law():
    s = Sampler(temp=1.0, seed=88)
    p = np.log([[0.25, 0.75], [0.5, 0.5]])
    q = np.log([[0.8, 0.2]])
    assert s.verify([0], p[:1], p)[0] == 1
    counts = np.zeros(2)
    for _ in range(4096):
        token = s.draw(q[0])
        keep, correction = s.verify([token], q, p)
        counts[token if keep else correction] += 1
    assert abs(counts[0] / counts.sum() - 0.25) < 0.025


@pytest.mark.parametrize(
    "override, mb", [(None, 256), ("512", 512), ("0", 0), ("-1", None)]
)
def test_stream_cache_budget_and_restore(pack, monkeypatch, override, mb):
    if override is None:
        monkeypatch.delenv("LAMQ_MLX_CACHE_MB", raising=False)
    else:
        monkeypatch.setenv("LAMQ_MLX_CACHE_MB", override)
    calls = []
    set_limit = mx.set_cache_limit

    def record(value):
        old = set_limit(value)
        calls.append((value, old))
        return old

    monkeypatch.setattr(mx, "set_cache_limit", record)
    with G4RuntimeMLX(pack, "4gb"):
        if mb is None:
            assert calls == []
        else:
            assert len(calls) == 1 and calls[0][0] == mb << 20
    assert calls == ([] if mb is None else [calls[0], calls[0][::-1]])


@pytest.mark.parametrize(
    "gib, chosen",
    [
        (5.5, "4gb"),
        (6, "6gb"),
        (7, "8gb_mac"),
        (9, "all"),
        (11, "all"),
        (64, "all"),
        (0, "all"),
    ],
)
def test_mlx_auto_preset(gib, chosen, monkeypatch, capsys):
    monkeypatch.delenv("LAMQ_MLX_CACHE_MB", raising=False)
    monkeypatch.setattr(
        mx,
        "device_info",
        lambda: {"max_recommended_working_set_size": int(gib * (1 << 30))},
    )
    meta = {
        "files": {
            "weights.safetensors": {"bytes": 1_711_805_756},
            "experts/0.bin": {"bytes": 5_309_996_032},
            "embed_bf16/embed.bin": {"bytes": 1_476_395_008},
        },
        "presets": {
            k: {"expert_cache_bytes": n}
            for k, n in zip(PRESETS[1:], (3_300_000_000, 2_800_000_000, 2_000_000_000))
        },
    }
    assert _mlx_cache_limit(True) == (256 << 20 if gib <= 24 else None)
    assert resolve_preset(meta, "all") == "all"
    assert resolve_preset(meta, "all", explicit=False, cache_gb=1) == "all"
    assert resolve_preset(meta, "all", explicit=False) == chosen
    msg = capsys.readouterr().err
    if chosen == "all":
        assert not msg
    else:
        assert chosen in msg and "--preset all" in msg and msg.count("\n") == 1
    assert resolve_preset(meta, "auto") == chosen


def test_preset_cli_override(pack, monkeypatch):
    from runtime_mlx import cli
    from runtime_mlx.gemma4.bundle import load_model

    monkeypatch.setattr(
        mx, "device_info", lambda: {"max_recommended_working_set_size": 1 << 30}
    )
    for flags in ([], ["--preset", "auto"], ["--preset", "all"]):
        args = cli.build_parser().parse_args(
            ["generate", str(pack), "-p", "Hi", *flags]
        )
        with load_model(pack, args) as m:
            assert m.bank.resident == (flags == ["--preset", "all"])
    with G4RuntimeMLX(pack, "auto") as m:
        assert not m.bank.resident


def test_prefix_elision_and_ring(pack, tmp_path):
    with G4RuntimeMLX(pack, elide=False) as m:
        ids = list(range(2, 44))
        cold = m.prefill(ids, 90).logits
        m.elide = True
        serial = m.prefill(ids, 90, chunk_size=1).logits
        assert mx.array_equal(serial, m.prefill(ids, 90, chunk_size=4).logits).item()
        for chunk in (16, 512):
            hot = m.prefill(ids, 90, chunk_size=chunk)
            np.testing.assert_allclose(
                np.asarray(cold), np.asarray(hot.logits), rtol=0.02, atol=0.05
            )
            # BF16 input rounding can flip a near-tie at the router cutoff.
            # Require the same winner and compare the entire logit vector.
            a, b = np.asarray(serial).ravel(), np.asarray(hot.logits).ravel()
            assert a.argmax() == b.argmax()
            assert a @ b / (np.linalg.norm(a) * np.linalg.norm(b)) > 0.99
        cache = PromptCache(directory=tmp_path)
        checkpointed = m.prefill(ids, 90, prompt_cache=cache, checkpoint_prefix=20)
        m.block([5, 7, 10])
        other = m.prefill(ids[:20] + [1, 2], 64, prompt_cache=cache)
        assert m.stats.cached_tokens == 20
        m.prefill(ids[:20], 64)
        assert mx.array_equal(
            other.logits, m.block([1, 2], native=False).logits[-1:]
        ).item()
        hot = m.prefill(ids, 80, prompt_cache=PromptCache(directory=tmp_path))
        assert m.stats.cached_tokens == len(ids)
        assert mx.array_equal(checkpointed.logits, hot.logits).item()
        m.prefill(ids, 80)
        fork = m.cache.fork_for_cache()
        m.block([110, 111])
        m.cache = fork
        actual = m.block([3, 5])
        m.prefill(ids, 80)
        assert mx.array_equal(actual.logits, m.block([3, 5]).logits).item()


@pytest.mark.parametrize("variant", VISION_VARIANTS)
def test_vision(pack, variant):
    with G4RuntimeMLX(pack) as model:
        (ref,) = model.image_features(*image_probe(), variant, "resident")
        for mode in ("offload", "stream", "cpu"):
            (output,) = model.image_features(*image_probe(), variant, mode)
            assert output.shape == (4, 64)
            assert mx.array_equal(ref, output).item()
            assert list(model.encoders.values())[-1].weights is None


def test_wrapped_ring_rejection_and_prefix(pack, tmp_path):
    prompt = [i % 211 for i in range(520)]
    with G4RuntimeMLX(pack) as model:
        snap = PromptCache(directory=tmp_path)
        model.prefill(prompt, 600, prompt_cache=snap)
        model.block([1, 2, 3, 4, 5])
        model.cache.seek(len(prompt))
        ref = model.block([6, 7]).logits
        model.prefill(prompt, 600)
        assert mx.array_equal(ref, model.block([6, 7], native=False).logits).item()
        restored = model.prefill(prompt + [6, 7], 600, prompt_cache=snap)
        assert model.stats.cached_tokens == len(prompt)
        assert mx.array_equal(ref[-1:], restored.logits).item()
        disk = model.prefill(
            prompt + [6, 7], 720, prompt_cache=PromptCache(directory=tmp_path)
        )
        assert model.stats.cached_tokens == len(prompt) + 2
        assert mx.array_equal(disk.logits, restored.logits).item()
        assert mx.array_equal(
            model.block([9]).logits, model.prefill(prompt + [6, 7, 9], 720).logits
        ).item()


def test_production_gate_range_and_affine_batches():
    from types import SimpleNamespace

    ops = Transformer()
    gate = mx.array([[-1024.0, -300.0, -51.25, 0.0, 51.25, 300.0, 1024.0]], mx.bfloat16)
    got = ops.geglu(gate, mx.ones_like(gate), 1, 7)
    assert mx.array_equal(got, mx.maximum(gate, 0)).item()
    for n in (2112, 2816):
        rng = np.random.default_rng(n)
        p = {
            "shape": [64, n],
            "rate": "q4_g64",
            "codes": mx.array(rng.integers(1 << 32, size=(64, n // 8), dtype="u4")),
            "scales_bf16": mx.array(
                rng.uniform(0.001, 0.006, (64, n // 64)), mx.bfloat16
            ),
            "biases_bf16": mx.array(rng.uniform(-0.05, 0, (64, n // 64)), mx.bfloat16),
        }
        for field in ("scales", "biases"):
            p[field] = p[field + "_bf16"].astype(mx.float32)
        w = SimpleNamespace(packed={"w": p})
        x = mx.array(rng.normal(size=(32, n)), mx.bfloat16)
        ref = mx.concatenate([ops.linear(w, "w", row[None], 1) for row in x])
        for t in (1, 2, 3, 4, 5):
            assert mx.array_equal(ref[:t], ops.linear(w, "w", x[:t], t)).item()
        got = ops.linear(w, "w", x, len(x))
        np.testing.assert_allclose(
            np.asarray(got.astype(mx.float32)),
            np.asarray(ref.astype(mx.float32)),
            rtol=1.5e-2,
            atol=5e-2,
        )


@pytest.mark.parametrize("bits", [6, 8])
def test_lm_prefill_across_unpack_tiles(bits):
    from types import SimpleNamespace

    rng = np.random.default_rng(65)
    t, n = 16, 2816
    tile = (1 << 23) // n
    m = tile + 3
    rate = f"lm{bits}"
    codes = rng.integers(256, size=(m, n * bits // 8), dtype="u1")
    scale = rng.uniform(0.005, 0.03, size=m).astype("f2")
    table = rng.standard_normal(1 << bits, dtype="f")
    p = {
        "shape": [m, n],
        "rate": rate,
        "seed": 0,
        "codes": mx.array(codes),
        "scales": mx.array(scale),
    }
    w = SimpleNamespace(
        packed={"w": p},
        tensors={"table." + rate: mx.array(table)},
        sign=signs,
    )
    x = _bf(rng.normal(size=(t, n)))
    actual = Transformer().linear(w, "w", mx.array(x, mx.bfloat16), t)
    rows = [0, tile - 1, tile, m - 1]
    seq = np.unpackbits(codes[rows], axis=1, bitorder="little").reshape(
        len(rows), n, bits
    )
    idx = (seq * (1 << np.arange(bits))).sum(-1)
    expected = _bf(_bf(_bf(_rotate(x)) @ _bf(table[idx]).T) * scale[rows])
    np.testing.assert_allclose(
        np.asarray(actual.astype(mx.float32))[:, rows], expected, rtol=0.015, atol=0.02
    )


def test_all_hit_no_io_and_opt_out(pack, monkeypatch):
    monkeypatch.setenv("LAMQ_DISABLE_NATIVE_M4", "1")
    with G4RuntimeMLX(pack) as model:
        model.prefill([2, 4, 8], 16)
        model.block([16])
        assert model.runner is None
    with G4RuntimeMLX(pack, cache_gb=0.01) as model:
        prompt = [2, 3, 5, 7, 11, 13]
        model.prefill(prompt, 16)
        arena = model.bank.cache
        with (
            patch.object(arena, "join") as fence,
            patch.object(arena.pool, "submit") as submit,
        ):
            model.prefill(prompt, 16)
            fence.assert_not_called()
            submit.assert_not_called()


def test_assistant_rejects_wrong_shared_stride_before_loading(tmp_path):
    import json
    from dataclasses import asdict

    from runtime_mlx.gemma4.layout import TextConfig, validate_assistant

    target = TextConfig()
    config = asdict(target)
    config["num_global_key_value_heads"] = 4
    meta = {
        "config": config,
        "packed": {"post_projection.weight": {"shape": [2816, 64]}},
    }
    with pytest.raises(ValueError, match="attention heads"):
        validate_assistant(target, meta, {})
    pack = make_pack(tmp_path)
    directory = tmp_path / "shared/assistant_packed/assistant_q4"
    manifest = directory / "manifest.json"
    valid = json.loads(manifest.read_bytes())
    with G4RuntimeMLX(pack) as model, patch.object(mx, "load") as load:
        for key, value in (
            ("num_global_key_value_heads", 2),
            ("num_key_value_heads", 4),
            ("sliding_window", 6),
        ):
            data = {**valid, "config": {**valid["config"], key: value}}
            manifest.write_text(json.dumps(data))
            with pytest.raises(ValueError, match="assistant"):
                model.assistant(directory)
        load.assert_not_called()


def test_capacity_reuses_and_retires_before_growth(pack, monkeypatch):
    import weakref

    from runtime_mlx.gemma4 import model as runtime

    with G4RuntimeMLX(pack) as model:
        model.prefill([2, 3], 1024)
        model.block([4])
        original = weakref.ref(model.cache)
        model.reset(80)
        assert model.cache is original() and model.cache.length == 0
        if supported():
            assert model.runner.device.residency()["external"] > 0
        allocate = runtime.KVCache

        def checked(c, capacity):
            assert original() is None
            if supported():
                assert not model.runner.device.residency()["external"]
            return allocate(c, capacity)

        monkeypatch.setattr(runtime, "KVCache", checked)
        model.reset(2048)
        assert model.cache.capacity == 2048
        actual = model.block([4]).logits
        model.reset(1024)
        assert mx.array_equal(actual, model.block([4], native=False).logits).item()
        if supported():
            assert model.runner.device.residency()["external"] > 0


@pytest.mark.parametrize("length", [32, 257])
def test_compact_snapshot_and_rejected_admission(pack, length):
    from runtime_mlx.gemma4.cache import KVCache

    with G4RuntimeMLX(pack) as model:
        ids = [i % 211 for i in range(length)]
        model.prefill(ids, 32768)
        budget = model.cache.prefix_nbytes(length) + 8 * length
        rejected = PromptCache(max_bytes=budget - 1)
        with patch.object(
            KVCache, "prefix", side_effect=AssertionError("unadmitted snapshot")
        ):
            model.prefill(ids, 32768, prompt_cache=rejected)
        assert not model.cache.borrowed and not rejected.entries
        accepted = PromptCache(max_bytes=budget)
        model.prefill(ids, 32768, prompt_cache=accepted)
        assert accepted.nbytes == budget and not model.cache.borrowed
        entry = accepted.entries[tuple(ids)]
        assert entry.nbytes == model.cache.prefix_nbytes(length)
        if length == 257:
            assert entry.nbytes > sum(t.nbytes for t in entry.tensors().values())
        assert all(buf.shape[0] == length for buf in entry.target.cache.values())
        # Drop the live model. Retaining a view here would keep >4 MiB alive.
        model.close()
        gc.collect()
        mx.synchronize()
        before = mx.get_active_memory()
        accepted.clear()
        del entry
        gc.collect()
        mx.synchronize()
        assert before - mx.get_active_memory() == budget - 8 * length


def test_disk_only_snapshot_and_detach_on_restore(pack, tmp_path):
    ids = [2, 6, 10, 17, 22]
    with G4RuntimeMLX(pack) as model:

        def disk():
            return PromptCache(max_bytes=1, directory=tmp_path, max_disk_bytes=1 << 20)

        store = disk()
        expected = model.prefill(ids, 64, prompt_cache=store).logits
        assert not store.entries and store.nbytes == 0
        assert not model.cache.borrowed
        model.prefill(ids[::-1], 64)
        fork = model.cache.fork_for_cache()
        before = [mx.array(v) for v in fork.cache.values()]
        mx.eval(before)
        restored = disk()
        actual = model.prefill(ids, 64, prompt_cache=restored)
        assert model.stats.cached_tokens == len(ids) and restored.nbytes == 0
        assert mx.array_equal(actual.logits, expected).item()
        for old, current in zip(before, fork.cache.values(), strict=True):
            assert mx.array_equal(old, current).item()


def test_streaming_window_selects_experts_once_per_layer(pack, monkeypatch):
    prompt = [i % 211 for i in range(1053)]
    with G4RuntimeMLX(pack, elide=False) as target:
        reference = target.prefill(prompt, 1200).logits
        next_step = target.block([42], native=False).logits
    with G4RuntimeMLX(pack, "4gb", elide=False) as model:
        selected = []
        select = model.bank.select

        def trace(layer, ids, **kwargs):
            selected.append((layer, len(ids)))
            return select(layer, ids, **kwargs)

        monkeypatch.setattr(model.bank, "select", trace)
        actual = model.prefill(prompt, 1200)
        assert selected == [(0, len(prompt)), (1, len(prompt))]
        assert model.bank.stats()["prefetch_reads"] <= 2 * model.config.num_experts
        assert mx.array_equal(reference, actual.logits).item()
        assert mx.array_equal(next_step, model.block([42]).logits).item()


def test_streaming_window_checks_cancellation_inside_layer(pack, monkeypatch):
    from runtime_mlx.server import ClientGone

    with G4RuntimeMLX(pack, "4gb") as model:
        completed = []
        attention = model.ops._attention

        def record(*args, **kwargs):
            out = attention(*args, **kwargs)
            completed.append(1)
            return out

        monkeypatch.setattr(model.ops, "_attention", record)
        with pytest.raises(ClientGone):
            model.prefill(
                list(range(40)), 80, chunk_size=8, gone=lambda: bool(completed)
            )
        assert completed == [1]
        assert model.bank.stats()["prefetch_reads"] == 0


@pytest.mark.parametrize(
    "length,t,draft,local",
    [
        (16385, 1, False, False),
        (16385, 1, True, False),
        (1027, 5, False, False),
        (2051, 13, False, False),
        (1035, 13, False, True),
        (1035, 1, True, True),
    ],
)
def test_split_and_tiled_attention(length, t, draft, local, monkeypatch):
    rng = np.random.default_rng(24)
    ops = Transformer()
    calls = []
    call = ops.call

    def record(name, *args, **kwargs):
        calls.append((name, kwargs.get("PARTS")))
        return call(name, *args, **kwargs)

    monkeypatch.setattr(ops, "call", record)
    heads, kv, dim = 4, 2, 32
    c = TextConfig(
        num_attention_heads=heads,
        head_dim=dim,
        global_head_dim=dim,
        num_key_value_heads=kv,
        num_global_key_value_heads=kv,
        sliding_window=17,
    )
    size = 47 if local else length + t
    q = rng.integers(-8, 9, (t, heads, dim)).astype("f") / 16
    k = rng.integers(-8, 9, (size, kv, dim)).astype("f") / 4
    v = rng.integers(-8, 9, (size, kv, dim)).astype("f") / 8
    images = np.zeros(length + t, "i")
    if not draft and local:
        images[length + 1 : length + 10] = length + 10
    got = ops.attend(
        *[mx.array(x, mx.bfloat16) for x in (q, k, v)],
        mx.array([length], mx.uint32),
        c,
        SLIDING if local else FULL,
        t,
        size,
        0,
        draft,
        mx.array(images),
        kv=kv,
        position=length,
    )
    if not local:
        assert calls[-1][0] == "attention_merge" and calls[0][1] > 1
    if t >= 8:
        assert calls[0][0] == "attention_tile"
    expected = []
    for b in range(t):
        pos = length + b
        first = max(0, pos - c.sliding_window + 1 - 2 * int(draft)) if local else 0
        last = max(pos + 1 - int(draft), images[pos])
        indices = np.arange(first, last) % size
        keys = np.repeat(k[indices], heads // kv, axis=1)
        values = np.repeat(v[indices], heads // kv, axis=1)
        logits = _bf(np.einsum("hd,shd->hs", q[b], keys))
        p = np.exp(logits.astype("d") - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        expected.append(_bf(np.einsum("hs,shd->hd", p, values)))
    np.testing.assert_allclose(
        np.asarray(got.astype(mx.float32)).reshape(t, heads, dim),
        expected,
        rtol=0.008,
        atol=2e-5,
    )


@pytest.mark.parametrize(
    "kind, position, offset, with_image",
    [
        (FULL, 0, 0, False),
        (FULL, 48, 5, False),
        (SLIDING, 0, 0, False),
        (SLIDING, 62, 3, False),
        (SLIDING, 62, 3, True),
    ],
)
def test_production_prefill_attention(kind, position, offset, with_image, monkeypatch):
    rng = np.random.default_rng(112)
    c = TextConfig(sliding_window=33)
    t, heads, dim = 16, c.num_attention_heads, c.dim(kind)
    kv = c.num_global_key_value_heads if kind == FULL else c.num_key_value_heads
    start = position + offset
    size = start + t if kind == FULL else 64
    q = rng.integers(-4, 5, (t, heads, dim)).astype("f") / 32
    k = rng.integers(-4, 5, (size, kv, dim)).astype("f") / 8
    v = rng.integers(-8, 9, (size, kv, dim)).astype("f") / 8
    stops = np.zeros(start + t + 3, "i")
    if with_image:
        stops[start + 2 : start + 7] = start + 7
        stops[start + 12 :] = len(stops)
    masks = []
    attend = mx.fast.scaled_dot_product_attention

    def trace(q, k, v, **kwargs):
        masks.append(kwargs["mask"])
        assert q.shape == (1, heads, t, dim)
        assert k.shape == v.shape and k.shape[1] == kv
        assert q.dtype == k.dtype == v.dtype == mx.bfloat16
        return attend(q, k, v, **kwargs)

    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", trace)
    actual = Transformer().attend(
        *[mx.array(x, mx.bfloat16) for x in (q, k, v)],
        mx.array([position], mx.uint32),
        c,
        kind,
        t,
        size,
        offset,
        False,
        mx.array(stops) if with_image else None,
        kv=kv,
        position=position,
    )
    assert len(masks) == 1
    if kind == FULL and start == 0:
        assert masks[0] == "causal"
    else:
        assert masks[0].dtype == mx.bool_ and masks[0].shape[:3] == (1, 1, t)
    expected = []
    for i, pos in enumerate(range(start, start + t)):
        left = max(0, pos - c.sliding_window + 1) if kind == SLIDING else 0
        indices = np.arange(left, max(pos + 1, stops[pos])) % size
        keys = np.repeat(k[indices], heads // kv, axis=1)
        values = np.repeat(v[indices], heads // kv, axis=1)
        scores = np.einsum("hd,shd->hs", q[i], keys).astype("d")
        prob = np.exp(scores - scores.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        expected.append(np.einsum("hs,shd->hd", prob, values))
    np.testing.assert_allclose(
        np.asarray(actual.astype(mx.float32)).reshape(t, heads, dim),
        expected,
        rtol=0.015,
        atol=0.003,
    )


def test_global_attention_chunked_queries_keep_absolute_positions():
    # Cross the temporary score limit without allocating a full production cache.
    t, start, dim = 512, 8192, 128
    c = TextConfig(
        num_attention_heads=1, num_global_key_value_heads=1, global_head_dim=dim
    )
    q = mx.zeros((t, dim), mx.bfloat16)
    k = mx.zeros((start + t, 1, dim), mx.bfloat16)
    v = mx.zeros_like(k)
    v[start:] = 1
    actual = Transformer().attend(
        q,
        k,
        v,
        mx.array([start], mx.uint32),
        c,
        FULL,
        t,
        c.max_position_embeddings,
        0,
        False,
        kv=1,
        position=start,
    )
    count = np.arange(1, t + 1)
    np.testing.assert_allclose(
        np.asarray(actual[:, 0].astype(mx.float32)), count / (start + count), rtol=0.01
    )


@pytest.mark.parametrize(
    "t, rows", [(64, 24), (128, 24), (255, 24), (256, 40), (512, 40)]
)
def test_grouped_prefill_matches_eight_row_experts(pack, t, rows, monkeypatch):
    rng = np.random.default_rng(33)
    with G4RuntimeMLX(pack) as model:
        tiles = []
        call = model.ops.call

        def trace(name, *args, **kwargs):
            if name == "grouped":
                tiles.append(kwargs.get("ROWS", 8))
            return call(name, *args, **kwargs)

        monkeypatch.setattr(model.ops, "call", trace)
        x = mx.array(rng.normal(size=(t, 64)), mx.bfloat16)
        # Include experts with several full tiles, a tail and no routes.
        logits = mx.array(rng.normal(size=(t, 80)), mx.bfloat16)
        ids, scales = model.ops.route(logits, mx.ones(80), t, 80, 8)

        def run(a, b):
            return model.ops.moe(model.bank, 0, x[a:b], ids[a:b], scales[a:b], b - a)

        small = mx.concatenate([run(i, min(i + 32, t)) for i in range(0, t, 32)])
        assert set(tiles) == {8}
        tiles.clear()
        assert mx.array_equal(run(0, t), small).item()
        assert tiles == [rows, rows]


def test_m1_threadgroup_limit(pack, monkeypatch):
    import inspect

    calls = []
    call = Ops.call
    default = inspect.signature(call).parameters["threads"].default

    def trace(self, name, *args, **kwargs):
        threads = kwargs.get("threads", default)
        assert 0 < threads <= 256, (name, threads)
        calls.append((name, threads))
        return call(self, name, *args, **kwargs)

    monkeypatch.setattr(Ops, "call", trace)
    with G4RuntimeMLX(pack, vision="4.0bpw") as model:
        model.prefill(list(range(32)), 128, image=[(4, 8, *image_probe())])
        for native in (False, True):
            for t in range(1, 6):
                model.block(list(range(t)), native=native)
        model.draft(3, model.block([2]).hidden, 4, native=False)
        mx.eval(rotate(mx.ones((1, 2816), mx.bfloat16)))
    assert {"fwht", "unpack_lm", "lm", "grouped", "attention"} <= {
        name for name, _ in calls
    }
    assert max(threads for _, threads in calls) == 256


def test_production_width_router_rounds_each_product():
    width = 2816
    rng = np.random.default_rng(190)
    x = _bf(rng.normal(size=(1, width)))
    scale = _bf(rng.uniform(0.5, 2.0, size=width))
    normalized = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(1e-6))
    expected = _bf(_bf(_bf(normalized) * scale) * np.float32(width**-0.5))
    combined = _bf(normalized * scale * np.float32(width**-0.5))
    assert not np.array_equal(expected, combined)
    got = Transformer().norm(
        mx.array(x, mx.bfloat16),
        1,
        width,
        1e-6,
        mx.array(scale, mx.bfloat16),
        width**-0.5,
    )
    np.testing.assert_array_equal(np.asarray(got.astype(mx.float32)), expected)


@pytest.mark.parametrize("k", [0, 32])
def test_mlx_nucleus_never_sorts_full_vocabulary(k, monkeypatch):
    from runtime_mlx.gemma4.generation import ProposalProbabilities

    size = 262144
    logits = mx.arange(size, dtype=mx.float32) / 64
    sampler = Sampler(temp=0.8, top_p=0.9, top_k=k, min_p=0.005, seed=7)
    reference = sampler.distribution(np.arange(size, dtype="f") / 64)
    sort = mx.argsort

    def small_sort(x, *args, **kwargs):
        assert x.shape[-1] <= k
        return sort(x, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(mx, "argsort", small_sort)
        m.setattr(np, "argsort", lambda *_a, **_kw: pytest.fail("host sort"))
        m.setattr(np, "argpartition", lambda *_a, **_kw: pytest.fail("host partition"))
        m.setattr(np, "asarray", lambda *_a, **_kw: pytest.fail("host copy"))
        p = sampler.distribution(logits)
        assert isinstance(p, mx.array)
        tokens = [sampler.sample(p) for _ in range(4)]
        keep, bonus = sampler.verify(
            tokens, ProposalProbabilities([p] * 4), mx.stack([logits] * 5)
        )
        assert keep == 4 and reference[bonus] > 0
    np.testing.assert_allclose(np.asarray(p), reference, rtol=2e-6, atol=1e-8)


def test_mlx_draft_retains_proposal_probabilities(pack):
    from runtime_mlx.gemma4.generation import ProposalProbabilities

    with G4RuntimeMLX(pack, drafter="assistant_q4") as model:
        output = model.prefill([2, 3, 4], 16)
        sampler = Sampler(temp=1, top_p=0.9, seed=27)
        with patch.object(
            sampler, "distribution", wraps=sampler.distribution
        ) as distributions:
            tokens, q = model.draft(6, output.hidden, 4, sampler=sampler)
            assert isinstance(q, ProposalProbabilities)
            assert all(
                isinstance(p, mx.array) and p[token].item() > 0
                for token, p in zip(tokens, q, strict=True)
            )
            target = model.block([6, *tokens])
            sampler.verify(tokens, q, target.logits)
            assert [x.args[0].shape for x in distributions.call_args_list] == [
                (256,)
            ] * 4 + [(5, 256)]
        reject = mx.array([[-1000.0, 0.0], [0.0, -1000.0]])
        assert sampler.verify(
            [0], ProposalProbabilities([mx.array([1.0, 0.0])]), reject
        ) == (0, 1)


def test_decoding_enforces_channel_mask_and_required_start(pack):
    logits = mx.array([1.0, 4.0, 12.0, 3.0])
    for temp in (0, 1):
        sampler = Sampler(temp=temp, top_p=0.1, blocked=2, seed=7)
        assert sampler.draw(logits) == 1
        assert sampler.verify([1], logits[None], mx.stack([logits, logits])) == (1, 1)
        assert logits[2].item() == 12.0
    with G4RuntimeMLX(pack) as model:
        assert list(model.generate([2, 3], max_tokens=1, force_token=48)) == [48]


@pytest.mark.parametrize("variant", DRAFTER_VARIANTS)
def test_streaming_native_assistant_without_embedding_table(pack, variant):
    if not supported():
        pytest.skip("requires native Metal 4")
    with G4RuntimeMLX(pack, "4gb", drafter=variant) as model:
        model.prefill([2, 5, 9], 128)
        hidden = model.verify_tokens([9, 4, 7]).hidden[1:2]
        position = model.cache.length
        submissions = 0
        with patch(
            "runtime_mlx.gemma4.native_m4._read_into",
            side_effect=AssertionError("loaded table"),
        ):
            for n in range(1, VERIFY_K + 1):
                tokens, scores = model.draft(15, hidden, n, native=False)
                actual, logits = model.draft(15, hidden, n)
                assert tokens == actual and mx.array_equal(logits, scores).item()
                assert model.embedding is None and model.native_error is None
                assert model.cache.length == position
                submissions += n
                assert model.runner.device.submissions == submissions
                assert len(model.runner.plans) == 1
        model.verify_tokens([15, *actual])
        assert model.runner.device.submissions == submissions
        assert model.embedding is None and 15 in model.rows


@pytest.mark.parametrize("width", [2112, 2816, 5632])
def test_native_production_affine_names(pack, width):
    """The tiny assistant otherwise only exercises the 64/128 quad kernels."""
    from runtime_mlx.gemma4.native_m4 import Plan, Runner

    if not supported():
        pytest.skip("requires native Metal 4")
    rng = np.random.default_rng(width)
    rows = 64
    p = {
        "shape": [rows, width],
        "codes": mx.array(rng.integers(1 << 32, size=(rows, width // 8), dtype="u4")),
        "scales": mx.array(rng.normal(size=(rows, width // 64)), mx.float32),
        "biases": mx.array(rng.normal(size=(rows, width // 64)), mx.float32),
    }
    x = mx.array(rng.normal(size=(1, width)), mx.bfloat16)
    expected = mx.quantized_matmul(
        x.astype(mx.float32),
        p["codes"],
        p["scales"],
        p["biases"],
        transpose=True,
        group_size=64,
        bits=4,
    ).astype(mx.bfloat16)
    with G4RuntimeMLX(pack) as model:
        model.reset(128)
        model.runner = Runner(model)
        plan = Plan(model.runner.device, model, 1)
        output = plan.affine(x, p, 1)
        plan.point("g4_hidden", [output, plan.dynamic("hidden")], rows, "a1[i]=a0[i];")
        plan.prepare(draft_depth=1)
        plan.outputs = {"hidden": ((1, rows), mx.bfloat16)}
        actual = plan.execute(model)["hidden"]
        assert mx.array_equal(actual, expected).item()


def test_resident_embedding_gathers_and_low_memory_fallback(pack):
    if not supported():
        pytest.skip("requires native Metal 4")
    with G4RuntimeMLX(pack, drafter="assistant_q4") as model:
        ids = [2, 8, 20]
        embeddings = model.embed(ids)
        output = model.prefill(ids, 40)
        info = mx.device_info()
        with patch.object(
            mx,
            "device_info",
            return_value={**info, "max_recommended_working_set_size": 1},
        ):
            fallback = model.draft(4, output.hidden, 1)
            assert model.embedding is None
            assert model.runner.device.submissions == 1
        actual = model.draft(4, output.hidden, 1)
        assert actual[0] == fallback[0]
        assert mx.array_equal(actual[1], fallback[1]).item()
        assert model.embedding is not None and not model.rows
        with patch(
            "os.pread", side_effect=AssertionError("reread resident embeddings")
        ):
            assert mx.array_equal(embeddings, model.embed(ids)).item()
            step = model.block(ids)
            assert model.runner.device.submissions == 3
            # A partial acceptance passes a nonzero-offset row back to the
            # assistant. Switching plans must leave the KV residency intact.
            warm = model.runner.device.residency()
            hidden = step.hidden[1:2]
            expected = model.draft(4, hidden, 1, native=False)
            actual = model.draft(4, hidden, 1)
            assert actual[0] == expected[0]
            assert mx.array_equal(actual[1], expected[1]).item()
            assert model.runner.device.residency() == warm
            model.cache.seek(len(ids))
            assert mx.array_equal(
                step.logits, model.block(ids, native=False).logits
            ).item()
            with pytest.raises(ValueError):
                model.embed([-1])


def test_native_attention_plan_tracks_history_length(pack):
    if not supported():
        pytest.skip("requires native Metal 4")
    with G4RuntimeMLX(pack) as model:
        model.reset(32768)
        for position in (4, 520, 16385):
            model.cache.seek(position)
            ref = model.block([3, 8], native=False)
            model.cache.seek(position)
            actual = model.block([3, 8])
            assert mx.array_equal(ref.logits, actual.logits).item()
        assert model.runner.device.submissions == 3
        assert len(model.runner.plans) == 3


def test_large_image_limit_and_chunk_splicing(pack, monkeypatch):
    from PIL import Image

    from runtime_mlx.gemma4.cache import CHUNK
    from runtime_mlx.gemma4.vision import prepare_image

    config = {"patch_size": 4, "pooling_kernel_size": 2, "max_soft_tokens": 560}
    n, pixels, positions = prepare_image(Image.new("RGB", (1000, 1000)), config)
    assert 0 < n <= CHUNK and pixels.shape[1] == positions.shape[1] == n * 4
    with G4RuntimeMLX(pack) as model:
        spans = [(13, 13 + n, pixels, positions), (15 + n, 19 + n, *image_probe())]
        prompt = [5] * 13 + [107] * n + [6, 7] + [107] * 4 + [8] * 22
        features = [
            mx.full((count, 64), i + 1, mx.bfloat16) for i, count in enumerate((n, 4))
        ]
        full = model.embed(prompt)
        ends = np.zeros(len(prompt), np.int32)
        for (left, right, _, _), rows in zip(spans, features, strict=True):
            full[left:right] = rows
            ends[left:right] = right
        model.reset(len(prompt) + 4)
        for start, stop in [(0, 13), (13, 13 + n), (13 + n, len(prompt))]:
            ref = model.block(
                prompt[start:stop],
                prefill=True,
                embeds=full[start:stop],
                images=mx.array(ends),
            )
        calls = []
        embedded = []
        embed = model.embed

        def encode(pixels, positions, variant):
            calls.append(len(positions[0]))
            return (features[len(calls) - 1],)

        def trace(ids):
            embedded.append(len(ids))
            return embed(ids)

        monkeypatch.setattr(model, "image_features", encode)
        monkeypatch.setattr(model, "embed", trace)
        got = model.prefill(prompt, len(prompt) + 4, chunk_size=16, image=spans)
        assert calls == [4 * n, 16]
        assert max(embedded) == n and sum(embedded) == len(prompt)
        np.testing.assert_allclose(
            np.asarray(got.logits), np.asarray(ref.logits), rtol=0.02, atol=0.05
        )


def test_affine_vision_matrix_requires_no_codebook(monkeypatch):
    from runtime_mlx.gemma4 import vision

    tower = vision.Vision.__new__(vision.Vision)
    tower.mode = "resident"
    tower.path = None
    tower.meta = {"config": {}, "packed": {"w": {"rate": "q4_g64", "shape": [2, 64]}}}
    tower.weights = {
        "w.codes": mx.zeros((2, 8), mx.uint32),
        "w.scales": mx.ones((2, 1), mx.bfloat16),
        "w.biases": mx.full((2, 1), 3, mx.bfloat16),
    }
    monkeypatch.setattr(vision, "vision_forward", lambda weight, *_: (weight("w"),))
    (actual,) = tower(*image_probe())
    assert mx.array_equal(actual, mx.full((2, 64), 3, mx.bfloat16)).item()
