"""Run the same retrieval contracts on each backend without importing the other framework."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from runtime_mlx._bounded_common import (
    Complements,
    _Replay,
    allocate_windows,
    bridge_gain,
    collect_peaks,
    dominant,
    exclude_seeds,
    first_seeds,
    numerical_links,
    propagate,
    repair,
    select_diverse_blocks,
    select_diverse_spans,
    trimmed_z_np,
)
from runtime_mlx.bounded_kv_config import (
    BOUNDED_HELP,
    BoundedKVConfig,
    depth_layer_groups,
    derive_role_replacements,
    format_replay_intervals,
    interleave_rankings,
    merge_intervals,
    orthogonal_rotation_np,
    parse_bounded_kv_config,
    split_prompt_for_top_query,
)


def check_adaptive_session(session, monkeypatch, *, opening):
    cfg = session.cfg
    question = [12, 13, 14, 15, 16, 17, 18]
    n = 3 * cfg.block_size + 157 if opening else 4369
    doc = np.random.default_rng(42).integers(8, 90, size=n).tolist()
    for i in range(5, n - 32, 31):
        doc[i : i + 2] = [2, 95]
    if opening:
        ids = [2, *question, *doc]
        options = {"explicit_query_end": len(question) + 1}
        # Only the inner tokenizer exposes the control IDs.
        tok = session.tokenizer
        session.tokenizer = SimpleNamespace(_tokenizer=tok, encode=tok.encode, bos_token_id=tok.bos_token_id)
    else:
        ids = doc + question
        options = {"explicit_query_start": n}
    prompt, stats = [], {}
    step = session._step

    def capture(cache, part, *, last):
        prompt.extend(part)
        return step(cache, part, last=last)

    monkeypatch.setattr(session, "_step", capture)
    assert len(list(session.stream_answer(ids, max_tokens=1, stats_out=stats, **options))) == 1
    assert stats["recall_triggered"] and 2 <= stats["recall_hops"] <= 3
    assert 0 < stats["recall_peaks"] <= 96
    windows = stats["recall_intervals"]
    assert windows and windows == merge_intervals(windows)
    assert all(0 <= lo < hi <= n for lo, hi in windows)
    assert stats["recall_spans"] == sorted({i // cfg.span_size for lo, hi in windows for i in range(lo, hi)})
    limit = cfg.readout_window - len(question) - 32
    replay = format_replay_intervals(doc, windows, [3], special_ids={2, 95}, role_replacements={})[:limit]
    assert prompt == ([3] if opening else []) + replay + question
    assert not {2, 95}.intersection(replay)
    assert 0 < len(replay) == stats["recall_tokens"] <= limit

    binary, keys = session.index, session.qk_index
    assert binary.span_size == keys.span_size == cfg.span_size
    assert binary.cold_ids.tolist() == doc
    assert binary.memory_bytes()["binary_index_bytes"] == 32 * n
    assert stats["cold_token_bytes"] == 4 * n
    # One packed vector and a half-precision scale per head and distinct key owner.
    per_token = sum(g * ((d * cfg.qk_bits + 7) // 8 + 2) for g, d, _ in (r.shape for r in keys.rotations.values()))
    assert stats["qk_index_bytes"] == n * per_token
    assert (
        stats["index_bytes"] == (32 + per_token) * n + stats["diverse_centroid_bytes"] + stats["reverse_anchor_bytes"]
    )
    if opening:
        reverse = session.reverse_index
        assert reverse.length == n and reverse._span_size == 32
        assert sum(x.shape[1] for x in reverse._maxima()) == (n + 31) // 32
        assert stats["reverse_anchor_bytes"] > 0
        for feedback in (False, True):
            blocks = session.retrieve_blocks(question, count=4, feedback=feedback)
            assert sorted(blocks) == [(i, min(n, i + 4096)) for i in range(0, n, 4096)]
    else:
        assert stats["reverse_anchor_bytes"] == 0
    assert len(list(session.stream_answer([8, 9], max_tokens=1, stats_out=stats))) == 1
    assert not stats["recall_triggered"] and stats["recall_intervals"] == []
    assert stats["recall_hops"] == stats["recall_peaks"] == stats["recall_tokens"] == 0


class RecallCases:
    def test_import_isolation(self):
        source = f"import sys, {self.backend.__name__}; assert '{self.other_framework}' not in sys.modules"
        subprocess.run([sys.executable, "-c", source], check=True, cwd=Path(__file__).resolve().parents[2])

    def test_modes_and_validation(self):
        for alias, bits, diverse in (("recall_qk", 1, True), ("recall_qk2", 2, True), ("recall_diverse", 0, True)):
            cfg = parse_bounded_kv_config(alias)
            assert cfg == parse_bounded_kv_config("bounded_" + alias)
            assert cfg.enable_recall and cfg.qk_bits == bits and cfg.diverse_blocks is diverse
            assert cfg.adaptive_recall == bool(bits)
            assert (cfg.micro_span, cfg.replay_budget) == (32, 3072)
            assert cfg.mode in BOUNDED_HELP and cfg.block_size == 4096 and cfg.block_centroids == 8
        for mode in ("bounded", "bounded_stream", "bounded_emeans", "recall", "recall_multihop", "recall_diverse"):
            assert not parse_bounded_kv_config(mode).adaptive_recall
        for field, value in (
            ("qk_bits", 3),
            ("qk_bits", -1),
            ("qk_bits", True),
            ("qk_depth", "half"),
            ("block_size", 0),
            ("block_size", 257),
            ("block_centroids", 0),
            ("block_centroids", 1.5),
            ("sink_skip", -1),
            ("sink_skip", False),
            ("adaptive_recall", 1),
            ("micro_span", 0),
            ("micro_span", 3),
            ("micro_span", True),
            ("micro_span", 32.0),
            ("replay_budget", 0),
            ("replay_budget", 4097),
            ("replay_budget", 3.5),
            ("replay_budget", False),
        ):
            with pytest.raises(ValueError, match=field):
                BoundedKVConfig(**{field: value})
        with pytest.raises(ValueError, match="micro_span"):
            replace(self.cfg, adaptive_recall=True)
        with pytest.raises(ValueError, match="replay_budget"):
            replace(self.cfg, adaptive_recall=True, micro_span=1)
        assert depth_layer_groups([0, 1, 1, 1], "upper_half") == {1: [2, 3]}
        assert depth_layer_groups([0, 1, 1, 1], "top_quarter") == {1: [3]}
        assert interleave_rankings([2, 1, 3], [2, 4, 1, 6], [4, 5], limit=6) == [2, 4, 5, 1, 6, 3]
        assert interleave_rankings([1, 1, 2], [], [1, 2], limit=5) == [1, 2]
        assert interleave_rankings([1], limit=0) == []

    def test_many_hits_and_masked_statistics(self):
        index = self.keys(parse_bounded_kv_config("recall_qk"))
        active = np.arange(512)
        hits = np.arange(10, 510, 25)
        x = np.zeros((2, 512), np.float32)
        x[0] = 7
        x[1, hits] = 8
        votes = index._robust_votes(self.array(x), active)
        assert votes.dtype == np.float32
        np.testing.assert_array_equal(np.flatnonzero(votes), hits)
        np.testing.assert_allclose(votes[hits], 82.14353, atol=1e-4, rtol=0)
        scores = trimmed_z_np(votes)
        eligible = np.ones(512, bool)
        seeds = first_seeds(scores, eligible, 8)
        assert seeds == [10, 35]
        peaks = collect_peaks([(scores, eligible)], seeds)
        assert list(peaks) == hits.tolist()
        for size in (0, 1):
            np.testing.assert_array_equal(index._robust_votes(self.array(x), active[:size]), np.zeros(size))

        masked = exclude_seeds(eligible, [2, 100, 310], 8)
        assert eligible.all() and masked.sum() == 512 - 11 - 17 - 17
        x.fill(0)
        x[:, ~masked] = 1e6
        x[1, 203] = 8
        kept = np.flatnonzero(masked)
        votes = index._robust_votes(self.array(x), kept)
        assert kept[votes.argmax()] == 203 and np.count_nonzero(votes) == 1
        np.testing.assert_array_equal(votes, index._robust_votes(self.array(x[:, masked]), np.arange(len(kept))))
        assert index._robust_votes(self.array(x), active)[203] == 0

    def test_trimmed_background_and_peak_priority(self):
        noise = np.tile(np.array([0, 0, 0, 1], np.float32), 128)
        noise[:20] = 3.5
        bg = noise[20:]
        expected = np.maximum((noise - bg.mean()) / bg.std(), 0)
        np.testing.assert_array_equal(trimmed_z_np(noise), expected)
        np.testing.assert_array_equal(trimmed_z_np(np.array([1.0, 3.0])), [0, 1])
        assert not trimmed_z_np(np.ones(16)).any()
        boundary = np.arange(81, dtype=np.float32)
        boundary[76:] += 100
        bg = boundary[:76]
        np.testing.assert_array_equal(trimmed_z_np(boundary), np.maximum((boundary - bg.mean()) / bg.std(), 0))

        eligible = np.arange(512) <= 400
        first, second, third = np.zeros((3, 512))
        first[10:290:10] = np.arange(60, 32, -1)
        first[[292, 300, 305, 310]] = [3.5, 3.0, 3.0, 2.9]
        second[320:355:5] = 8
        third[350:370:5] = 6
        seeds = first_seeds(first, eligible, 8)
        peaks = collect_peaks([(s, eligible) for s in (first, second, third)], seeds)
        assert list(peaks) == [10, 20, *range(320, 370, 5), 292, 300, *range(30, 210, 10)]
        assert peaks[350] == 8 and peaks[355] == 6
        windows, kept = allocate_windows(peaks, 32768)
        assert kept == 31 and sum(hi - lo for lo, hi in windows) + len(windows) - 1 <= 3072
        weak = np.zeros(512)
        weak[[20, 22, 40]] = [2, 1.9, 1.8]
        assert first_seeds(weak, eligible, 8) == [20]
        assert list(collect_peaks([(weak, eligible)], [20])) == [20, 40, 0, 3]

    def test_quadratic_window_growth_and_merging(self):
        centers = list(range(64, 1920, 120))
        peaks = dict.fromkeys(centers, 5.0)
        peaks[centers[8]] = 30.0
        windows, kept = allocate_windows(peaks, 65536)
        assert kept == len(windows) == 16
        start = centers[8] * 32
        lo, hi = windows[8]
        assert lo <= start - 28 and hi >= start + 700
        for i, c in enumerate(centers):
            if i != 8:
                assert windows[i] == (c * 32 - 28, c * 32 + 68)
        assert sum(b - a for a, b in windows) + len(windows) - 1 == 3072
        assert allocate_windows({50: 10}, 4096, budget_tokens=96 + 12 * 64) == ([(1380, 2244)], 1)
        assert allocate_windows({50: 10}, 4096, budget_tokens=95) == ([], 0)
        assert allocate_windows({0: 1, 3: 2}, 180) == ([(0, 180)], 2)
        assert merge_intervals([(40, 50), (7, 7), (20, 30), (10, 22)], gap=10) == [(10, 50)]

    def test_sanitized_replay_budget(self):
        cold = [9, 20, 11, 20, 9, 9, 20, 12, 20, 9, 10, 13, 9]
        intervals = [(11, 13), (3, 10), (0, 5)]
        assert format_replay_intervals(cold, intervals, [20], special_ids={9}) == [11, 20, 12, 20, 13]
        assert format_replay_intervals(cold, intervals, [20]) == cold[:10] + [20, 13, 9]
        assert format_replay_intervals([9, 9], [(0, 2)], [20], special_ids={9}) == []
        cold = [10, 9] * 2048

        def measure(windows):
            return len(format_replay_intervals(cold, windows, [20, 21], special_ids={9}))

        windows, _ = allocate_windows({50: 10}, len(cold), separator_tokens=2, measure=measure)
        assert windows == [(1060, 3076)] and measure(windows) == 3022

    @pytest.mark.parametrize("strength,hops", [(2.97, 2), (3.0, 3)])
    def test_adaptive_hop_queries_and_masks(self, strength, hops, monkeypatch):
        session = self.session("gemma", parse_bounded_kv_config("recall_qk"))
        cold = np.arange(100, 100 + 128 * 32)
        seeds, bridges = [8, 20], [60, 80, 100]
        for c in seeds + bridges:
            cold[c * 32 : c * 32 + 2] = [3, 4]
        session.index = SimpleNamespace(cold_ids=cold, sink_skip=4, project=lambda x: x)
        session.reverse_index = self.reverse(session.cfg)
        masks, queries, conditioned = [], [], []

        def score(dense, heads, eligible, *, include_reverse=False, span_size=None):
            if span_size == 128:
                assert not include_reverse
                np.testing.assert_array_equal(eligible, masks[-1].reshape(-1, 4).any(1))
                return np.zeros(len(eligible))
            assert include_reverse == (not masks)
            masks.append(eligible.copy())
            curve = np.zeros(128)
            if len(masks) == 1:
                curve[[*seeds, 40, 50]] = [12, 11, 10, 9]
            elif len(masks) == 2:
                curve[bridges] = strength
            else:
                curve[110] = 9
            return curve

        monkeypatch.setattr(session, "_field", lambda cache: SimpleNamespace(n=512))
        monkeypatch.setattr(session, "_score_adaptive_hop", score)
        monkeypatch.setattr(session, "_query", lambda ids: (queries.append(ids), None))
        monkeypatch.setattr(session, "_query_with_cache", lambda ids: (conditioned.append(ids), None))
        intervals, spans, meta = session._retrieve_adaptive(None, None, [12, 13], [20], {3, 4}, 3072)
        assert meta["recall_hops"] == len(masks) == hops
        assert len(queries) == hops - 1 and meta["recall_intervals"] == intervals
        assert conditioned == [[12, 13], *queries]
        assert spans == sorted({i // 256 for lo, hi in intervals for i in range(lo, hi)})
        np.testing.assert_array_equal(masks[0], np.arange(128) < 112)
        np.testing.assert_array_equal(masks[1], exclude_seeds(masks[0], seeds, 8))
        if hops == 3:
            np.testing.assert_array_equal(masks[2], exclude_seeds(masks[1], bridges, 8))
        for i, ids in enumerate(queries):
            expected = []
            for c in seeds if i == 0 else seeds + bridges:
                expected.extend(cold[c * 32 - 40 : c * 32])
                expected.extend([20, 20])
                expected.extend(cold[c * 32 + 2 : c * 32 + 88])
                expected.append(20)
            assert ids == expected + [12, 13]

    def test_opening_signal_fusion(self, monkeypatch):
        cfg = parse_bounded_kv_config("recall_qk2")
        session = self.session("gemma", cfg)
        reverse = session.reverse_index = self.reverse(cfg)
        k = np.zeros((1, 5, 8), np.float32)
        k[0, 4, 0] = 1
        q = np.zeros((1, 2047, 8), np.float32)
        q[0, 41 * 32 + 4, 0] = 10
        reverse.set_anchors(self.array(k))
        for chunk in np.split(q, [13, 44, 1317], axis=1):
            reverse.append(self.array(chunk))
        assert reverse._span_size == 32 and reverse.length == 2047
        assert sum(page.shape[1] for page in reverse._maxima()) == 64
        eligible = np.arange(64) != 5
        active = np.flatnonzero(eligible)
        res = np.arange(64, dtype=np.float32)
        key = res[::-1]
        monkeypatch.setattr(session.index, "robust_votes", lambda q, a, **kw: res[a])
        monkeypatch.setattr(session.qk_index, "robust_votes", lambda q, a, **kw: key[a])
        a, b = trimmed_z_np(res[active]), trimmed_z_np(key[active])
        c = trimmed_z_np(reverse.robust_votes(active))
        scores = session._score_adaptive_hop(None, None, eligible, include_reverse=True)
        assert scores.argmax() == 41 and scores[5] == 0
        np.testing.assert_array_equal(scores[active], (a + b + c) / 3 + 0.5 * np.maximum(np.maximum(a, b), c))
        followup = session._score_adaptive_hop(None, None, eligible)
        np.testing.assert_array_equal(followup[active], 0.5 * (a + b) + 0.5 * np.maximum(a, b))
        session.qk_index = None
        single = session._score_adaptive_hop(None, None, eligible)
        np.testing.assert_array_equal(single[active], 1.5 * a)

    @pytest.mark.parametrize("arch", ["gemma", "qwen"])
    def test_conditioned_query_reads_only_its_fork(self, arch):
        session = self.session(arch, replace(self.cfg, qk_bits=2, prefill_chunk=5))
        session.archive(list(range(8, 78)), chunk_size=7)
        session.archive([12], chunk_size=1)
        session._finalize()
        cache = session.cache

        def tensors(x):
            if isinstance(x, dict):
                x = list(x.values())
            if isinstance(x, (list, tuple)):
                for item in x:
                    yield from tensors(item)
            elif hasattr(x, "dtype") and hasattr(x, "shape"):
                yield np.asarray(x).tobytes()

        def snapshot():
            fields = [
                (
                    f.length,
                    f.n,
                    f.offset,
                    f.first,
                    f.decode_limit,
                    id(f.gist),
                    id(f.tape),
                    [np.asarray(x).tobytes() for x in f.state],
                )
                for f in session._fields(cache)
            ]
            layers = getattr(getattr(cache, "cache", None), "layers", cache)
            native = [list(tensors(vars(layer))) for layer in layers]
            return (
                fields,
                native,
                session.archived_ids.copy(),
                session.index.cold_ids.tobytes(),
                session.index.memory_bytes(),
                session.qk_index.memory_bytes(),
            )

        before = snapshot()
        ids = list(range(18, 34))
        expected = session._fork()
        observed = session._observe(queries=True, keys=False)
        chunks = [session._capture_chunk(expected, ids[i : i + 5], observed) for i in range(0, len(ids), 5)]
        hidden, heads = session._query_with_cache(ids)
        assert heads.keys() == observed.q.keys() and len(heads) == 2
        for got, parts in zip(hidden, zip(*chunks, strict=True), strict=True):
            np.testing.assert_array_equal(np.asarray(got), np.concatenate([np.asarray(p) for p in parts]))
        for i, q in heads.items():
            np.testing.assert_array_equal(np.asarray(q), np.asarray(observed.q[i]))
        # Also exercise a one-token tape and a continuation longer than the readout window.
        for tokens in ([12], ids * 5):
            hidden, heads = session._query_with_cache(tokens)
            assert all(len(x) == len(tokens) and np.isfinite(np.asarray(x)).all() for x in hidden)
            assert all(q.shape[1] == len(tokens) for q in heads.values())
        assert session.cache is cache and snapshot() == before

    def test_role_probes_and_sanitization(self):
        class Template:
            bos_token_id = 1
            all_special_ids = (1, 11, 13)
            calls = 0

            def __init__(self):
                self.added_tokens_decoder = {12: SimpleNamespace(special=True), 14: SimpleNamespace(special=False)}

            def apply_chat_template(self, messages, **kwargs):
                assert not kwargs["add_generation_prompt"] and kwargs["enable_thinking"]
                self.calls += 1
                return {"input_ids": [[1, 11, 30, 31, 13, 12, 40, 14, 13]]}

            def encode(self, text, **kwargs):
                return {"A": [30, 31], "B": [40], "\n": [3], "\n[user]\n": [3, 4, 3], "\n[assistant]\n": [3, 5, 3]}[
                    text
                ]

        tok = Template()
        session = self.session("gemma", parse_bounded_kv_config("recall_qk"))
        session.tokenizer = SimpleNamespace(_tokenizer=tok)
        roles = session._role_replacements()
        assert roles == {1: [3], 11: [3, 4, 3], 12: [3, 5, 3], 13: [3], 14: [3]}
        session.reset()
        assert session._role_replacements() == roles and tok.calls == 1
        cold = [11, 30, 13, 12, 40, 14, 50, 11, 60, 15]
        actual = format_replay_intervals(cold, [(7, 10), (0, 6)], [3], special_ids={15}, role_replacements=roles)
        assert actual == [3, 4, 3, 30, 3, 3, 5, 3, 40, 3, 3, 3, 4, 3, 60, 3]
        shared = Template()
        shared.apply_chat_template = lambda *args, **kwargs: [1, 11, 4, 30, 31, 13, 11, 5, 40, 13]
        session.tokenizer = shared
        assert session._role_replacements() == {1: [3], 11: [3], 13: [3]}
        shared.apply_chat_template = lambda *args, **kwargs: [1, 11, 13]
        assert derive_role_replacements(shared) == derive_role_replacements(object()) == {}
        tok.all_special_ids = [1, 3, 11, 13]
        assert derive_role_replacements(tok) == {}

    def test_contrast_and_tapered_placement(self):
        mask = np.ones(256, bool)
        reference, updated = np.zeros((2, len(mask)))
        reference[[10, 40]] = 10
        updated[[10, 11, 60]] = 10
        gain = bridge_gain(reference, updated, mask)
        np.testing.assert_allclose(gain[[10, 11, 60]], [5.5, 9.525, 17])
        np.testing.assert_array_equal(bridge_gain(reference, updated, ~mask), updated)
        scores = np.zeros(256)
        ranked = [64, 14, 156, 220]
        scores[ranked] = [20, 8, 7, 6]
        hops = [(scores, mask)]
        assert dominant(hops, ranked, 8192, 3072, 1) == [(224, 2624), (4952, 5064), (7000, 7112)]
        scores[6:22] = 6
        assert dominant(hops, ranked, 8192, 3072, 1) == [(0, 2400), (4952, 5064), (7000, 7112)]
        assert dominant(hops, ranked, 8192, 160, 1) == [(1995, 2155)]

    def test_rare_sequences_and_two_hop_repair(self):
        ids = np.arange(2048, dtype=np.int32) + 110000
        ids[640:644] = ids[128:132]
        ids[1280:1284] = ids[648:652]
        ids[1600:1604] = ids[1540:1544]  # Near duplicates must not form a long-range link.
        ctx = _Replay(ids, ids[128:132].tolist(), [7], set(), {})
        mask = np.ones(64, bool)
        strength = np.zeros(64)
        strength[[4, 20, 50]] = 1
        with np.errstate(over="raise"):
            direct, links = numerical_links(ctx, mask, strength)
        assert np.flatnonzero(direct).tolist() == [4, 20] and direct[4] == 4
        assert not links[50] and [b for b, _ in links[20]] == [4, 40]
        first = propagate(np.eye(64)[4], links, mask)
        assert first[40] == 0
        assert propagate(first, links, mask)[40] == pytest.approx(6.48)
        strength[50] = 0
        initial = [(100, 196)]
        hops = [(strength * 6, mask)]
        assert repair(ctx, initial, hops, 120) == initial
        assert repair(ctx, initial, hops, 205) == [*initial, (616, 704)]
        assert repair(ctx, initial, hops, 300) == [*initial, (616, 704), (1256, 1344)]

    @pytest.mark.parametrize("budget,window", [(99, 256), (256, 256), (28, 28)])
    def test_strict_replay_limit(self, budget, window):
        cfg = replace(parse_bounded_kv_config("recall_qk2"), readout_window=window, replay_budget=budget)
        session = self.session("gemma", cfg)
        session.tokenizer.convert_tokens_to_ids = lambda token: 95
        question = list(range(11, 21))
        suffix = [95, 18, 22]
        doc = np.random.default_rng(15).integers(8, 90, 1359).tolist()
        stats = {}
        stream = session.stream_answer(
            doc + question + suffix, explicit_query_start=len(doc), max_tokens=1, stats_out=stats
        )
        assert len(list(stream)) == 1
        cap = min(budget, max(0, window - len(question) - len(suffix) - 32))
        assert stats["recall_triggered"] and stats["recall_tokens"] <= cap
        assert bool(stats["recall_tokens"]) == bool(cap)

    def test_short_document_and_custom_resolution(self, monkeypatch):
        cfg = replace(self.cfg, adaptive_recall=True, micro_span=1, qk_bits=1, replay_budget=48, readout_window=96)
        session = self.session("gemma", cfg)
        stats = {}
        doc, query = list(range(10, 24)), [13, 14]
        with monkeypatch.context() as guard:
            guard.setattr(session, "_query", lambda ids: pytest.fail("unnecessary query for a short document"))
            guard.setattr(session, "_query_with_cache", lambda ids: pytest.fail("unnecessary cache read"))
            stream = session.stream_answer(doc + query, explicit_query_start=len(doc), max_tokens=1, stats_out=stats)
            assert len(list(stream)) == 1
            # The first four tokens are masked and the remaining ten are still exact.
            assert stats["recall_intervals"] == [] and stats["recall_tokens"] == 0
            doc.append(24)
            stream = session.stream_answer(doc + query, explicit_query_start=len(doc), max_tokens=1, stats_out=stats)
            assert len(list(stream)) == 1
            assert stats["recall_intervals"] == [(0, len(doc))] and stats["recall_hops"] == 0
        doc += list(range(25, 90))
        stream = session.stream_answer(doc + query, explicit_query_start=len(doc), max_tokens=1, stats_out=stats)
        assert len(list(stream)) == 1
        assert stats["recall_hops"] >= 1 and stats["recall_tokens"] <= cfg.replay_budget

    def test_crowded_matches_use_fine_bridges(self, monkeypatch):
        session = self.session("qwen", parse_bounded_kv_config("recall_qk"))
        session.index = SimpleNamespace(cold_ids=np.arange(8191), sink_skip=4)
        scans, queries = [], []

        def score(dense, heads, mask, *, span_size=32, soft=False, include_reverse=False):
            scans.append((span_size, soft))
            curve = np.zeros(len(mask), np.float32)
            curve[5::6] = 10
            return curve * mask

        def query(ids, *, conditioned=False):
            queries.append((conditioned, len(ids)))
            return None, None

        monkeypatch.setattr(session, "_score_adaptive_hop", score)
        monkeypatch.setattr(session, "_project_query", query)
        windows, _, meta = session._retrieve_adaptive(None, None, [11], [3], set(), 3072)
        assert scans[:2] == [(32, False), (128, False)]
        assert scans.count((16, True)) == 3 and scans.count((32, True)) == 7
        assert queries[0] == (True, 1) and len(queries) == 6
        assert all(not cached and size <= 193 for cached, size in queries[1:])
        assert 32 < meta["recall_peaks"] <= 96
        assert sum(hi - lo for lo, hi in windows) + len(windows) - 1 <= 3072

    def _adaptive_archive(self, mode, diffuse):
        """Feed both devices the same sign codes, scalar keys and query vectors."""
        cfg = replace(parse_bounded_kv_config(mode), diverse_blocks=False)
        eye = np.eye(cfg.bits, dtype=np.float32)
        p = self.backend.Projection(0, self.array(eye[0] * 0), self.array(eye))
        session = self.session("gemma", cfg, (p, p))
        session.qk_index = self.keys(cfg)
        n = 4205
        x = -np.ones((n, cfg.bits), np.float32)
        k = np.zeros((1, n, 1), np.float16)
        if not diffuse:
            x[1347] = 1
            k[0, 1347] = 1
        session.index.append(range(n), (self.array(x), self.array(x)))
        session.qk_index.append(self.array(k))
        dense = (self.array(eye[:1]),) * 2
        heads = self.array(np.ones((1, 1, 1), np.float16))
        before = session.index.memory_bytes(), session.qk_index.memory_bytes()
        votes = []
        for width in (16, 32, 128):
            active = np.arange((n + width - 1) // width)
            for soft in (False, True):
                for index, queries in ((session.index, dense), (session.qk_index, heads)):
                    v = index.robust_votes(queries, active, span_size=width, soft=soft)
                    assert v.dtype == np.float32 and v.shape == active.shape
                    assert np.flatnonzero(v).tolist() == ([] if diffuse else [1347 // width])
                    votes.append(v)
        calls = []

        def project(tokens, *, conditioned=False):
            calls.append((conditioned, tokens))
            return dense, heads

        session._project_query = project
        intervals, _, meta = session._retrieve_adaptive(dense, heads, [21, 22], [3], {2, 95}, 3072, repair_limit=4050)
        assert before == (session.index.memory_bytes(), session.qk_index.memory_bytes())
        assert intervals and meta["recall_intervals"] == intervals
        if diffuse:
            assert [cached for cached, _ in calls] == [True] + [False] * 5
            assert all(len(tokens) <= 194 and tokens[-2:] == [21, 22] for _, tokens in calls)
            assert 32 < meta["recall_peaks"] <= 96
        else:
            assert any(lo <= 1347 < hi and hi - lo >= 2400 for lo, hi in intervals)
        return votes, intervals

    @pytest.mark.parametrize("mode", ["recall_qk", "recall_qk2"])
    @pytest.mark.parametrize("diffuse", [False, True])
    def test_adaptive_archive(self, mode, diffuse):
        self._adaptive_archive(mode, diffuse)

    @pytest.mark.parametrize("bits", [1, 2])
    @pytest.mark.parametrize("owners,heads,width,cost", [(3, 1, 384, (150, 294)), (8, 4, 192, (832, 1600))])
    def test_key_bytes(self, bits, owners, heads, width, cost):
        cfg = BoundedKVConfig(qk_bits=bits, calibration_tokens=9)
        # Shared query layers must not duplicate the last owner's keys.
        idx = self.keys(cfg, [*range(owners), owners - 1, owners - 1])
        x = np.random.default_rng(42).standard_normal((owners, heads, 9, width)).astype(np.float16)
        idx.append(self.array(x))
        assert idx.memory_bytes()["qk_index_bytes"] == 9 * cost[bits - 1]
        codes, scales = idx._pages[0][0]
        assert np.asarray(codes).dtype == np.uint8 and np.asarray(scales).dtype == np.float16

    @pytest.mark.parametrize("bits", [1, 2])
    def test_causal_key_pages_and_dot_products(self, bits):
        rng = np.random.default_rng(42)
        cfg = BoundedKVConfig(qk_bits=bits, span_size=64)
        idx = self.keys(cfg)
        x = rng.standard_normal((1, 4225, 192)).astype(np.float16)
        x[:, :4] = 100
        idx.append(self.array(x[:, :1023]))
        assert idx._buffered == 1023 and not idx.means
        idx.append(self.array(x[:, 1023:1024]))
        assert not idx._pending and idx._buffered == 0
        mean = x[:, 4:1024].astype(np.float32).mean(1, keepdims=True)
        np.testing.assert_allclose(np.asarray(idx.means[0]), mean, atol=2e-6)
        idx.append(self.array(x[:, 1024:4096]))
        page = idx._pages[0][0]
        idx.append(self.array(x[:, 4096:]))
        assert idx._pages[0][0] is page and len(idx._pages[0]) == 2
        np.testing.assert_allclose(np.asarray(idx.means[0]), mean, atol=2e-6)
        rotation = orthogonal_rotation_np(192, 0)
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(192), atol=1e-6)
        # Compare inner products on held-out noisy matches and unrelated keys.
        truth = x[0, 4096:] - mean[0]
        query = truth[:32] + rng.standard_normal((32, 192)).astype(np.float32)
        decoded = np.asarray(idx._unpack(*idx._pages[0][1], bits, 192))[0].astype(np.float32)
        exact = query @ truth.T
        approx = (query @ rotation) @ decoded.T
        assert np.corrcoef(exact.ravel(), approx.ravel())[0, 1] > (0.78 if bits == 1 else 0.94)
        mask = np.ones(67, bool)
        mask[2:5] = False
        scores = np.asarray(idx.score_spans(self.array(query[None]), mask))
        assert scores.argmax() == 64 and not scores[2:5].any() and np.isfinite(scores).all()

    def test_all_positions_masked(self):
        cfg = BoundedKVConfig(qk_bits=1, span_size=2)
        index = self.keys(cfg)
        x = self.array(np.ones((1, 3, 8), np.float32))
        index.append(x)
        np.testing.assert_array_equal(np.asarray(index.score_spans(x, np.ones(2, bool))), [0, 0])

    @pytest.mark.parametrize("mode", ["recall_qk", "recall_qk2"])
    def test_shared_owner_votes_stream_before_rotation(self, mode, monkeypatch):
        rng = np.random.default_rng(102)
        cfg = parse_bounded_kv_config(mode)
        owners = [0, 1, 1]
        index = self.keys(cfg, owners)
        fine = self.keys(replace(cfg, span_size=cfg.micro_span), owners)
        keys = self.array(rng.standard_normal((2, 1, 1025, 16)).astype(np.float16))
        queries = self.array(rng.standard_normal((3, 4, 137, 16)).astype(np.float16))
        index.append(keys)
        fine.append(keys)
        active = np.arange(32)
        expected = fine._robust_votes(fine._span_maxima(queries), active)
        before = index.memory_bytes()
        batches = []
        rotate = index._rotate

        def record(q, matrix):
            batches.append(q.shape[1])
            return rotate(q, matrix)

        monkeypatch.setattr(index, "_rotate", record)
        votes = index.robust_votes(queries, active, span_size=cfg.micro_span)
        assert sum(batches) == 3 * 4 * 137 and max(batches) < 4 * 137
        np.testing.assert_allclose(votes, expected, rtol=2e-6, atol=1e-4)
        assert index.memory_bytes() == before and index.span_size == cfg.span_size

    def test_reverse_anchor_span_boundaries(self):
        cfg = BoundedKVConfig(span_size=8)
        idx = self.reverse(cfg, [0, 0], scales=[1, 0.5])
        k = np.zeros((1, 7, 8), np.float32)
        k[:, :4, 0] = 100
        k[:, 4:, 1] = 1
        q = np.zeros((2, 4, 27, 8), np.float32)
        q[:, :, 2, 0] = 100
        q[:, :, 19, 1] = 10
        idx.set_anchors(self.array(k))
        assert idx.anchors[0].shape == (1, 3, 8)
        for part in np.split(q, [3, 6, 11, 19, 24], axis=2):
            idx.append(self.array(part))
        assert idx.length == 27
        assert np.asarray(idx.score_spans(np.ones(4, bool))).argmax() == 2
        assert idx.memory_bytes()["reverse_anchor_bytes"] == 2 * (3 * 8 + 2 * 4 * 3 * 4)
        empty = self.reverse(cfg)
        empty.set_anchors(self.array(k), query_prefix_skip=7)
        empty.append(self.array(q[0]))
        assert empty.score_spans([True]) is None and empty.memory_bytes()["reverse_anchor_bytes"] == 0

    @pytest.mark.parametrize("arch", ["gemma", "qwen"])
    @pytest.mark.parametrize("bits", [0, 2])
    def test_opening_prefill_is_reused(self, arch, bits, monkeypatch):
        cfg = replace(self.cfg, qk_bits=bits, block_size=12, diverse_blocks=True, hops=(1,))
        session = self.session(arch, cfg)
        ids = list(range(8, 68))
        stats = {}

        def answer(n):
            return list(
                session.stream_answer(ids, explicit_query_end=n, max_tokens=2, stats_out=stats, prefill_chunk=5)
            )

        monkeypatch.setattr(session, "_query_hidden", lambda *a: pytest.fail("extra question pass"))
        first = answer(7)
        assert len(first) == 2 and session.index.cold_ids.tolist() == ids[7:]
        assert stats["prompt_cached_tokens"] == 0 and stats["reverse_anchor_bytes"] > 0
        assert bool(stats["qk_index_bytes"]) == bool(bits)
        assert session.index.sink_skip == 0 and session.reverse_index.length == len(ids) - 7
        assert stats["index_bytes"] == (len(ids) - 7) * 32 + sum(
            stats[name] for name in ("diverse_centroid_bytes", "qk_index_bytes", "reverse_anchor_bytes")
        )
        recent = session._field(session.cache).n
        starts = np.arange(session.index.spans) * cfg.span_size
        mask = (starts < len(ids) - 7 - recent) | (starts + cfg.span_size > len(ids) - 7)
        best = np.asarray(session.reverse_index.score_spans(mask)).argmax()
        assert stats["recall_spans"] == [best]
        assert answer(7) == first and stats["prompt_cached_tokens"] == len(ids)
        ids.extend([70, 71])
        answer(7)
        assert stats["prompt_cached_tokens"] == len(ids) - 2
        assert session.reverse_index.length == len(ids) - 7
        answer(4)
        assert stats["prompt_cached_tokens"] == 0 and stats["reverse_anchor_bytes"] == 0
        ids[:] = ids[:10]
        answer(4)
        assert not stats["recall_triggered"] and stats["index_bytes"] == 0
        with pytest.raises(ValueError, match="only one"):
            list(session.stream_answer(ids, explicit_query_start=1, explicit_query_end=3, max_tokens=1))
        for n in (0, -1, len(ids)):
            with pytest.raises(ValueError, match="anchor_end"):
                split_prompt_for_top_query(ids, session.tokenizer, anchor_end=n)

    @pytest.mark.parametrize("arch", ["gemma", "qwen"])
    def test_stateless_query_matches_prefill(self, arch):
        session = self.session(arch, replace(self.cfg, qk_bits=1))
        ids = [2, 8, 9, 10, 11, 12]
        observed = session._observe(queries=True, keys=True)
        cached = session._archive_step(ids, observed)
        hidden, heads = session._query(ids[1:])
        assert len(observed.k) == (1 if arch == "gemma" else 2)
        assert len(heads) == len(observed.q) == 2
        for i, q in heads.items():
            np.testing.assert_allclose(np.asarray(q), np.asarray(observed.q[i][:, 1:]), atol=1e-5)
        for x, y in zip(hidden, cached, strict=True):
            np.testing.assert_allclose(np.asarray(x), np.asarray(y[1:]), atol=1e-5)

    @pytest.mark.parametrize("arch", ["gemma", "qwen"])
    def test_one_pass_and_multihop(self, arch, monkeypatch):
        cfg = replace(self.cfg, qk_bits=1, qk_depth="top_quarter", hops=(3, 2), diverse_blocks=True, block_size=12)
        session = self.session(arch, cfg)
        calls = []
        original = session._query_hidden

        def capture(ids, observe=None):
            calls.append((len(ids), observe is not None))
            return original(ids, observe)

        monkeypatch.setattr(session, "_query_hidden", capture)
        stats = {}
        ids = list(range(8, 80))
        list(session.stream_answer(ids, max_tokens=1, stats_out=stats, prefill_chunk=7))
        assert calls == [(4, True)]
        assert len(session.qk_index._pages) == 1
        assert len(stats["recall_spans"]) == 5 and stats["recall_spans"] == sorted(set(stats["recall_spans"]))
        blocks = session.retrieve_blocks([30, 31], count=3, feedback=True)
        assert len(set(blocks)) == 3 and all(0 <= a < b <= len(ids) - 4 for a, b in blocks)
        assert calls[1] == (2, True)
        for j, (a, b) in enumerate(blocks[:-1], 2):
            added = calls[j][0] - calls[j - 1][0]
            assert not calls[j][1] and added in (cfg.span_size, (b - a) % cfg.span_size) and added > 0
        assert session._field(session.cache).length == len(ids) - 4

    def test_orthogonal_blocks_and_span_relevance(self, monkeypatch):
        cfg = BoundedKVConfig(enable_recall=True, diverse_blocks=True)
        eye = np.eye(cfg.bits, dtype=np.float32)
        projections = tuple(self.backend.Projection(i, self.array(eye[0] * 0), self.array(eye)) for i in (0, 1))
        session = self.session("gemma", cfg, projections)
        index = session.index
        # Three copies of the same facet, two equally relevant new ones and a distractor.
        for i in (1, 1, 1, 2, 3, 4):
            x = np.tile(eye[i] + (eye[0] if i != 4 else -eye[0]), (cfg.block_size, 1))
            if not index.spans:
                x[:4] = eye[7]
            for part in np.split(x, [777]):
                index.append([10 + i] * len(part), (self.array(part), self.array(part)))
        assert index.centers.shape == (2, 6, 8, 128) and index.centers.dtype == np.float16
        assert index.memory_bytes()["diverse_centroid_bytes"] == 6 * cfg.block_size
        assert not index.centers[:, 0, :, 7].any()
        q = (self.array(eye[:1]),) * 2
        mask = np.ones(index.spans, bool)
        demand, scores, query = index.demand(q, mask)
        space = Complements(index.centers, query)
        space.add(0)
        np.testing.assert_allclose(space.novelty()[:5], [0, 0, 0, 1, 1], atol=1e-5)
        assert select_diverse_blocks(*demand, index.centers, query, count=3) == [0, 3, 4]
        options = {"span_size": cfg.span_size, "block_size": cfg.block_size, "count": 3, "eligible": mask}
        spans = select_diverse_spans(scores, *demand, index.centers, query, **options)
        assert [s // 16 for s in spans] == [0, 3, 4]
        concentrated = np.full_like(scores, 1e-6)
        concentrated[:3] = 1
        assert select_diverse_spans(concentrated, *demand, index.centers, query, **options) == [0, 1, 2]

        def hidden(ids, observe=None):
            x = np.tile(eye[0] + (len(ids) - 1) * 1e-4 * eye[5], (len(ids), 1))
            return (self.array(x),) * 2

        monkeypatch.setattr(session, "_query_hidden", hidden)
        for feedback in (False, True):
            blocks = session.retrieve_blocks([9], count=3, feedback=feedback)
            assert [a // cfg.block_size for a, _ in blocks] == [0, 3, 4]
