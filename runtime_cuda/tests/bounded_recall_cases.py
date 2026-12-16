"""Run the same retrieval contracts on each backend without importing the other framework."""

import math
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import replace
from itertools import combinations, pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from runtime_mlx._bounded_common import (
    Complements,
    Edges,
    FastNgramIndex,
    StructureIndex,
    TurnRoleIndex,
    _compress,
    _normalize_evidence,
    _peaks,
    _Replay,
    allocate_windows,
    bridge_gain,
    collect_peaks,
    dominant,
    exclude_seeds,
    first_seeds,
    propagate,
    repair,
    select_diverse_blocks,
    select_diverse_spans,
    trimmed_z_np,
)
from runtime_mlx.bounded_kv_config import (
    BOUNDED_HELP,
    BoundedKVConfig,
    TurnHeaders,
    depth_layer_groups,
    derive_role_replacements,
    format_replay_intervals,
    interleave_rankings,
    is_bounded_kv_mode,
    merge_intervals,
    orthogonal_rotation_np,
    parse_bounded_kv_config,
    split_prompt_for_top_query,
)

ADAPTIVE_MODES = ("recall_qk", "recall_qk2", "recall_qk_8k", "recall_qk2_8k")
PQ_MODES = ("bounded_recall_pq", "bounded_recall_pq_8k")
XL_MODE = "bounded_recall_pq_16k"
TINY_XL = replace(
    parse_bounded_kv_config(XL_MODE),
    anchor=2,
    gist=4,
    window=6,
    bridge=4,
    span=4,
    readout_window=64,
    replay_budget=48,
    query_tail_tokens=4,
    calibration_tokens=36,
    qk_pq_centroids=16,
)


def check_exact_turn(session, native_step, equal):
    """Compare all eight decisions at the trained boundary, including the prefill logits."""
    prompt = [2, *range(8, 47)]
    stats = {}
    branch, actual = session._prepare(prompt, stats, max_tokens=8, explicit_query_end=5, prefill_chunk=3)
    assert not hasattr(branch, "fields")
    if isinstance(branch, list):
        assert not list(session._fields(branch))
    assert not session.archived_ids and session._structure_index is None
    assert stats["kv_bytes"] == session._memory(branch) > 0
    expected_tokens = []
    for i in range(8):
        if i:
            actual = session._step_exact(branch, expected_tokens[-1:])
        expected = native_step(expected_tokens[-1:] if i else prompt)
        assert equal(actual, expected)
        expected_tokens.append(int(expected.argmax().item()))
    tokens = list(session.stream_answer(prompt, max_tokens=8, stats_out=stats, prefill_chunk=3))
    assert np.asarray(tokens).ravel().tolist() == expected_tokens
    assert stats["exact_fit"] is True and stats["recall_triggered"] is False
    assert stats["search_ms"] == stats["structure_ms"] == 0.0
    assert stats["archive_bytes"] == stats["structure_index_bytes"] == 0
    assert stats["kv_bytes"] == session._memory(branch) > 0


def check_overflow_turn(session, finite, monkeypatch):
    """Use the same session for a native turn, a longer document and a follow-up."""
    prompt = [(i * 7) % 80 + 8 for i in range(96)]
    stats = {}
    assert len(list(session.stream_answer(prompt[:40], max_tokens=8, stats_out=stats))) == 8
    assert stats["exact_fit"] and not session.archived_ids
    step = session._step
    positions, branches = [], []

    def record(cache, ids, *, last=True):
        field = session._field(cache)
        positions.extend(range(field.offset, field.offset + len(ids)))
        result = step(cache, ids, last=last)
        if last:
            assert finite(result)
            branches.append(cache)
        return result

    monkeypatch.setattr(session, "_step", record)
    tokens = list(
        session.stream_answer(prompt, max_tokens=8, stats_out=stats, explicit_query_start=92, prefill_chunk=7)
    )
    assert len(tokens) == len(branches) == 8
    assert np.all((0 <= np.asarray(tokens)) & (np.asarray(tokens) < 96))
    assert stats["exact_fit"] is False and stats["recall_triggered"] is True
    assert stats["structure_index_bytes"] == session._structure_index.nbytes > 0
    assert stats["ngram_index_bytes"] == session._ngram_index.nbytes > 0
    host = sum(
        stats[key]
        for key in (
            "cold_token_bytes",
            "diverse_centroid_bytes",
            "host_binary_bytes",
            "qk_host_bytes",
            "structure_index_bytes",
            "ngram_index_bytes",
            "turn_index_bytes",
        )
    )
    assert stats["host_bytes_per_tok"] == host / 92
    assert stats["total_bytes_per_tok"] == (host + stats["qk_hbm_bytes"]) / 92
    assert stats["archive_bytes"] == host + stats["qk_hbm_bytes"] + stats["fixed_bytes"]
    assert stats["kv_bytes"] == session._memory(branches[-1]) > 0
    assert all(cache is branches[0] for cache in branches)
    assert session.cfg.anchor + stats["recall_tokens"] + 4 + 8 <= min(session.cfg.readout_window, session.trained)
    assert positions == list(range(positions[0], positions[0] + len(positions)))
    assert positions[-1] < session.trained
    local = len(session.archived_ids) + len(positions) + 1 > session.trained
    for parent, field in zip(session._fields(session.cache), session._fields(branches[0]), strict=True):
        assert parent.length == 92 and not parent.local_readout
        if parent.merge:
            assert parent.gist is not None
        assert field.local_readout == local
        assert field.gist is None and field.merge is False
        assert field.window == min(session.cfg.readout_window, session.trained - 8)
        assert all(t.shape[-2] == field.window for t in field.tail)
        assert 0 <= field.offset <= field.decode_limit < field.trained
        assert positions[0] == (session.cfg.anchor + parent.n if local else parent.length)
        assert field.tape.cursor == field.offset == positions[-1] + 1
        assert field.tape.length == session.cfg.anchor + parent.n + len(positions)
    if hasattr(branches[0], "position"):
        assert branches[0].position == positions[-1] + 1
    else:
        for layer in branches[0]:
            if hasattr(layer, "max_size"):
                assert layer.offset == positions[-1] + 1
    index = session._structure_index
    session._prepare(prompt, stats, explicit_query_start=92, max_tokens=8)
    assert stats["prompt_cached_tokens"] == 92 and session._structure_index is index
    session.archive([12, 15])
    assert session._structure_index is None
    session._finalize()
    assert session._structure_index is not index and len(session._structure_index.cold_ids) == 94
    session.reset()
    assert session._structure_index is None


def _direct_structure(ids, query, mask, strength, direct):
    """Independent, token-by-token computation without the sparse index."""
    n = len(ids)
    seq = ids.tolist()
    m = len(mask)
    pairs, singles, four = {}, {}, {}
    last = {}
    lags = np.zeros(193)
    repeat = np.zeros(n, dtype=np.float32)
    for i, t in enumerate(seq):
        singles.setdefault(t, []).append(i)
        if i:
            key = (seq[i - 1], t)
            pairs.setdefault(key, []).append(i - 1)
        if i >= 3:
            key = (seq[i - 3], seq[i - 2], seq[i - 1], t)
            if key in last:
                d = i - last[key]
                if 8 <= d <= 192:
                    lags[d] += 1
            last[key] = i
            four[key] = four.get(key, 0) + 1
    for i in range(3, n):
        k = (seq[i - 3], seq[i - 2], seq[i - 1], seq[i])
        repeat[i] = 1.0 - 1.0 / four[k]
    hit = np.zeros(n, dtype=np.float32)
    qset = set(query)
    qpair = set(pairwise(query))
    for t in qset:
        pos = singles.get(t, ())
        if 0 < len(pos) <= 48:
            w = 0.55 / math.sqrt(len(pos))
            for i in pos:
                hit[i] += w
    for key in qpair:
        pos = pairs.get(key, ())
        if 0 < len(pos) <= 96:
            w = 1.0 / math.sqrt(len(pos))
            for i in pos:
                hit[i] += w
                hit[i + 1] += 0.55 * w

    def blocks(x):
        return np.pad(x, (0, m * 32 - n)).reshape(m, 32)

    exact = blocks(hit).sum(1) * mask
    exact = _normalize_evidence(exact, mask)
    novelty = 1.0 - blocks(repeat).mean(1)
    regular = np.zeros(m, dtype=np.float32)
    period = np.zeros(m, dtype=np.int32)
    candidates = np.argsort(-lags, kind="stable")[:12]
    for d in candidates.tolist():
        if d < 8 or d >= n or lags[d] < 3:
            continue
        eq = np.zeros(n, dtype=np.float32)
        eq[d:] = ids[d:] == ids[:-d]
        counts = blocks(eq).mean(1)
        p = np.pad(counts, 1)
        smooth = (p[:-2] + 2 * p[1:-1] + p[2:]) * 0.25
        better = smooth > regular
        period[better] = d
        regular = np.maximum(regular, smooth)
    roots = (
        0.8 * np.minimum(exact, 2.5)
        + 0.65 * np.minimum(_normalize_evidence(direct, mask), 2.5)
        + 0.45 * np.minimum(strength, 2.5)
    ) * mask
    frontier = _peaks(roots, mask, 8, 0.25 * float(roots.max()), 4)
    visited = set(frontier)
    lexical = np.zeros(m)
    power = {c: float(roots[c]) for c in frontier}
    for depth in range(3):
        incoming = np.zeros(m)
        for c in frontier:
            a, b = max(0, 32 * c - 24), min(n - 1, 32 * c + 64)
            weight = power[c] / max(0.01, max(power.values()))
            local = {}
            seen = set()
            for i in range(a, b):
                key = (seq[i], seq[i + 1])
                if key in seen or key in qpair:
                    continue
                seen.add(key)
                pos = pairs.get(key, ())
                if not 2 <= len(pos) <= 12:
                    continue
                rarity = 1.0 / math.sqrt(len(pos) - 1)
                for j in pos:
                    k = j // 32
                    if not mask[k] or abs(k - c) <= 2:
                        continue
                    local[k] = local.get(k, 0) + rarity
            for k, val in local.items():
                incoming[k] += weight * min(3.5, val)
        if not incoming.any():
            break
        incoming *= 0.55 + 0.45 * np.minimum(1.5, strength)
        incoming *= mask
        scaled = _normalize_evidence(incoming, mask)
        lexical = np.maximum(lexical, scaled * (0.78**depth))
        active = mask.copy()
        for c in visited:
            active[max(0, c - 2) : c + 3] = False
        frontier = _peaks(incoming, active, 6, 0.28 * float(incoming.max()), 3)
        if not frontier:
            break
        visited.update(frontier)
        power = {c: float(incoming[c]) for c in frontier}
    return exact, lexical, novelty, regular, period


def check_adaptive_session(session, monkeypatch, *, opening):
    cfg = session.cfg
    question = [12, 13, 14, 15, 16, 17, 18]
    n = 3 * cfg.block_size + 157 if opening else cfg.readout_window + 273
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

    decode = []

    def capture(cache, part, *, last=True):
        if not decode:
            prompt.extend(part)
        if last:
            decode.append(cache)
        return step(cache, part, last=last)

    monkeypatch.setattr(session, "_step", capture)
    assert len(list(session.stream_answer(ids, max_tokens=3, stats_out=stats, **options))) == 3
    assert len(decode) == 3 and all(cache is decode[0] for cache in decode)
    assert decode[0] is not session.cache
    assert all(f.window == cfg.readout_window for f in session._fields(decode[0]))
    assert session._field(decode[0]).length == len(session.archived_ids) + len(prompt) + 2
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
    assert binary.storage_tier == cfg.residual_storage_tier
    assert stats["host_binary_bytes"] == (32 * n if cfg.qk_pq else 0)
    assert stats["hbm_binary_bytes"] == (0 if cfg.qk_pq else 32 * n)
    hbm = stats["hbm_binary_bytes"] + stats.get("qk_hbm_bytes", stats["qk_index_bytes"]) + stats["reverse_anchor_bytes"]
    host = stats["host_binary_bytes"] + stats.get("qk_host_bytes", 0) + 4 * n + stats["diverse_centroid_bytes"]
    assert stats["hbm_bytes_per_tok"] == hbm / n
    assert stats["host_bytes_per_tok"] == host / n
    assert stats["total_bytes_per_tok"] == (host + hbm) / n
    assert stats["archive_bytes"] == host + hbm + stats["fixed_bytes"]
    if cfg.qk_pq:
        assert keys.head_scores and not keys._pending_queries
        assert keys.memory_breakdown()["capacity_tokens"] == keys.n_tokens == n
        assert stats["qk_host_bytes"] == n * keys.active_kv_heads * (keys.pq_subspaces + 2)
        assert stats["qk_index_bytes"] == stats["qk_host_bytes"] + stats["qk_hbm_bytes"] + stats["qk_fixed_bytes"]
    else:
        # One packed vector and a half-precision scale per head and distinct key owner.
        per_token = sum(g * ((d * cfg.qk_bits + 7) // 8 + 2) for g, d, _ in (r.shape for r in keys.rotations.values()))
        assert stats["qk_index_bytes"] == n * per_token
    assert (
        stats["index_bytes"]
        == 32 * n + stats["qk_index_bytes"] + stats["diverse_centroid_bytes"] + stats["reverse_anchor_bytes"]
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
    assert stats["hbm_binary_bytes"] == stats["host_binary_bytes"] == stats["archive_bytes"] == 0
    assert stats["hbm_bytes_per_tok"] == stats["host_bytes_per_tok"] == stats["total_bytes_per_tok"] == 0


def pq_recall_scores(cls, array, *, hierarchical=False):
    """Independent fits on a common fixture for comparing CPU, CUDA and Metal."""
    cfg = replace(
        parse_bounded_kv_config("recall_pq"),
        calibration_tokens=128,
        sink_skip=0,
        qk_pq_subspaces=2,
        qk_pq_centroids=16,
        qk_min_pages=1,
        qk_page_tokens=32 if hierarchical else 256,
        qk_super_page_factor=2 if hierarchical else 16,
        qk_max_routed_pages=1 if hierarchical else 512,
        qk_top_page_fraction=0.1,
    )
    rng = np.random.default_rng(432)
    keys = rng.normal(size=(2, 2, 1579, 8)).astype(np.float32)
    # Sixteen distinct calibration directions let both fits recover the same
    # codebook up to permutation, independently of the device random generator.
    keys[:, :, :128] = np.tile(keys[:, :, :16], (1, 1, 8, 1))
    queries = rng.normal(size=(3, 2, 2, 8)).astype(np.float32)
    queries[1] = queries[0]
    queries[:, :, 1] = queries[:, :, 0]
    peak = 1339
    keys[:, :, peak] = 20 * queries[[0, 2], :, 0]
    index = cls(cfg, (0, 0, 1))
    index.append(array(keys))
    q = array(queries)
    pages = index._route(index._project_queries(q))
    assert pages.tolist() == [peak // cfg.qk_page_tokens]
    scores = []
    for width in (16, 32, 256):
        maxima = index._numpy(index._pool_view(width)._span_maxima(q))
        assert maxima.shape == (12, (keys.shape[2] + width - 1) // width)
        assert np.all(maxima.argmax(1) == peak // width)
        scores.append(maxima)
    return scores


class ProductKeyCases:
    """Use the same calibrated inputs on every device, including CPU-only runs."""

    def test_routing_limits_and_storage_presets(self):
        for mode in (*PQ_MODES, *ADAPTIVE_MODES, "recall", "recall_multihop", "recall_diverse", "bounded"):
            cfg = parse_bounded_kv_config(mode)
            assert cfg.residual_storage_tier == ("host" if mode in PQ_MODES else "gpu")
            assert (cfg.qk_super_page_factor, cfg.qk_max_routed_pages) == (16, 512)
        cfg = parse_bounded_kv_config("recall_pq")
        for name in ("super_page_factor", "max_routed_pages"):
            for bad in (0, -1, 1.5, True):
                with pytest.raises(ValueError, match=name):
                    replace(cfg, **{"qk_" + name: bad})
                with pytest.raises(ValueError, match=name):
                    self.keys(cfg, **{name: bad})
        for bad in ("disk", "GPU", None, False):
            with pytest.raises(ValueError, match="residual_storage_tier"):
                replace(cfg, residual_storage_tier=bad)
        index = self.keys(cfg, super_page_factor=1, max_routed_pages=1)
        assert index.super_page_factor == index.max_routed_pages == 1

    def test_flat_routing_at_cap(self):
        # At 131,072 tokens every page participates in the original KL vote.
        cfg = replace(
            parse_bounded_kv_config("recall_pq"),
            calibration_tokens=128,
            qk_pq_centroids=8,
            qk_pq_subspaces=1,
        )
        rng = np.random.default_rng(73)
        index = self.keys(cfg)
        n = cfg.qk_page_tokens * cfg.qk_max_routed_pages
        index.append(self.array(rng.standard_normal((1, n, 4), dtype=np.float32)))
        q = self.array(rng.standard_normal((1, 5, 4), dtype=np.float32))
        bounds = index._numpy(index.page_upper_bounds(q)).astype(np.float64)
        z = (bounds - bounds.mean(-1, keepdims=True)) / bounds.std(-1, keepdims=True)
        p = np.exp(2 * z)
        p /= p.sum(-1, keepdims=True)
        weights = (p * np.log(p * index.n_pages)).sum(-1, keepdims=True)
        votes = (p * weights).sum((0, 1))
        count = int(np.ceil(index.n_pages * cfg.qk_top_page_fraction))
        expected = np.sort(np.argsort(-votes)[:count])
        pages = index._route({0: q})
        np.testing.assert_array_equal(index._numpy(pages), expected)
        view = index._pool_view(32)
        all_pages = index._arange(index.n_pages)
        full = view._score_pages(0, q, all_pages, index._fetch(all_pages))
        routed = view._score_pages(0, q, pages, index._fetch(pages))
        cols = np.isin(np.arange(n // 32) // 8, expected)
        np.testing.assert_array_equal(index._numpy(routed)[:, cols], index._numpy(full)[:, cols])

    @pytest.mark.parametrize("factor, cap, parents", [(16, 512, 41), (4, 3, 128)])
    def test_hierarchical_routing_and_incremental_boxes(self, monkeypatch, factor, cap, parents):
        # Small pages exercise the default 512-page cap and three midpoint chunks.
        cfg = replace(
            parse_bounded_kv_config("recall_pq"),
            calibration_tokens=128,
            sink_skip=35,
            qk_page_tokens=32,
            qk_pq_centroids=16,
            qk_pq_subspaces=2,
        )
        index = self.keys(cfg, super_page_factor=factor, max_routed_pages=cap)
        p = index.page_tokens
        n, width = 2608 * p + 15, 16
        rng = np.random.default_rng(107)
        keys = rng.standard_normal((2, n, 4), dtype=np.float32)
        query = rng.standard_normal((2, 1, 4), dtype=np.float32)
        keys[:, : cfg.sink_skip] = 1000 * query
        keys[:, -2] = 50 * query[:, 0]
        read = index._numpy
        start = 0
        for end in (137, 229, 2 * factor * p - 3, 2 * factor * p + 5, 4 * factor * p + 7, n - 5, n):
            index.append(self.array(keys[:, start:end]))
            start = end
            assert index.n_tokens == end
            assert index.n_super == (index.n_pages + factor - 1) // factor
            for pages, groups, op in (
                (index.k_min, index.super_k_min, np.minimum),
                (index.k_max, index.super_k_max, np.maximum),
            ):
                assert groups.shape[1] == (pages.shape[1] + factor - 1) // factor
                expected = op.reduceat(read(pages)[:, : index.n_pages], np.arange(0, index.n_pages, factor), axis=1)
                np.testing.assert_array_equal(read(groups)[:, : index.n_super], expected)
        router = sum(a.nbytes for a in (index.k_min, index.k_max, index.super_k_min, index.super_k_max))
        report = index.memory_breakdown()
        assert report["hbm_router_bytes"] == router == index.memory_bytes()["qk_hbm_bytes"]
        assert report["hbm_bytes_per_tok"] == router / n
        assert index.memory_bytes()["qk_index_bytes"] == router + report["host_pq_bytes"] + report["fixed_bytes"]

        stages = []
        vote = index._vote

        def record(projected, lower, upper, count):
            stages.append((lower.shape[1], count))
            return vote(projected, lower, upper, count)

        monkeypatch.setattr(index, "_vote", record)
        projected = index._project_queries(self.array(query))
        pages = index._route(projected)
        assert len(stages) == 2 and stages[0] == (index.n_super, parents)
        assert stages[1][1] == cap and cap < stages[1][0] <= parents * factor
        chosen = read(pages)
        assert len(chosen) == cap and np.all(np.diff(chosen) > 0)
        assert chosen[0] >= 1 and chosen[-1] == (n - 2) // p
        view = index._pool_view(width)
        q = projected[0]
        scores = read(view._score_pages(0, q, pages, index._fetch(pages)))
        assert scores.shape == (2, (n + width - 1) // width)
        assert np.isfinite(scores).all() and np.all(scores.argmax(1) == (n - 2) // width)
        assert np.all(scores[:, : cfg.sink_skip // width] == scores.min(1, keepdims=True))
        columns = np.arange(scores.shape[1]) * width // p
        routed = np.isin(columns, chosen)
        all_pages = index._arange(index.n_pages)
        full = read(view._score_pages(0, q, all_pages, index._fetch(all_pages)))
        np.testing.assert_array_equal(scores[:, routed], full[:, routed])
        background = ~routed & (columns >= 1)
        mids = (index._float(index.k_min[:, 1 : index.n_pages]) + index._float(index.k_max[:, 1 : index.n_pages])) / 2
        expected = read(q @ mids.swapaxes(1, 2))[:, 0]
        np.testing.assert_allclose(scores[:, background], expected[:, columns[background] - 1], atol=1e-5)

    def test_pq_emeans(self):
        rng = np.random.default_rng(37)
        x = rng.standard_normal((2, 347, 8)).astype(np.float32)
        x /= np.linalg.norm(x, axis=-1, keepdims=True)
        x = self.array(x)
        books = self.fit(x, 4, 32)
        assert books.shape == (2, 4, 32, 2)
        assert (books == self.fit(x, 4, 32)).all().item()
        assert (books != self.fit(x, 4, 32, seed=7)).any().item()
        # More codes than samples, coincident points and one entirely dead subspace.
        identical = self.array(np.tile([5, 0, 0, 0], (7, 1)).astype(np.float32))
        fitted = self.keys._numpy(self.fit(identical, 2))
        assert fitted.shape == (2, 256, 2) and np.isfinite(fitted).all()
        np.testing.assert_array_equal(fitted[0, :, 0], 5)
        np.testing.assert_array_equal(fitted[1], 0)
        with pytest.raises(ValueError):
            self.fit(x, 3)

    @pytest.mark.parametrize("heads,kept", [(8, 8), (32, 13)])
    def test_pq_head_floor(self, heads, kept):
        cfg = replace(parse_bounded_kv_config("recall_pq"), calibration_tokens=128, qk_pq_centroids=8)
        x = np.random.default_rng(12).standard_normal((heads // 4, 4, 128, 8)).astype(np.float32)
        index = self.keys(cfg, range(heads // 4))
        index.append(self.array(x), self.array(np.roll(x, 40, axis=2)))
        assert len(index.head_scores) == index.total_kv_heads == heads
        assert index.active_kv_heads == kept
        assert index.rank == 8 and index.pq_subspaces == 8

    def test_pq_causal_shared_heads(self):
        cfg = replace(
            parse_bounded_kv_config("recall_pq"),
            qk_min_active_heads=1,
            qk_keep_head_fraction=0.1,
            qk_pq_centroids=8,
            calibration_tokens=128,
        )
        index = self.keys(cfg, (0, 0, 1))
        keys = np.zeros((2, 2, 195, 8), np.float32)
        queries = np.zeros((3, 4, 195, 8), np.float32)
        keys[0, 1, 10, 0] = 1
        queries[1, 2:, 64:128, 0] = 1  # Only the shared consumer sees the distant key.
        keys[0, 0, :4, 1] = 50
        queries[0, :2, :, 1] = 1
        keys[1, 0, 96, 2] = 50  # Too recent or in the future for every calibration row.
        queries[2, :2, :, 2] = 1
        keys[:, :, 128:] = 10
        for part in (slice(0, 71), slice(71, None)):
            index.append(self.array(keys[:, :, part]), self.array(queries[:, :, part]))
        assert index.active_heads == {0: (1,)}
        assert index.groups == {0: [0, 1]} and index.all_groups == {0: [0, 1], 1: [2]}
        assert index.head_scores[0, 1] > 1 and index.head_scores[1, 0] < 1e-5
        assert index.head_scores[0, 0] < 1e-5 and not index._pending_queries
        assert index.means[0][0, 0, 0].item() == pytest.approx(1 / 124)
        assert index._span_maxima(self.array(queries[:, :, :3])).shape == (12, 1)

    @pytest.mark.parametrize("tier", ["host", "gpu"])
    def test_pq_envelopes_and_midpoints(self, tier):
        p, skip, peak = 256, 325, 5 * 256 + 11
        h, n, d = 2, 10 * p + 43, 16
        cfg = replace(
            parse_bounded_kv_config("recall_pq"),
            qk_storage_tier=tier,
            calibration_tokens=512,
            sink_skip=skip,
            qk_min_pages=1,
            qk_top_page_fraction=0.05,
            qk_pq_centroids=32,
        )
        rng = np.random.default_rng(31)
        keys = rng.standard_normal((h, n, d)).astype(np.float32)
        query = rng.standard_normal((h, 1, d)).astype(np.float32)
        keys[:, :skip] = 1000
        keys[:, peak] = 20 * query[:, 0]
        index = self.keys(cfg)
        index.reserve(n)
        for part in (slice(0, 480), slice(480, 701), slice(701, 1551), slice(1551, None)):
            index.append(self.array(keys[:, part]))
        read = index._numpy
        report, sizes = index.memory_breakdown(), index.memory_bytes()
        assert report["capacity_tokens"] == report["n_tokens"] == n
        assert report["hbm_router_bytes"] == h * (index.n_pages + index.n_super) * d * 4
        assert report["host_pq_bytes"] == (h * n * 10 if tier == "host" else 0)
        assert report["hbm_pq_bytes"] + report["host_pq_bytes"] == h * n * 10
        assert report["fixed_bytes"] == h * d * (1 + d + cfg.qk_pq_centroids) * 4
        assert all(type(x) is int for x in sizes.values())
        assert sizes["qk_index_bytes"] == sizes["qk_host_bytes"] + sizes["qk_hbm_bytes"] + sizes["qk_fixed_bytes"]
        assert sizes["qk_host_bytes"] == report["host_pq_bytes"]
        low = (keys - read(index.means[0])) @ read(index.rotations[0])
        lower, upper = read(index.k_min), read(index.k_max)
        assert lower.dtype == upper.dtype == np.float16
        axes = np.vstack((np.eye(d), -np.eye(d))).astype(np.float32)
        probes = np.concatenate([np.tile(axes, (h, 1, 1)), rng.standard_normal((h, 43, d))], axis=1).astype(np.float32)
        bounds = read(index.page_upper_bounds(self.array(probes)))
        assert bounds.shape == (h, len(probes[0]), index.n_pages)
        for page in range(skip // p, index.n_pages):
            part = low[:, max(page * p, skip) : (page + 1) * p]
            assert np.all(lower[:, page] <= part.min(1)) and np.all(upper[:, page] >= part.max(1))
            assert np.all(bounds[:, :, page] >= (probes @ part.swapaxes(1, 2)).max(-1))

        view = index._pool_view(32)
        projected = view._project_queries(self.array(query))
        q = projected[0]
        chosen = view._route(projected)
        assert chosen.tolist() == [peak // p]
        pages = view._arange(index.n_pages)
        full = read(view._score_pages(0, q, pages, view._fetch(pages)))
        columns = np.arange(full.shape[1])
        valid = (columns + 1) * 32 > skip
        mids = (index._float(index.k_min[:, 1:]) + index._float(index.k_max[:, 1:])) / 2
        coarse = read(q @ mids.swapaxes(1, 2))[:, 0]
        for routed in (chosen, self.array(np.array([0, 1, peak // p, index.n_pages - 1], np.int32))):
            scores = read(view._score_pages(0, q, routed, view._fetch(routed)))
            selected = np.isin(columns * 32 // p, routed.tolist())
            background = valid & ~selected
            assert np.isfinite(scores).all() and np.all(scores.argmax(1) == peak // 32)
            assert np.all(scores[:, ~valid] == scores.min(1, keepdims=True))
            values = scores[:, background]
            assert np.all(np.median(np.abs(values - np.median(values, axis=1, keepdims=True)), axis=1) > 0)
            np.testing.assert_allclose(values, coarse[:, columns[background] * 32 // p - 1])
            np.testing.assert_allclose(scores[:, selected & valid], full[:, selected & valid])

    def test_pq_single_token_page_bounds(self):
        cfg = replace(
            parse_bounded_kv_config("recall_pq"),
            qk_page_tokens=64,
            calibration_tokens=151,
            qk_rank=16,
            qk_pq_centroids=32,
        )
        rng = np.random.default_rng(32)
        keys = self.array(rng.standard_normal((3, 641, 24)).astype(np.float32))
        index = self.keys(cfg)
        index.append(keys[:, :-1])
        index.append(keys[:, -1:])
        q = rng.standard_normal((3, 53, 16)).astype(np.float32)
        shifted = 100 * rng.standard_normal((3, 45, 16)).astype(np.float32) - 500
        probes = np.concatenate([q, shifted], axis=1)
        bounds = index._numpy(index.page_upper_bounds(self.array(probes)))
        # The last page contains just one key. Check even the nearly tight mixed-sign bounds.
        low = (index._numpy(keys) - index._numpy(index.means[0])) @ index._numpy(index.rotations[0])
        assert np.all(bounds[:, :, -1] >= (probes @ low[:, -1:].swapaxes(1, 2))[..., 0])

    def test_pq_short_calibration(self):
        index = self.keys(parse_bounded_kv_config("recall_pq"))
        x = self.array(np.ones((2, 3, 7), np.float32))
        index.append(x, x)
        assert index._pool_view(16)._span_maxima(x).tolist() == [[0.0]] * 6
        assert index.rank == 7 and index.rank % index.pq_subspaces == 0
        index.append(x)
        assert np.isfinite(index._numpy(index._span_maxima(x))).all()


class RecallCases:
    def test_xl_config(self):
        preset = parse_bounded_kv_config(XL_MODE)
        old = parse_bounded_kv_config("bounded_recall_pq_8k")
        assert not (old.exact_fit or old.exact_readout or old.structured_repair)
        assert preset == replace(
            old,
            mode=XL_MODE,
            readout_window=16384,
            replay_budget=12288,
            exact_fit=True,
            exact_readout=True,
            structured_repair=True,
        )
        for alias in (XL_MODE, "adaptive_bf16", "adaptive_bf16_16k"):
            assert alias in BOUNDED_HELP and is_bounded_kv_mode(alias)
            assert parse_bounded_kv_config(alias) is preset
        for name in ("exact_fit", "exact_readout", "structured_repair"):
            with pytest.raises(ValueError, match=name):
                replace(preset, **{name: 1})

    @pytest.mark.parametrize("case", ["periodic", "boundary", "links", "short"])
    def test_structure_index(self, case):
        rng = np.random.default_rng(12)
        ids = rng.integers(1, 190000, 8091, dtype=np.int32)
        if case == "periodic":
            ids[2000:4900] = np.resize(ids[1000:1061], 2900)
            ids[6000:6120] = ids[1000:1120]
            query = ids[1000:1116]
        elif case == "boundary":
            ids[31:33] = [2**30, 2**30 + 7]
            query = ids[31:33]
        elif case == "links":
            ids = np.arange(len(ids), dtype=np.int32)
            for c in (10, 50, 90):
                ids[32 * (c + 40) : 32 * (c + 40) + 2] = ids[32 * c + 8 : 32 * c + 10]
            query = ids[324:326]
        else:
            ids = query = ids[:3]
        m = (len(ids) + 31) // 32
        args = (np.ones(m, bool), np.zeros(m), np.zeros(m))
        if case == "periodic":
            args = rng.random(m) > 0.1, rng.random(m), rng.random(m)
        expected = _direct_structure(ids, query.tolist(), *args)
        index = StructureIndex(ids)
        actual = index.query(query, *args)
        assert np.shares_memory(index.cold_ids, ids)
        assert index.nbytes == sum(
            v.nbytes for k, v in vars(index).items() if isinstance(v, np.ndarray) and k != "cold_ids"
        )
        assert 0 < index.nbytes <= 28 * len(ids) + 8 + 12 * m
        for got, want in zip(actual[:4], expected[:4], strict=True):
            np.testing.assert_allclose(got, want, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(actual[4], expected[4])
        if case == "boundary":
            assert actual[0][0] > actual[0][1] > 0
        if case == "links":
            assert all(actual[1][c] > 0 for c in (50, 90, 130))

    def test_structure_index_query_latency(self):
        rng = np.random.default_rng(100_000)
        ids = rng.integers(0, 190000, 100_000, dtype=np.int32)
        ids[25000:50000] = np.resize(ids[:61], 25000)
        index = StructureIndex(ids)
        m = len(index.novelty)
        args = (np.ones(m, bool), rng.random(m), rng.random(m))
        elapsed = []
        for i in range(1, 12):
            query = ids[512 * i : 512 * i + 96]
            start = time.perf_counter()
            exact, *_ = index.query(query, *args)
            elapsed.append(1000 * (time.perf_counter() - start))
            assert exact[i * 16] > 0
        assert np.median(elapsed[1:]) < 5

    def test_structured_repair_compression_and_scale(self):
        regular = np.ones(20)
        exact = np.zeros(20)
        exact[10] = 1
        plan = _compress([(0, 640)], regular, np.zeros(20), 16 * regular, exact, np.zeros(20), 1)
        assert plan == [(0, 32), (288, 384), (608, 640)]
        cfg = parse_bounded_kv_config(XL_MODE)
        turns = TurnRoleIndex(TurnHeaders.probe(None), np.arange(20000))
        ctx = _Replay(turns, [1] * 128, cfg, None, suffix_length=64)
        assert ctx.scale == (16384 - 128 - 64) / 8000
        scores = np.zeros(625)
        scores[250] = 10
        hops = [(scores, scores > 0)]
        plan = dominant(hops, [250], 20000, cfg.replay_budget, 1, scale=ctx.scale)
        assert sum(hi - lo for lo, hi in plan) == round(2400 * ctx.scale)

    def test_xl_readout_keeps_newest_exact_tail(self):
        session = self.session("gemma", TINY_XL)
        session.archive(list(range(8, 70)))
        session.archive([71])
        parent = session._field(session.cache)
        assert parent.first and parent.n == parent.window
        newest = [parent._ordered(x)[..., -3:, :].tolist() for x in parent.tail]
        # A 32-token trained range leaves three tail slots after the anchor,
        # the 19-token prompt and an eight-token reply.
        branch = session._readout_branch(19, exact=True, max_tokens=8)
        field = session._field(branch)
        assert field.local_readout and field.offset == 5 and field.n == 3
        assert field.window == 24 and field.decode_limit == 31
        assert field.first == 0 and field.tape is field.gist is None
        assert [field._ordered(x).tolist() for x in field.tail] == newest
        assert parent.first and parent.n == parent.window

    def test_pq_observation_slots_survive_pruning(self):
        cfg = replace(
            parse_bounded_kv_config("recall_pq"),
            calibration_tokens=128,
            qk_pq_centroids=4,
            qk_keep_head_fraction=0.1,
            qk_min_active_heads=1,
        )
        session = self.session("qwen", cfg)
        for owner in (0, 1):
            session.reset()
            x = np.zeros((2, 2, 128, 4), np.float32)
            q = np.zeros((2, 4, 128, 4), np.float32)
            x[owner, 0, 8, 0] = 1
            q[owner, :2, 64:, 0] = 1
            session.qk_index.append(self.array(x), self.array(q))
            assert session.qk_index.active_heads == {owner: (0,)}
            _, heads = session._query([10, 11, 12])
            assert set(heads) == {0, 1}

    def test_pq_novelty_preserves_question(self, monkeypatch):
        cfg = replace(parse_bounded_kv_config("recall_pq"), query_novelty_tokens=2)
        # The largest raw deviation lies in a high-variance direction.
        matrix = self.array(np.diag([0.01, 1]).astype(np.float32))
        p = self.backend.Projection(0, self.array(np.array([2, 3], np.float32)), matrix)
        session = self.session("qwen", cfg, (p, p))
        x = self.array(np.array([[102, 3], [2, 7], [12, 4], [2, -3], [3, 4], [7, 7], [9, 5]], np.float32))
        heads = self.array(np.arange(14, dtype=np.float32).reshape(1, 7, 2))
        monkeypatch.setattr(session, "_query", lambda ids: ((x, x), {0: heads}))
        ids = list(range(10, 17))
        full, original = session._project_query(ids)
        assert len(full[0]) == len(ids) and original[0].shape[1] == len(ids)
        dense, filtered = session._project_followup(ids[:4], ids[4:])
        take = [1, 3, 4, 5, 6]
        np.testing.assert_array_equal(np.asarray(filtered[0]), np.asarray(heads)[:, take])
        for a, b in zip(dense, full, strict=True):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b)[take], atol=1e-5)
        session.cfg = replace(cfg, query_novelty_tokens=0)
        assert len(session._project_followup(ids[:4], ids[4:])[0][0]) == len(ids)

    def test_import_isolation(self):
        source = f"import sys, {self.backend.__name__}; assert '{self.other_framework}' not in sys.modules"
        subprocess.run([sys.executable, "-c", source], check=True, cwd=Path(__file__).resolve().parents[2])

    @pytest.mark.parametrize("alias", ADAPTIVE_MODES)
    def test_adaptive_presets(self, alias):
        cfg = parse_bounded_kv_config(alias)
        assert cfg == parse_bounded_kv_config("bounded_" + alias)
        assert cfg.mode in BOUNDED_HELP and cfg.mode == "bounded_" + alias
        assert cfg.enable_recall and cfg.adaptive_recall and cfg.diverse_blocks
        assert cfg.qk_bits == (2 if "qk2" in alias else 1)
        assert (cfg.readout_window, cfg.replay_budget) == ((8192, 6144) if alias.endswith("_8k") else (4096, 3072))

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
        bg = boundary[:77]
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

        scans = []

        def score(dense, heads, width, *specs, include_reverse=False):
            scans.append(width)
            results = []
            for eligible, target, soft in specs:
                curve = np.zeros(len(eligible))
                if target == 128:
                    np.testing.assert_array_equal(eligible, masks[-1].reshape(-1, 4).any(1))
                elif not soft:
                    assert include_reverse == (not masks)
                    masks.append(eligible.copy())
                    if len(masks) == 1:
                        curve[[*seeds, 40, 50]] = [12, 11, 10, 9]
                    elif len(masks) == 2:
                        curve[bridges] = strength
                    else:
                        curve[110] = 9
                results.append(curve)
            return results

        monkeypatch.setattr(session, "_field", lambda cache: SimpleNamespace(n=512))
        monkeypatch.setattr(session, "_score_adaptive_hop", score)
        monkeypatch.setattr(session, "_query", lambda ids: (queries.append(ids), None))
        monkeypatch.setattr(session, "_query_with_cache", lambda ids: (conditioned.append(ids), None))
        intervals, spans, meta = session._retrieve_adaptive(None, None, [12, 13], [20], {3, 4}, 3072)
        assert meta["recall_hops"] == len(masks) == hops
        assert len(queries) == hops - 1 and meta["recall_intervals"] == intervals
        assert conditioned == [[12, 13]]
        assert scans == [16] + [32] * hops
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
        monkeypatch.setattr(session.index, "scan_votes", lambda q, w, specs: (res[specs[0][0]],))
        monkeypatch.setattr(session.qk_index, "scan_votes", lambda q, w, specs: (key[specs[0][0]],))
        a, b = trimmed_z_np(res[active]), trimmed_z_np(key[active])
        c = trimmed_z_np(reverse.robust_votes(active))
        (scores,) = session._score_adaptive_hop(None, None, 32, (eligible, 32, False), include_reverse=True)
        assert scores.argmax() == 41 and scores[5] == 0
        np.testing.assert_array_equal(scores[active], (a + b + c) / 3 + 0.5 * np.maximum(np.maximum(a, b), c))
        (followup,) = session._score_adaptive_hop(None, None, 32, (eligible, 32, False))
        np.testing.assert_array_equal(followup[active], 0.5 * (a + b) + 0.5 * np.maximum(a, b))
        session.qk_index = None
        (single,) = session._score_adaptive_hop(None, None, 32, (eligible, 32, False))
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

    def test_turn_headers_clipping_and_counts(self):
        class Template:
            bos_token_id = 1
            all_special_ids = (1, 13, 14, 15)

            def __init__(self):
                self.added_tokens_decoder = {11: SimpleNamespace(special=True)}
                self.calls = 0

            def apply_chat_template(self, messages, **kwargs):
                self.calls += 1
                # A system preamble, shared delimiter and optional empty thought channel.
                return [1, 11, 7, 3, 13, 11, 4, 3, 30, 13, 11, 5, 3, 14, 15, 40, 13]

            def encode(self, text, **kwargs):
                return {"A": [30], "B": [40], "\n": [3, 6], "\n[user]\n": [3, 4, 3], "\n[assistant]\n": [3, 5, 3]}[text]

        tok = Template()
        h = TurnHeaders.probe(tok)
        assert h.user_open == (11, 4, 3) and h.assistant_open == (11, 5, 3)
        cold = [60, 61, *h.user_open, 21, 22, 23, 13, *h.assistant_open, 14, 15, 31, 32, 33, 13]
        turns = TurnRoleIndex(h, cold)
        assert turns.internal and turns.nbytes < 1024 and tok.calls == 1
        assert turns.turns == [(2, 5, 0), (9, 12, 1)]
        assert turns.format_intervals([(6, 8)]) == [3, 4, 3, 22, 23]
        assert turns.format_intervals([(15, 17)]) == [3, 5, 3, 32, 33]
        assert turns.format_intervals([(3, 7)]) == [3, 4, 3, 21, 22]
        assert turns.format_intervals([(2, 4)]) == [3, 4, 3]
        assert turns.format_intervals([(3, 7)], preserve_roles=False) == [21, 22]
        combined = turns.format_intervals([(15, 17), (0, 8), (3, 16)])
        assert combined == [60, 61, 3, 4, 3, 21, 22, 23, 3, 6, 3, 5, 3, 3, 6, 3, 6, 31, 32, 33]
        assert turns.format_intervals([(0, 17)], max_tokens=5) == combined[:5]
        cases = [[], [(0, 3), (4, 7), (11, 14)], [(8, 10), (2, 6), (3, 9)]]
        cases.extend([(a, b)] for a in range(len(cold)) for b in range(a + 1, len(cold) + 1))
        for opts in ({}, {"preserve_roles": False}, {"legacy": True}):
            for windows in cases:
                assert turns.rendered_length(windows, **opts) == len(turns.format_intervals(windows, **opts))
        turns.cold = None  # Measurement may use boundary offsets only.
        assert turns.rendered_length([(0, 17)]) == len(combined)
        history = TurnRoleIndex(h, cold * 80)
        assert len(history.turns) == 160 and history.nbytes < 1024
        for prefix in ([], [1, 11, 7, 3, 13]):
            single = TurnRoleIndex(h, [*prefix, *h.user_open, 21, 22, 23])
            assert not single.internal and single.format_intervals([(len(prefix) + 4, len(prefix) + 6)]) == [22, 23]
        bare = TurnRoleIndex(object(), [21, 22])
        assert not bare.internal and bare.format_intervals([(0, 2)]) == [21, 22]
        wrapped = SimpleNamespace(
            _tokenizer=SimpleNamespace(apply_chat_template=tok.apply_chat_template),
            encode=tok.encode,
            all_special_ids=(1, 11, 13, 14, 15),
        )
        assert TurnHeaders.probe(wrapped) == h
        tok.apply_chat_template = lambda *args, **kwargs: [11, 13]
        fallback = TurnRoleIndex(tok, [21, 13, 22])
        assert not fallback.internal and fallback.format_intervals([(0, 3)]) == [21, 3, 6, 22]

    def test_extended_growth_and_measured_core(self):
        def allocate(budget, distributed=False):
            return allocate_windows({30: 5}, 32768, budget_tokens=budget, distributed=distributed, readout_window=8192)[
                0
            ]

        p = 30 * 32 + 20
        assert allocate(128) == [(p - 32, p + 96)]
        assert allocate(384) == [(p - 96, p + 288)]
        assert allocate(6144, True) == [(p - 64, p + 384)]
        values = dict.fromkeys(range(10, 970, 12), 1)
        windows, count = allocate_windows(values, 32768, budget_tokens=6144, distributed=True, readout_window=8192)
        assert count == len(windows) == 80
        for (lo, hi), c in zip(windows, values, strict=True):
            assert 64 <= hi - lo <= 448 and c * 32 + 20 - lo == min((hi - lo) // 4, 64)
        mask = np.ones(1024, bool)
        curve = np.zeros(1024)
        curve[40] = 10
        headers = TurnHeaders((1,), (2,), ((3, 4, 3), (3, 5, 3)), frozenset({1, 2}), (3,), {})
        turns = TurnRoleIndex(headers, [7, 1] + [21] * 32766)
        core = dominant([(curve, mask)], [40], 32768, 6144, 1, measure=turns.rendered_length)
        assert core == [(480, 2880)] and turns.rendered_length(core) == 2403
        tight = dominant([(curve, mask)], [40], 32768, 512, 1, measure=turns.rendered_length)
        assert turns.rendered_length(tight) == 512 and tight[0][1] - tight[0][0] == 509

    @pytest.mark.parametrize("window,concentrated,width", [(4096, False, 88), (8192, True, 96), (8192, False, 112)])
    def test_repair_threshold_width_and_limits(self, window, concentrated, width):
        cfg = BoundedKVConfig(readout_window=window)
        n = 32768
        turns = TurnRoleIndex(TurnHeaders((), (), (), frozenset(), (3,), {}), np.zeros(n, np.int32))
        ctx = _Replay(turns, [7], cfg, lambda: pytest.fail("graph should be reused"))
        mask = np.ones(n // 32, bool)
        direct = np.zeros(len(mask))
        graph = direct, Edges(np.empty(0, int), np.empty(0, int), np.empty(0))
        used = 3072 if concentrated or window == 4096 else 6144
        core = [(64, 64 + used)]
        cap = window - 82

        def plan(limit=cap):
            return repair(ctx, core, [(np.zeros(len(mask)), mask)], limit, graph, concentrated=concentrated)

        direct[300] = 0.349 / 1.8
        assert plan() == core
        direct[300] = 0.35 / 1.8
        start = 300 * 32 - 24
        assert plan() == [*core, (start, start + width)]
        assert plan(used + width) == core
        direct[300::13] = 1
        windows = plan()
        available = 1536 if window == 8192 else cap - used
        assert len(windows) - 1 == available // (width + 1)
        assert turns.rendered_length(windows) <= used + available

    def test_rare_sequences_and_two_hop_repair(self):
        ids = np.arange(2048, dtype=np.int32) + 110000
        ids[640:644] = ids[128:132]
        ids[1280:1284] = ids[648:652]
        ids[1600:1604] = ids[1540:1544]  # Near duplicates must not form a long-range link.
        query = ids[128:132].tolist()
        headers = TurnHeaders((), (), (), frozenset(), (7,), {})
        with np.errstate(over="raise"):
            index = FastNgramIndex(ids)
        ctx = _Replay(TurnRoleIndex(headers, ids), query, BoundedKVConfig(), lambda: index)
        mask = np.ones(64, bool)
        strength = np.zeros(64)
        strength[[4, 20, 50]] = 1
        with np.errstate(over="raise"):
            direct, links = ctx.query_links(mask, strength)
        assert np.flatnonzero(direct).tolist() == [4, 20] and direct[4] == 4
        assert list(zip(links.edge_u, links.edge_v, strict=True)) == [(4, 20), (20, 40)]
        first = propagate(np.eye(64)[4], links, mask)
        assert first[40] == 0
        assert propagate(first, links, mask)[40] == pytest.approx(6.48)
        strength[50] = 0
        initial = [(100, 196)]
        hops = [(strength * 6, mask)]
        assert repair(ctx, initial, hops, 120) == initial
        assert repair(ctx, initial, hops, 205) == [*initial, (616, 704)]
        assert repair(ctx, initial, hops, 300) == [*initial, (616, 704), (1256, 1344)]

    def test_vectorized_links_match_token_sequences(self):
        # Compare the compressed postings to a literal enumeration of rare sequences.
        rng = np.random.default_rng(42)
        ids = rng.integers(0, 1 << 18, 4099, dtype=np.int32)
        for start in range(180, len(ids) - 60, 157):
            ids[start : start + 48] = ids[start - 120 : start - 72]
        ids[::17] = 7
        query = np.tile(ids[:180], 2)
        n = (len(ids) + 31) // 32
        mask = rng.random(n) > 0.1
        initial = (rng.random(n) > 0.8) * rng.random(n)
        source = np.maximum.reduce([w * np.pad(initial, 2)[i : i + n] for i, w in enumerate((0.45, 0.8, 1, 0.8, 0.45))])
        expected, pairs = np.zeros(n), defaultdict(float)
        for width, factor in enumerate((0.32, 1.0, 0.85, 0.5), 1):
            positions = defaultdict(list)
            for i in range(len(ids) - width + 1):
                positions[tuple(ids[i : i + width])].append(i)
            keys = {tuple(query[i : i + width]) for i in range(len(query) - width + 1)}
            for key, places in positions.items():
                if key in keys and len(places) <= (12 if width == 1 else 64):
                    for p in places:
                        expected[p // 32] += factor / np.sqrt(len(places))
                if len(places) <= (5 if width == 1 else 10):
                    for a, b in combinations(places, 2):
                        u, v = a // 32, b // 32
                        if b - a >= 96 and max(source[u], source[v]) > 0.045:
                            pairs[u, v] += factor / np.sqrt(len(places) - 1)
        idx = FastNgramIndex(ids)
        direct, edges = idx.query_links(query, mask, initial)
        np.testing.assert_allclose(direct, np.minimum(expected, 4) * mask, atol=1e-12, rtol=0)
        assert list(zip(edges.edge_u, edges.edge_v, strict=True)) == sorted(pairs)
        weights = [min(3.2, np.sqrt(pairs[p])) for p in sorted(pairs)]
        np.testing.assert_allclose(edges.edge_w, weights, atol=1e-12, rtol=0)
        assert all(t.offsets[-1] == len(t.spans) for t in idx.tables)
        for values in (initial, np.ones(n), rng.random(n)):
            votes = [[] for _ in range(n)]
            for (u, v), weight in zip(sorted(pairs), weights, strict=True):
                votes[u].append(values[v] * weight)
                votes[v].append(values[u] * weight)
            ordered = [sorted(row, reverse=True) for row in votes]
            totals = np.array([row[0] + 0.4 * sum(row[1:5]) if row else 0 for row in ordered])
            np.testing.assert_allclose(propagate(values, edges, mask), totals * mask, atol=1e-12, rtol=0)
        tied = Edges(np.zeros(9, int), np.arange(1, 10), np.ones(9))
        assert propagate(np.ones(10), tied, np.ones(10, bool))[0] == pytest.approx(2.6)

    @pytest.mark.parametrize("pairs", [200, 300])
    def test_speaker_labels_in_the_readout_branch(self, pairs):
        session = self.session("gemma", parse_bounded_kv_config("recall_qk_8k"))
        session.tokenizer = SimpleNamespace(
            all_special_ids=(11, 12, 13),
            encode=lambda text, **kw: {
                "A": [30],
                "B": [40],
                "\n": [3],
                "\n[user]\n": [3, 4, 3],
                "\n[assistant]\n": [3, 5, 3],
            }[text],
            apply_chat_template=lambda *a, **kw: [11, 30, 13, 12, 40, 13],
        )
        doc = [11, 30, 13, 12, 40, 13] * pairs
        question = [17, 19]
        stats, prompt = {}, []
        step = session._step

        def capture(cache, ids, *, last):
            prompt.extend(ids)
            return step(cache, ids, last=last)

        session._step = capture
        stream = session.stream_answer(doc + question, explicit_query_start=len(doc), max_tokens=1, stats_out=stats)
        assert len(list(stream)) == 1
        expected = [3, 4, 3, 30, 3, 3, 5, 3, 40, 3] * pairs
        assert prompt == expected + question and stats["recall_tokens"] == len(expected)
        if pairs == 200:
            assert session._turn_index.nbytes < 1024
        else:
            assert session._turn_index is None

    def test_lazy_indexes_follow_the_archive(self):
        session = self.session("qwen", parse_bounded_kv_config("recall_qk"))
        session.archive(list(range(10, 81)))
        assert session._turn_index is session._ngram_index is None
        turns, graph = session._turns([3], {2, 95}), session._ngrams()
        assert session._turns([3], {2, 95}) is turns and session._ngrams() is graph
        for query in ([10, 11], [20, 21, 22]):
            mask = np.ones(3, bool)
            assert graph.query_links(query, mask, mask)[0].any()
        session.archive([11, 12])
        assert session._turn_index is session._ngram_index is None
        assert session._turns([3], {2, 95}).length == session._ngrams().length == 73
        assert session._turn_index is not turns and session._ngram_index is not graph
        session.reset()
        assert session._turn_index is session._ngram_index is None
        session.archive([13] * 71)
        assert not session._ngrams().direct([10, 11], np.ones(3, bool)).any()

    @pytest.mark.parametrize("mode", ["recall_qk", "recall_qk2"])
    def test_pooled_maxima_and_single_vector_transfers(self, mode, monkeypatch):
        cfg = replace(parse_bounded_kv_config(mode), diverse_blocks=False)
        eye = np.eye(cfg.bits, dtype=np.float32)
        p = self.backend.Projection(0, self.array(eye[0] * 0), self.array(eye))
        binary = self.session("gemma", cfg, (p, p)).index
        keys = self.keys(cfg, [0, 1, 1])
        n = 16384 + 37
        rng = np.random.default_rng(23)
        x = self.array(rng.standard_normal((n, cfg.bits)).astype(np.float32))
        binary.append(range(n), (x, x))
        keys.append(self.array(rng.standard_normal((2, 1, n, 16)).astype(np.float16)))
        dense = (self.array(eye[:3]),) * 2
        heads = self.array(rng.standard_normal((3, 2, 4, 16)).astype(np.float16))
        negative = self.array(-np.arange(1, 8, dtype=np.float32)[None])
        assert binary.pool_maxima(negative, 32, 128).tolist() == [[-1.0, -5.0]]
        with pytest.raises(ValueError):
            binary.pool_maxima(negative, 16, 24)
        for index, queries in ((binary, dense), (keys, heads)):
            batches = {width: list(index._pool_view(width)._maxima_batches(queries)) for width in (16, 32, 128)}
            for width, target in ((16, 32), (32, 128)):
                for fine, expected in zip(batches[width], batches[target], strict=True):
                    pooled = index.pool_maxima(fine, width, target)
                    assert pooled.shape == expected.shape
                    assert np.asarray(pooled).tobytes() == np.asarray(expected).tobytes()
                specs = [
                    (np.arange((n + w - 1) // w)[1:], w, soft)
                    for w, soft in ((width, True), (target, False), (target, True))
                ]
                transfers = []
                convert = index._numpy

                def record(x, transfers=transfers, convert=convert):
                    transfers.append(x.shape)
                    return convert(x)

                with monkeypatch.context() as guard:
                    guard.setattr(index, "_numpy", record)
                    fused = index.scan_votes(queries, width, specs)
                assert transfers == [(len(active),) for active, _, _ in specs]
                for actual, (active, w, soft) in zip(fused, specs, strict=True):
                    expected = index.robust_votes(queries, active, span_size=w, soft=soft)
                    np.testing.assert_array_equal(actual, expected)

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
        cap = min(budget, max(0, window - len(question) - max(32, len(suffix))))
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

        def score(dense, heads, width, *specs, include_reverse=False):
            scans.append(width)
            outputs = []
            for mask, _, _ in specs:
                curve = np.zeros(len(mask), np.float32)
                curve[5::6] = 10
                outputs.append(curve * mask)
            return outputs

        def query(ids, *, conditioned=False):
            queries.append((conditioned, len(ids)))
            return None, None

        monkeypatch.setattr(session, "_score_adaptive_hop", score)
        monkeypatch.setattr(session, "_project_query", query)
        windows, _, meta = session._retrieve_adaptive(None, None, [11], [3], set(), 3072)
        assert scans == [16, 32, 16, 16, 32, 32, 32]
        assert queries[0] == (True, 1) and len(queries) == 6
        assert all(not cached and size <= 193 for cached, size in queries[1:])
        assert 32 < meta["recall_peaks"] <= 96
        assert sum(hi - lo for lo, hi in windows) + len(windows) - 1 <= 3072

    def _adaptive_archive(self, mode, diffuse):
        """Feed both devices the same sign codes, scalar keys and query vectors."""
        cfg = replace(parse_bounded_kv_config(mode), diverse_blocks=False)
        if cfg.qk_pq:
            # Fit both scalar directions without introducing device-specific
            # approximation error into the interval comparison.
            cfg = replace(cfg, calibration_tokens=2048, qk_pq_centroids=2)
        eye = np.eye(cfg.bits, dtype=np.float32)
        p = self.backend.Projection(0, self.array(eye[0] * 0), self.array(eye))
        session = self.session("gemma", cfg, (p, p))
        session.qk_index = session._compact_key_class(cfg) if cfg.qk_pq else self.keys(cfg)
        n = cfg.readout_window + 109
        x = -np.ones((n, cfg.bits), np.float32)
        k = np.zeros((1, n, 1), np.float16)
        if not diffuse:
            x[1347] = 1
            k[0, 1347] = 1
        session.index.append(range(n), (self.array(x), self.array(x)))
        session.qk_index.append(self.array(k))
        session._finalize()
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
        if cfg.structured_repair:
            # Synthetic document IDs exceed the tiny model's vocabulary.
            session._project_followup = lambda snippet, query: project(snippet + query)
        intervals, _, meta = session._retrieve_adaptive(
            dense, heads, [21, 22], [3], {2, 95}, cfg.replay_budget, repair_limit=cfg.readout_window - 46
        )
        if cfg.structured_repair:
            assert meta["structure_ms"] > 0
        assert before == (session.index.memory_bytes(), session.qk_index.memory_bytes())
        assert intervals and meta["recall_intervals"] == intervals
        if diffuse:
            assert [cached for cached, _ in calls] == [True] + [False] * 5
            assert all(len(tokens) <= 194 and tokens[-2:] == [21, 22] for _, tokens in calls)
            assert 32 < meta["recall_peaks"] <= 96
        else:
            assert any(lo <= 1347 < hi and hi - lo >= 2400 for lo, hi in intervals)
        return votes, intervals

    @pytest.mark.parametrize("mode", ADAPTIVE_MODES)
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
