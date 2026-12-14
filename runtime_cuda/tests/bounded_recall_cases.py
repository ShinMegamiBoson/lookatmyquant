"""Run the same retrieval contracts on each backend without importing the other framework."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from runtime_mlx._bounded_common import (
    Complements,
    select_diverse_blocks,
    select_diverse_spans,
)
from runtime_mlx.bounded_kv_config import (
    BOUNDED_HELP,
    BoundedKVConfig,
    depth_layer_groups,
    interleave_rankings,
    orthogonal_rotation_np,
    parse_bounded_kv_config,
    split_prompt_for_top_query,
)


class RecallCases:
    def test_import_isolation(self):
        source = f"import sys, {self.backend.__name__}; assert '{self.other_framework}' not in sys.modules"
        subprocess.run([sys.executable, "-c", source], check=True, cwd=Path(__file__).resolve().parents[2])

    def test_modes_and_validation(self):
        for alias, bits, diverse in (("recall_qk", 1, False), ("recall_qk2", 2, False), ("recall_diverse", 0, True)):
            cfg = parse_bounded_kv_config(alias)
            assert cfg == parse_bounded_kv_config("bounded_" + alias)
            assert cfg.enable_recall and cfg.qk_bits == bits and cfg.diverse_blocks is diverse
            assert cfg.mode in BOUNDED_HELP and cfg.block_size == 4096 and cfg.block_centroids == 8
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
        ):
            with pytest.raises(ValueError, match=field):
                BoundedKVConfig(**{field: value})
        assert depth_layer_groups([0, 1, 1, 1], "upper_half") == {1: [2, 3]}
        assert depth_layer_groups([0, 1, 1, 1], "top_quarter") == {1: [3]}
        assert interleave_rankings([2, 1, 3], [2, 4, 1, 6], [4, 5], limit=6) == [2, 4, 5, 1, 6, 3]
        assert interleave_rankings([1, 1, 2], [], [1, 2], limit=5) == [1, 2]
        assert interleave_rankings([1], limit=0) == []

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
