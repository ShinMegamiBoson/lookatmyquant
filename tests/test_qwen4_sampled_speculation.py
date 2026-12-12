"""Distribution, stream isolation, and cache tests for sampled Qwen4 speculation."""
from __future__ import annotations

import importlib.util
import random
import tempfile
import unittest
import zipfile
from contextlib import closing
from itertools import combinations, zip_longest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from test_qwen4_native_mtp import FIXTURES, PROMPT
from test_qwen4_runtime import _make_mini_qwen4_fixture


def _numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu().numpy()
    if type(value).__module__.startswith("mlx"):
        import mlx.core as mx
        return np.asarray(value.astype(mx.float32))
    return np.asarray(value)


def _assert_snapshot(actual, expected, path="cache"):
    """Compare every committed slot, including the recurrent state and raw indexer ring."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            _assert_snapshot(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), path
        for i, (left, right) in enumerate(zip(actual, expected)):
            _assert_snapshot(left, right, f"{path}[{i}]")
    elif expected is None or isinstance(expected, (str, int)):
        assert actual == expected, path
    else:
        # Scalar and batched bfloat16 matmuls can differ by roundoff.
        np.testing.assert_allclose(_numpy(actual), _numpy(expected), rtol=0.01, atol=0.008, err_msg=path)


def _assert_frequencies(counts, probabilities):
    """Five binomial standard deviations, with zero-probability events forbidden."""
    n = sum(counts)
    assert n > 0
    for hits, p in zip(counts, probabilities, strict=True):
        assert abs(hits - n * p) <= 5 * np.sqrt(n * p * (1 - p)), (hits, n, p)


class _SampledSpeculationTests:
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cache_dir = Path(__file__).resolve().parents[1] / "cache"
        cache_dir.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=cache_dir)
        cls.addClassCleanup(tmp.cleanup)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            whole, _, eagle = _make_mini_qwen4_fixture(Path(tmp.name), expert_formats=("lm4", "rtr2"))
        with zipfile.ZipFile(FIXTURES / "rtr3.zip") as archive:
            archive.extractall(tmp.name)
        if cls.backend == "torch":
            from runtime_cuda.qwen4 import Qwen4CUDAModel, load_qwen4_drafter_cuda as load
            from runtime_cuda.qwen4 import model as runtime
            cls.model = Qwen4CUDAModel(whole, device="cpu", kv_mode="bf16")
            cls.stream = staticmethod(runtime.stream_qwen4_cuda)
            cls.array = staticmethod(torch.as_tensor)
        else:
            import mlx.core as mx
            from runtime_mlx.qwen4 import Qwen4MLXModel, load_qwen4_drafter_mlx as load
            from runtime_mlx.qwen4 import model as runtime
            cls.model = Qwen4MLXModel(whole, kv_mode="bf16")
            cls.stream = staticmethod(runtime.stream_qwen4)
            cls.array = staticmethod(mx.array)
        cls.addClassCleanup(cls.model.close)
        cls.runtime = runtime
        cls.drafters = {"native": load(Path(tmp.name) / "rtr3", cls.model),
                        "eagle": load(eagle, cls.model)}

    def seeded(self, seed):
        if self.backend == "torch":
            return {"generator": torch.Generator().manual_seed(seed)}
        import mlx.core as mx
        return {"key": mx.random.key(seed)}

    def generate(self, draft, **options):
        args = dict(drafter=draft, draft_steps=3, prefill_chunk=4, max_tokens=12,
                    temp=0.8, top_p=0.9, top_k=15, eos_ids={-1}, seed=518)
        return self.stream(self.model, PROMPT, **(args | options))

    def test_temperature_and_filters_per_vocabulary_row(self):
        # The cutoff crosses a token in the middle of the vocabulary. Reversing
        # the second row also catches sorting or normalization across time.
        weights = np.array([4, 1, 16, 2, 8], dtype=np.float32)
        logits = self.array(np.log(np.stack((weights, weights[::-1]))))
        for temp, top_p, top_k, expected in (
            (2, 1, 0, np.sqrt(weights)),
            (0.5, 1, 0, weights ** 2),
            (1, 1, 3, [4, 0, 16, 0, 8]),
            (1, 0.6, 0, [0, 0, 16, 0, 8]),
            (1, 0.55, 3, [0, 0, 16, 0, 0]),
        ):
            with self.subTest(temp=temp, top_p=top_p, top_k=top_k):
                actual = self.runtime._sampling_probs(logits, temp, top_p, top_k)
                row = expected / np.sum(expected)
                np.testing.assert_allclose(_numpy(actual), [row, row[::-1]], atol=1e-7, rtol=1e-6)

        # Qwen4 retains ties at the kth score and includes the next token
        # when the preceding cumulative probability equals the nucleus cutoff.
        tied = self.array([0., 0., 2., -10.])
        probs = _numpy(self.runtime._sampling_probs(tied, 1, 1, 2))
        np.testing.assert_array_equal(probs > 0, [True, True, True, False])
        flat = self.array([0., 0., 0., 0.])
        probs = _numpy(self.runtime._sampling_probs(flat, 1, 0.25, 0))
        np.testing.assert_array_equal(np.sort(probs), [0, 0, 0.5, 0.5])

    def test_identical_disjoint_and_first_rejected_prefix(self):
        q = [[0.8, 0.2, 0, 0], [0, 0, 1, 0], [0, 0.75, 0.25, 0]]
        proposals = [1, 2, 2]  # Includes two non-argmax proposals.
        bonus = [0, 0, 0, 1]
        for matches in range(4):
            with self.subTest(matches=matches):
                p = q.copy() + [bonus]
                if matches < 3:
                    p[matches] = bonus  # Disjoint support at the first mismatch.
                actual = self.runtime._verify_sampled(
                    self.array(proposals), self.array(np.float32(q)), self.array(np.float32(p)), **self.seeded(19)
                )
                self.assertEqual(actual, (proposals[:matches] + [3], matches))

    def test_target_marginal_acceptance_residual_and_bonus_laws(self):
        # Stratifying the proposal eliminates variance from drawing q itself.
        # Only proposal 0 can be rejected. Its acceptance probability is 1/6.
        q = self.array([[0.60, 0.25, 0.15]])
        p = self.array([[0.10, 0.35, 0.55], [0.25, 0.00, 0.75]])
        proposals = [self.array([i]) for i in range(3)]
        first, corrections, bonuses = np.zeros((3, 3), dtype=int)
        trials = ([0] * 12 + [1] * 5 + [2] * 3) * 32
        accepted_zero = 0
        for seed, token in enumerate(trials):
            emitted, matches = self.runtime._verify_sampled(proposals[token], q, p, **self.seeded(seed))
            self.assertEqual(len(emitted), matches + 1)
            first[emitted[0]] += 1
            if matches == 1:
                self.assertEqual(emitted[0], token)
                bonuses[emitted[1]] += 1
                accepted_zero += int(token == 0)
            else:
                self.assertEqual((matches, token), (0, 0))
                corrections[emitted[0]] += 1
        _assert_frequencies([accepted_zero, trials.count(0) - accepted_zero], [1 / 6, 5 / 6])
        _assert_frequencies(first, [0.10, 0.35, 0.55])
        _assert_frequencies(corrections, [0, 0.20, 0.80])
        _assert_frequencies(bonuses, [0.25, 0, 0.75])

    def test_second_acceptance_is_conditional_on_first(self):
        # Both proposal positions have a 1/2 chance of acceptance. Reusing the
        # same uniform would eliminate the one-match outcome entirely.
        ids = self.array([0, 0])
        q = self.array([[1., 0, 0, 0], [1., 0, 0, 0]])
        p = self.array([[0.5, 0.5, 0, 0], [0.5, 0, 0.5, 0], [0, 0, 0, 1.]])
        counts = [0, 0, 0]
        for seed in range(320):
            emitted, matches = self.runtime._verify_sampled(ids, q, p, **self.seeded(seed))
            self.assertEqual(emitted, [0] * matches + [matches + 1])
            counts[matches] += 1
        _assert_frequencies(counts, [0.5, 0.25, 0.25])

    def test_serial_and_speculative_streams_sample_the_same_joint_law(self):
        # All three streams have the same known distribution. Under p == q,
        # each speculative block contains three proposals and one target bonus.
        blocks = 64
        temp = 0.25
        scores = np.full(self.model.config.vocab_size, -20.0, dtype=np.float32)
        scores[[19, 47]] = temp * np.log([0.7, 0.3])

        def fixed_head(head, hidden):
            return self.array(np.broadcast_to(scores, (*hidden.shape[:-1], len(scores))).copy())

        with patch.object(type(self.model.lm_head), "__call__", fixed_head):
            for name, draft in {"serial": None, **self.drafters}.items():
                with self.subTest(drafter=name):
                    stream = self.generate(draft, temp=temp, top_k=2, top_p=1, max_tokens=1 + blocks * 4)
                    tokens = np.array([token for chunk in stream for token in chunk])
                    self.assertTrue(np.isin(tokens, [19, 47]).all())
                    rows = tokens[1:].reshape(blocks, 4)
                    _assert_frequencies([(rows == 19).sum(), (rows == 47).sum()], [0.7, 0.3])
                    # Check all six pairs separately. Reusing the same random
                    # draw at any two positions preserves marginals but forces
                    # their tokens to agree more often than 0.7² + 0.3².
                    for i, j in combinations(range(4), 2):
                        same = np.count_nonzero(rows[:, i] == rows[:, j])
                        _assert_frequencies([same, blocks - same], [0.58, 0.42])

    def test_real_probabilities_condition_on_the_proposed_tokens(self):
        # Replay the first block one token at a time through independent target
        # and draft caches. This checks which token and hidden state produced
        # each vocabulary row, including the one beyond the last proposal.
        for name, draft in self.drafters.items():
            with self.subTest(drafter=name):
                verify = self.runtime._verify_sampled
                with patch.object(self.runtime, "_verify_sampled", wraps=verify) as calls, closing(
                    self.generate(draft, temp=0.7, top_p=1, top_k=0)
                ) as stream:
                    first, = next(stream)
                    next(stream)
                calls.assert_called_once()
                proposals, q, p = calls.call_args.args
                self.assertEqual((len(proposals), len(q), len(p)), (3, 3, 4))
                target_cache = self.model.make_cache(max_seq=64)
                draft_cache = draft.make_cache(max_seq=64)
                _, h = self.model.prefill(PROMPT, target_cache, drafter=draft, d_kv=draft_cache, chunk=4)
                forward = self.model.forward if self.backend == "torch" else self.model
                for j, token in enumerate([first] + proposals.tolist()):
                    ids = self.array([[token]])
                    if j < len(proposals):
                        emb = self.model.embed(ids)
                        if draft.needs_wide_hidden:
                            scores, h = draft.step(emb, h, kv_cache=draft_cache)
                        else:
                            h = draft.step(emb, h, kv_cache=draft_cache)
                            scores = self.model.lm_head(h)
                        self.assert_softmax(q[j], scores, 0.7)
                    self.assert_softmax(p[j], forward(ids, cache=target_cache), 0.7)

    def assert_softmax(self, actual, logits, temp):
        row = _numpy(logits).ravel().astype(np.float64)
        exp = np.exp((row - row.max()) / temp)
        np.testing.assert_allclose(_numpy(actual), exp / exp.sum(), rtol=0.015, atol=1e-5)

    def test_seeded_interleaving_and_greedy_leave_global_rng_untouched(self):
        def global_state():
            name, keys, *position = np.random.get_state()
            state = {"Torch": torch.get_rng_state().numpy().tobytes(),
                     "NumPy": (name, keys.tobytes(), *position), "Python": random.getstate()}
            if self.backend == "mlx":
                import mlx.core as mx
                state["MLX"] = np.asarray(mx.random.state[0]).tobytes()
            return state

        def assert_unchanged(before):
            for name, state in global_state().items():
                self.assertTrue(state == before[name], f"stream changed global {name} random state")

        for name, draft in {"serial": None, **self.drafters}.items():
            with self.subTest(drafter=name):
                before = global_state()
                seeds = (0, 419)
                expected = [list(self.generate(draft, seed=s)) for s in seeds]
                self.assertNotEqual(sum(expected[0], []), sum(expected[1], []))
                streams = [self.generate(draft, seed=s) for s in seeds]
                actual = [[], []]
                for pair in zip_longest(*streams):
                    assert_unchanged(before)
                    for groups, chunk in zip(actual, pair):
                        if chunk is not None:
                            groups.append(chunk)
                self.assertEqual(actual, expected)
                # Positive-temperature verification must never run on the greedy path.
                with patch.object(self.runtime, "_verify_sampled", side_effect=AssertionError("greedy verification")):
                    plain = sum(self.generate(None, temp=0, seed=None), [])
                    for temp, seed in ((0, None), (-1, 731)):
                        self.assertEqual(sum(self.generate(draft, temp=temp, seed=seed), []), plain)
                assert_unchanged(before)

    def test_forced_rounds_commit_only_accepted_cache_slots(self):
        for name, draft in self.drafters.items():
            with self.subTest(drafter=name):
                self.check_committed_caches(draft)

    def check_committed_caches(self, draft):
        # Fix only the vocabulary scores. Embedding lookup, both models, sampled
        # proposals, verification, rollback, and cache resynchronization are live.
        schedule = [0, 1, 3, 3]
        receipts = []
        vocab = self.model.config.vocab_size
        temp, top_p, top_k = 0.6, 0.63, 4

        def scripted_head(head, hidden):
            width = hidden.shape[-2]
            r = len(receipts)
            first = 8 + 16 * r
            logits = np.full((width, vocab), -80, dtype=np.float32)
            logits[:, first:first + 5] = temp * np.log([0.32, 0.27, 0.20, 0.12, 0.09])
            if width > 1:
                self.assertEqual(width, 4)
                for j in range(schedule[r], width):
                    logits[j] = -80
                    logits[j, 160 + 4 * r + j] = 0
            return self.array(logits.reshape(*hidden.shape[:-1], vocab))

        original = self.runtime._verify_sampled

        def verify(ids, q, p, **kwargs):
            r = len(receipts)
            first = 8 + 16 * r
            expected_q = np.zeros((3, vocab))
            expected_q[:, first:first + 2] = np.array([0.32, 0.27]) / 0.59
            expected_p = np.zeros((4, vocab))
            matches = schedule[r]
            expected_p[:matches] = expected_q[:matches]
            for j in range(matches, 4):
                expected_p[j, 160 + 4 * r + j] = 1
            np.testing.assert_allclose(_numpy(q), expected_q, atol=1e-6)
            np.testing.assert_allclose(_numpy(p), expected_p, atol=1e-6)
            proposed = ids.tolist()
            self.assertTrue(all(i in (first, first + 1) for i in proposed))
            result = original(ids, q, p, **kwargs)
            self.assertEqual(result, (proposed[:matches] + [160 + 4 * r + matches], matches))
            receipts.append((proposed, result[0]))
            return result

        target, clean = [self.model.make_cache(max_seq=64) for _ in range(2)]
        causal, clean_draft = [draft.make_cache(max_seq=64) for _ in range(2)]
        _, prev = self.model.prefill(PROMPT, clean, drafter=draft, d_kv=clean_draft, chunk=4)
        options = dict(temp=temp, top_p=top_p, top_k=top_k, max_tokens=32)
        with patch.object(type(self.model.lm_head), "__call__", scripted_head), \
             patch.object(self.runtime, "_verify_sampled", verify), \
             patch.object(self.model, "make_cache", return_value=target), \
             patch.object(draft, "make_cache", return_value=causal), \
             closing(self.generate(draft, **options)) as stream:
            pending, = next(stream)
            prompt_draw = pending
            for r in range(len(schedule)):
                emitted = next(stream)
                self.assertEqual(len(receipts), r + 1, "the stream bypassed speculative verification")
                self.assertEqual(emitted, receipts[-1][1])
                for token in [pending] + emitted[:-1]:
                    extra = {"previous_hidden": prev} if self.backend == "torch" else {}
                    _, prev = self.model.prefill([token], clean, drafter=draft, d_kv=clean_draft, **extra)
                self.assertEqual((target.seen_tokens, causal.seen), (clean.seen_tokens, clean_draft.seen))
                _assert_snapshot(target.snapshot_cpu(), clean.snapshot_cpu(), "target")
                _assert_snapshot(causal.snapshot_cpu(), clean_draft.snapshot_cpu(), "draft")
                pending = emitted[-1]
        self.assertTrue(any(token != 8 + 16 * r for r, (ids, _) in enumerate(receipts) for token in ids),
                        "every proposal was the argmax")
        # Stop in the middle of a fully accepted block, then repeat with a
        # token limit that leaves room for the proposals but excludes the bonus.
        groups = [tokens for _, tokens in receipts]
        eos = groups[2][0]
        expected_eos = [prompt_draw] + groups[0] + groups[1] + [eos]
        limit = len(expected_eos) + 2
        for overrides, wanted in (({"eos_ids": {eos}}, expected_eos), ({"max_tokens": limit}, None)):
            receipts.clear()
            stats = {}
            with patch.object(type(self.model.lm_head), "__call__", scripted_head), \
                 patch.object(self.runtime, "_verify_sampled", verify):
                emitted = sum(self.generate(draft, **(options | overrides), stats_out=stats), [])
            if wanted is not None:
                self.assertEqual(emitted, wanted)
            else:
                self.assertEqual(len(emitted), limit)
                self.assertNotIn(160 + 4 * 2 + 3, emitted)  # No space for round 2's bonus.
            self.assertEqual(stats["decode_tokens"], len(emitted) - 1)


class TorchSampledSpeculationTests(_SampledSpeculationTests, unittest.TestCase):
    backend = "torch"


@unittest.skipUnless(importlib.util.find_spec("mlx"), "MLX is unavailable on this interpreter")
class MetalSampledSpeculationTests(_SampledSpeculationTests, unittest.TestCase):
    backend = "mlx"


if __name__ == "__main__":
    unittest.main()
