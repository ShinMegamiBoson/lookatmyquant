"""Lossless target sampling over DSpark and copied continuations."""

from __future__ import annotations

import mlx.core as mx

from ...inkling_codec import SuffixCopyIndex, select_optimal_eagle2_subtree
from ..fast_kernels import DECODE_SPLIT_BOUNDARIES, make_tree_spec
from .native_m4 import get_runner


class StackedSpeculator:
    """A proposal only decides which target distributions to compute together."""

    def __init__(self, model, drafter, prompt, limit):
        self.model = model
        self.drafter = drafter
        self.taps = drafter.target_layer_ids if drafter is not None else ()
        self.score = model.lm_head.draft_scorer(drafter.shortlist_ids) if drafter is not None else None
        self.copy = SuffixCopyIndex()
        self.copy.ingest(prompt)
        self.rounds = self.copies = self.copied = self.branches = self.nodes = 0
        self.limit = limit or (8 if model.store.resident else 4)
        # The stacked trellis consumes substantially more time per extra
        # candidate than the classic model. Streaming adds cold expert reads.
        first, increment = (15.0, 4.5) if model.store.resident else (45.0, 32.0)
        self.cost = {n: first + increment * (n - 1) for n in range(1, self.limit + 1)}

    def propose(self, anchor, seq_len, remaining):
        budget = min(remaining, self.limit)
        # The attention kernel and split count must agree with serial decode
        # for every depth, including at the exact switch to split attention.
        for boundary in DECODE_SPLIT_BOUNDARIES:
            if seq_len + 1 < boundary:
                budget = min(budget, boundary - 1 - seq_len)
                break
        if budget <= 1:
            return [anchor], None, False
        copied = self.copy.propose(anchor, remaining, enable_wide_32=False)
        if copied is not None:
            return copied[:budget], None, True
        self.copy.reset_streak()
        if self.drafter is None:
            return [anchor], None, False
        forest = self.drafter.propose_eagle2_forest_gpu(
            anchor, self.model.embed, self.score, max_depth=budget - 1,
            widths=(min(3, budget - 1), 3, 3, 2, 2, 1),
        )
        mx.eval(*forest)
        tokens, parents = select_optimal_eagle2_subtree(
            anchor, *(v.tolist() for v in forest), verify_ms=self.cost, draft_ms=2.7, max_T=budget,
        )
        return tokens, parents, False

    def step(self, anchor, cache, remaining, draw, eos, greedy, *, forced=False):
        """Draw once per visited node, including the first unmatched prediction.

        The very same target draw decides both what to emit and whether a
        precomputed child is usable. No proposal probabilities enter sampling,
        and a rejected sibling never advances the random stream.
        """
        start = cache.seq_len
        tokens, parents, copied = self.propose(anchor, start, remaining)
        size = len(tokens)
        spec = None
        if size > 1:
            spec = make_tree_spec(parents or tuple(range(-1, size - 1)))
        runner = get_runner(self.model, cache, size)
        if runner is not None:
            defer = size > 1 and (forced or not greedy)
            predictions, hidden = runner.step(
                tokens, cache, spec, self.taps, greedy=greedy, defer=defer, eos=eos,
            )
            choices = predictions if greedy else None
        else:
            if spec is not None:
                cache.begin_spec_verify()
            try:
                result = self.model.forward_all_logits(tokens, cache=cache, tap_visits=self.taps, tree_spec=spec)
                logits = result[0][0]
                predictions = mx.argmax(logits, axis=-1) if greedy else logits
                mx.eval(predictions, *result[2:])
                hidden = result[2] if self.taps else None
            except BaseException:
                mx.synchronize()
                raise
            finally:
                self.model.store.finish_token()
            choices = predictions.tolist() if greedy else None

        path, chunk = [], []
        node = 0
        while node is not None:
            path.append(node)
            tok = draw(predictions[node]) if choices is None else draw(None, choices[node])
            chunk.append(tok)
            if spec is None or tok in eos or len(chunk) == remaining:
                break
            node = next((j for j in spec["children"][node] if tokens[j] == tok), None)

        if runner is not None:
            if defer:
                runner.accept(path)
        elif spec is not None:
            cache.commit_tree_verify(path, size)
        prefix = path == list(range(len(path)))
        if self.drafter is not None:
            taps = hidden[:len(path)] if prefix else hidden[mx.array(path)]
            self.drafter.push_context(taps, start)
        if copied:
            self.copy.record_outcome(len(path) - 1, size)
            self.copies += 1
            self.copied += len(path) - 1
        self.copy.ingest(chunk)
        self.branches += int(not prefix)
        self.rounds += 1
        self.nodes += size
        return chunk
