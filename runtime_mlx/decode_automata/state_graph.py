"""Causal overlap graph for the sampled tokens of one thinking segment."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from operator import itemgetter


@dataclass(frozen=True)
class StateGraphConfig:
    enabled: bool = False
    block_size: int = 64
    horizon_blocks: int = 32
    min_blocks_before_check: int = 6
    min_block_gap: int = 3
    max_df_fraction: float = 0.35
    min_rare_tokens: int = 6
    overlap_threshold: float = 0.45
    trigger_revisits: int = 5
    trigger_streak: int = 3
    sketch_repel_top_k: int = 32

    def __post_init__(self):
        if self.block_size < 1:
            raise ValueError("block_size must be positive")


@dataclass(frozen=True)
class CycleHit:
    """detected_at counts the triggering token. history[:cycle_entry_pos] precedes the source."""

    detected_at: int
    cycle_entry_pos: int
    total_revisits: int
    streak: int
    repel_token_ids: tuple[int, ...]


# Completed blocks share their immutable prefixes across speculative branches.
# Observations retain order and absolute positions even when generation skips
# tokens (e.g. an injected cue between two sampled thinking tokens).
@dataclass(frozen=True, slots=True, eq=False)
class _Block:
    parent: _Block | None
    depth: int
    observations: tuple[tuple[int, int], ...]  # (one-based generated length, token ID)
    terms: frozenset[int]
    revisits: int
    streak: int
    max_streak: int
    triggers: int

    @property
    def end(self) -> int:
        return self.observations[-1][0] if self.depth else 0


_ROOT = _Block(None, 0, (), frozenset(), 0, 0, 0, 0)


class ReasoningStateGraph:
    """Track complete blocks causally and retain sampled positions for exact rewinds."""

    def __init__(self, config: StateGraphConfig, alphabet=None):
        self.config = config
        self.df: Counter[int] = Counter()
        self._tail = _ROOT
        self._pending: list[tuple[int, int]] = []
        self._excluded = set()
        if config.enabled and alphabet is not None:
            for name in ("special_ids", "whitespace_ids", "turn_starts"):
                self._excluded.update(getattr(alphabet, name, ()))
            for name in ("think_open_id", "think_close_id", "final_channel_id", "eos_id"):
                token = getattr(alphabet, name, None)
                if token is not None:
                    self._excluded.add(token)

    @property
    def total_revisits(self) -> int:
        return self._tail.revisits

    @property
    def streak(self) -> int:
        return self._tail.streak

    def observe_token(self, tok_id: int, gen_len: int) -> CycleHit | None:
        """Observe a sampled thinking token at its one-based generated length."""
        if not self.config.enabled:
            return None
        pending = self._pending
        if gen_len <= (pending[-1][0] if pending else self._tail.end):
            raise ValueError("gen_len must increase between restores")
        pending.append((gen_len, tok_id))
        if len(pending) < self.config.block_size:
            return None
        return self._complete_block()

    def _back_edges(self, terms: frozenset[int], depth: int) -> tuple[_Block | None, int]:
        cfg = self.config
        if depth < cfg.min_blocks_before_check:
            return None, 0
        cutoff = max(2, int(depth * cfg.max_df_fraction))
        current = {t for t in terms if self.df[t] <= cutoff}
        if not current or len(current) < cfg.min_rare_tokens:
            return None, 0

        earliest = None
        edges = 0
        source = self._tail
        while source.depth and depth - source.depth <= cfg.horizon_blocks:
            if depth - source.depth >= cfg.min_block_gap:
                # The intersection inherits the current set's rarity filter.
                # The denominator must also use the source's size at today's cutoff.
                shared = len(current & source.terms)
                if shared or cfg.overlap_threshold <= 0:
                    source_size = sum(self.df[t] <= cutoff for t in source.terms)
                    size = min(len(current), source_size)
                    if (
                        size
                        and size >= cfg.min_rare_tokens
                        and shared / size >= cfg.overlap_threshold
                    ):
                        earliest = source
                        edges += 1
            source = source.parent
        return earliest, edges

    def _complete_block(self) -> CycleHit | None:
        cfg = self.config
        parent = self._tail
        depth = parent.depth + 1
        observations = tuple(self._pending)
        self._pending = []
        terms = frozenset(t for _, t in observations)
        self.df.update(terms)
        earliest, edges = self._back_edges(terms, depth)
        revisits = parent.revisits + edges
        streak = parent.streak + 1 if edges else 0
        triggered = earliest is not None and (
            revisits >= cfg.trigger_revisits or streak >= cfg.trigger_streak
        )
        self._tail = _Block(
            parent,
            depth,
            observations,
            terms,
            revisits,
            streak,
            max(parent.max_streak, streak),
            parent.triggers + triggered,
        )
        if not triggered:
            return None
        cycle_terms = set()
        block = self._tail
        while block is not earliest.parent:
            cycle_terms.update(block.terms)
            block = block.parent
        cycle_terms.difference_update(self._excluded)
        sketch = sorted(cycle_terms, key=lambda t: (self.df[t], t))[: cfg.sketch_repel_top_k]
        return CycleHit(
            observations[-1][0], earliest.observations[0][0] - 1, revisits, streak, tuple(sketch)
        )

    def _move_tail(self, target: _Block) -> None:
        """Undo removed documents and count recovered ones up to their common prefix."""
        old, new = self._tail, target
        while old is not new:
            if old.depth >= new.depth:
                for t in old.terms:
                    self.df[t] -= 1
                    if self.df[t] == 0:
                        del self.df[t]
                old = old.parent
            else:
                self.df.update(new.terms)
                new = new.parent
        self._tail = target

    def restore(self, gen_len: int) -> None:
        """Retain observations at generated lengths up to and including gen_len."""
        if not self.config.enabled:
            return
        if gen_len < 0:
            raise ValueError("gen_len must be nonnegative")
        block, pending = self._tail, self._pending
        while block.end > gen_len:
            pending = block.observations
            block = block.parent
        self._move_tail(block)
        if pending is not self._pending or (pending and pending[-1][0] > gen_len):
            keep = bisect_right(pending, gen_len, key=itemgetter(0))
            self._pending = list(pending[:keep])

    def save_cursor(self):
        """Mark this branch in constant time, including any unfinished block."""
        return self._tail, self._pending, len(self._pending)

    def rollback_cursor(self, cursor) -> None:
        """Restore a saved cursor, including across an intervening stack rewind."""
        block, pending, length = cursor
        self._move_tail(block)
        # A saved pending list is append-only. Slice before growing a new branch.
        self._pending = pending[:length]

    def telemetry(self) -> dict[str, int]:
        tail = self._tail
        return {
            "blocks": tail.depth,
            "revisits": tail.revisits,
            "max_streak": tail.max_streak,
            "cycle_triggers": tail.triggers,
        }
