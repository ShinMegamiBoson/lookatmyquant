"""Causal confidence windows for a single thinking segment."""

from __future__ import annotations

import math
from array import array
from bisect import bisect_left, bisect_right
from dataclasses import dataclass


@dataclass(frozen=True)
class BeliefMonitorConfig:
    enabled: bool = False
    window_toks: int = 64
    churn_window_toks: int = 256
    min_settled_think_toks: int = 512
    settled_max_entropy: float = 0.32
    settled_min_margin: float = 6.2
    min_churn_think_toks: int = 4096
    churn_max_margin: float = 5.3
    churn_min_graph_revisits: int = 4
    long_churn_think_toks: int = 24576
    long_churn_max_margin: float = 5.2
    consolidation_budget_toks: int = 2048
    consolidation_cue: str = (
        "\nConsolidate now: compare the candidate conclusions already derived, verify the key "
        "constraint once, and finish thinking with the best-supported answer.\n"
    )

    def __post_init__(self):
        if self.window_toks < 1 or self.churn_window_toks < 1:
            raise ValueError("Belief monitor windows must contain at least one token")


def _window_deviation(values: array, start: int, threshold: float) -> float:
    # The sign of this sum compares the finite mean to the threshold. In
    # particular, an empty window or samples all equal to the threshold
    # satisfy neither strict inequality, even for non-binary-exact cutoffs.
    window = values[start:]
    try:
        return math.fsum(v - threshold for v in window if math.isfinite(v))
    except OverflowError:
        from statistics import mean

        return mean(v for v in window if math.isfinite(v)) - threshold


class BeliefMonitor:
    def __init__(self, config: BeliefMonitorConfig):
        self.config = config
        self._positions = array("q")
        self._entropy = array("d")
        self._margin = array("d")
        self.settled_at = self.consolidate_at = self.force_close_at = None

    @property
    def state(self) -> str:
        if self.force_close_at is not None:
            return "FORCE_CLOSE"
        if self.consolidate_at is not None:
            return "CONSOLIDATING"
        return "SETTLED" if self.settled_at is not None else "EXPLORE"

    @property
    def deadline_think_toks(self) -> int | None:
        if self.consolidate_at is not None:
            return self.consolidate_at + self.config.consolidation_budget_toks
        return None

    def check_deadline(self, think_toks: int) -> str | None:
        """Injected tokens spend thinking budget even though they have no logits."""
        deadline = self.deadline_think_toks
        if deadline is not None and self.force_close_at is None and think_toks >= deadline:
            self.force_close_at = think_toks
            return "force_close"
        return None

    def _window_start(self, think_toks: int, width: int) -> int | None:
        first = think_toks - width + 1
        if first < self._positions[0]:
            return None
        # Injected tokens age evidence without supplying a sampled entropy or margin.
        lo = max(0, len(self._positions) - width)
        return bisect_left(self._positions, first, lo)

    def observe(
        self, entropy: float | None, margin: float | None, think_toks: int, graph_revisits: int
    ) -> str | None:
        cfg = self.config
        if not cfg.enabled:
            return None
        if self.consolidate_at is not None:
            return self.check_deadline(think_toks)
        if self._positions and think_toks <= self._positions[-1]:
            raise ValueError("think_toks must increase between restores")
        self._positions.append(think_toks)
        self._entropy.append(entropy if entropy is not None and math.isfinite(entropy) else math.nan)
        self._margin.append(margin if margin is not None and math.isfinite(margin) else math.nan)
        if self.settled_at is None:
            if think_toks < cfg.min_settled_think_toks:
                return None
            start = self._window_start(think_toks, cfg.window_toks)
            if (
                start is not None
                and _window_deviation(self._entropy, start, cfg.settled_max_entropy) < 0
                and _window_deviation(self._margin, start, cfg.settled_min_margin) > 0
            ):
                self.settled_at = think_toks
        elif think_toks >= cfg.min_churn_think_toks:
            thresholds = []
            if graph_revisits >= cfg.churn_min_graph_revisits:
                thresholds.append(cfg.churn_max_margin)
            if think_toks >= cfg.long_churn_think_toks:
                thresholds.append(cfg.long_churn_max_margin)
            if thresholds:
                start = self._window_start(think_toks, cfg.churn_window_toks)
                if start is not None and _window_deviation(self._margin, start, max(thresholds)) < 0:
                    self.consolidate_at = think_toks
                    return "consolidate"
        return None

    def restore(self, think_toks: int) -> None:
        if think_toks < 0:
            raise ValueError("think_toks must be nonnegative")
        keep = bisect_right(self._positions, think_toks)
        if keep < len(self._positions):
            # A speculative cursor may still point into the discarded branch.
            self._positions = self._positions[:keep]
            self._entropy = self._entropy[:keep]
            self._margin = self._margin[:keep]
        if self.force_close_at is not None and self.force_close_at > think_toks:
            self.force_close_at = None
        if self.consolidate_at is not None and self.consolidate_at > think_toks:
            self.consolidate_at = None
        if self.settled_at is not None and self.settled_at > think_toks:
            self.settled_at = None

    def save_cursor(self):
        return (
            self._positions, self._entropy, self._margin, len(self._positions),
            self.settled_at, self.consolidate_at, self.force_close_at,
        )

    def rollback_cursor(self, cursor) -> None:
        (
            self._positions, self._entropy, self._margin, n,
            self.settled_at, self.consolidate_at, self.force_close_at,
        ) = cursor
        del self._positions[n:]
        del self._entropy[n:]
        del self._margin[n:]

    def telemetry(self) -> dict:
        return {
            "state": self.state,
            "settled_at": self.settled_at,
            "consolidate_at": self.consolidate_at,
            "force_close_at": self.force_close_at,
        }
