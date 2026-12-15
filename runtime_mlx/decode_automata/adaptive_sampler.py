"""Adaptive sampling controls shared by CPU automata and device samplers."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass(frozen=True)
class AdaptiveSamplingConfig:
    enabled: bool = False
    dry_multiplier: float = 0.0
    dry_base: float = 1.75
    dry_allowed_length: int = 4
    dry_window: int = 1024
    dry_max_penalty: float = 8.0
    dry_max_tokens: int = 16
    dry_think_only: bool = True
    drift_warn_threshold: float = 0.0
    drift_hard_threshold: float = 0.0
    drift_temp_gain: float = 0.0
    drift_dry_boost: float = 0.0
    drift_think_only: bool = True
    edt_enabled: bool = False
    edt_t_min: float = 0.15
    edt_h_low: float = 0.15
    edt_h_high: float = 1.50
    edt_gamma: float = 0.8
    answer_temp_scale: float = 1.0
    min_p: float = 0.0
    min_p_answer: float | None = None
    branch_temp_deltas: tuple[float, ...] = ()


@dataclass(frozen=True)
class SamplingDirective:
    temp_scale: float = 1.0
    temp_add: float = 0.0
    edt_enabled: bool = False
    edt_t_min: float = 0.15
    edt_h_low: float = 0.15
    edt_h_high: float = 1.50
    edt_gamma: float = 0.8
    min_p: float = 0.0


class AdaptiveDryTracker:
    """Find previous occurrences of the current suffix within the retained window."""

    def __init__(self, window: int = 1024, exempt_ids: frozenset[int] = frozenset()):
        if window < 1:
            raise ValueError("The DRY window must contain at least one token")
        self.window = window
        self.exempt_ids = frozenset(exempt_ids)
        self.reset()

    def reset(self) -> None:
        self._end = 0
        self._tokens = {}
        self._ends = defaultdict(
            deque
        )  # Token or token pair -> chronological end positions.

    def _evict(self, key):
        ends = self._ends[key]
        ends.popleft()
        if not ends:
            del self._ends[key]

    def push(self, token_id: int) -> None:
        tokens, end = self._tokens, self._end
        if len(tokens) == self.window:
            first = end - self.window
            old = tokens.pop(first)
            self._evict(old)
            if tokens:
                self._evict((old, tokens[first + 1]))
        if tokens:
            self._ends[tokens[end - 1], token_id].append(end)
        self._ends[token_id].append(end)
        tokens[end] = token_id
        self._end += 1

    def snapshot(self) -> tuple[int, ...]:
        return tuple(self._tokens.values())

    def restore(self, snap: tuple[int, ...]) -> None:
        self.reset()
        for token_id in snap:
            self.push(token_id)

    def _longest(self, allowed_length):
        tokens, last = self._tokens, self._end - 1
        first = self._end - len(tokens)
        prefix = min(2, allowed_length)
        key = tokens[last] if prefix == 1 else (tokens[last - 1], tokens[last])
        ends = reversed(self._ends[key])
        next(ends)  # The current suffix has no continuation yet.
        # Z-algorithm on the reversed window, visiting only indexed matches.
        # The rightmost known match [left, right) lets overlapping occurrences
        # reuse exact lengths. Even a constant stream takes O(window) work.
        z, best = {}, {}
        left = right = 0
        for end in ends:
            offset = last - end
            length = prefix
            if right - offset > prefix:
                length = min(right - offset, z[offset - left])
            if offset + length >= right:
                while (
                    end - length >= first
                    and tokens[end - length] == tokens[last - length]
                ):
                    length += 1
                left, right = offset, offset + length
            z[offset] = length
            if length >= allowed_length:
                token = tokens[end + 1]
                best[token] = max(length, best.get(token, 0))
        return best

    def penalties(
        self,
        multiplier: float,
        base: float,
        allowed_length: int,
        max_penalty: float,
        max_tokens: int,
        *,
        exempt_ids: frozenset[int] = frozenset(),
    ) -> tuple[tuple[int, float], ...]:
        if (
            multiplier <= 0
            or max_penalty <= 0
            or max_tokens <= 0
            or not 1 <= allowed_length < len(self._tokens)
        ):
            return ()
        patches = []
        for token, length in self._longest(allowed_length).items():
            if token in self.exempt_ids or token in exempt_ids:
                continue
            exponent = length - allowed_length
            try:
                magnitude = min(max_penalty, multiplier * base**exponent)
            except OverflowError:
                # The power can overflow even when its product with a tiny
                # multiplier is representable. Apply the cap in log space.
                log_value = math.log(multiplier) + exponent * math.log(base)
                magnitude = (
                    max_penalty
                    if log_value >= math.log(max_penalty)
                    else math.exp(log_value)
                )
            if magnitude > 0:
                patches.append((token, -magnitude))
        patches.sort(key=lambda pair: (pair[1], pair[0]))
        return tuple(sorted(patches[:max_tokens]))


def compute_drift_stagnation(
    cycle_drift: float | None,
    warn_threshold: float,
    hard_threshold: float,
) -> float:
    """Map the current cycle distance to escape pressure on a logarithmic scale."""
    if (
        not all(
            v is not None and math.isfinite(v)
            for v in (cycle_drift, warn_threshold, hard_threshold)
        )
        or not 0 <= hard_threshold < warn_threshold
        or cycle_drift >= warn_threshold
    ):
        return 0.0
    if cycle_drift <= hard_threshold:
        return 1.0
    if hard_threshold == 0:
        return 0.0  # Limit of log(warn/drift) / log(warn/hard) for positive drift.

    def log_ratio(lower):
        delta = (warn_threshold - lower) / lower
        return (
            math.log1p(delta)
            if math.isfinite(delta)
            else math.log(warn_threshold) - math.log(lower)
        )

    return min(1.0, max(0.0, log_ratio(cycle_drift) / log_ratio(hard_threshold)))


_DEFAULT_DIRECTIVE = SamplingDirective()


def compute_edt_temperature(
    base_temp: float, entropy, directive: SamplingDirective | None, *, clip=None
):
    """Use untempered top-k entropy in nats. A device clip keeps the result on-device."""
    d = directive or _DEFAULT_DIRECTIVE
    target = base_temp * d.temp_scale + d.temp_add
    if not d.edt_enabled:
        return max(0.1 if d.temp_scale != 1.0 else 1e-4, target)
    ratio = (entropy - d.edt_h_low) / (d.edt_h_high - d.edt_h_low)
    u = clip(ratio, 0, 1) if clip is not None else min(1.0, max(0.0, ratio))
    return d.edt_t_min + u**d.edt_gamma * max(0.0, target - d.edt_t_min)
