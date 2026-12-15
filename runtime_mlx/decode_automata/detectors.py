"""Bounded rolling indices for one sequence. Positions are exclusive token offsets."""

from __future__ import annotations

import math
import re
from collections import Counter, deque
from functools import lru_cache
from itertools import chain

_BASE = 1000003
_MASK = (1 << 64) - 1


def extend_hash(previous, token):
    return (previous * _BASE + token + 1) & _MASK


@lru_cache(maxsize=1024)
def _power(length):
    return pow(_BASE, length, 1 << 64)


def _key(hashes, end, width):
    return (hashes[end] - hashes[end - width] * _power(width)) & _MASK


class _Window:
    """Unique fingerprints cost one integer. Allocate occurrence lists on repetition."""

    def __init__(self, width):
        self.width = width
        self.entries = deque()
        self.by_key = {}

    def _insert(self, key, pos, front=False):
        prior = self.by_key.get(key)
        if prior is None:
            self.by_key[key] = pos
        elif isinstance(prior, int):
            self.by_key[key] = deque((pos, prior) if front else (prior, pos))
        elif front:
            prior.appendleft(pos)
        else:
            prior.append(pos)

    def _remove(self, key, front):
        prior = self.by_key[key]
        if isinstance(prior, int):
            del self.by_key[key]
        else:
            prior.popleft() if front else prior.pop()
            if len(prior) == 1:
                self.by_key[key] = prior[0]

    def add(self, key, pos, undo):
        evicted = [] if undo is not None else None
        while self.entries and self.entries[0][1] <= pos - self.width:
            old = self.entries.popleft()
            self._remove(old[0], True)
            if evicted is not None:
                evicted.append(old)
        self.entries.append((key, pos))
        self._insert(key, pos)
        if undo is not None:
            undo.append((self, evicted))

    def undo_add(self, evicted):
        key, _ = self.entries.pop()
        self._remove(key, False)
        for old in reversed(evicted):
            self.entries.appendleft(old)
            self._insert(*old, front=True)

    def positions(self, key):
        p = self.by_key.get(key)
        return () if p is None else ((p,) if isinstance(p, int) else reversed(p))


class _NoveltyWindow:
    """Track whether each 8-gram was absent from the preceding history."""

    def __init__(self, history, window):
        if history < 1 or window < 1:
            raise ValueError("Novelty history and window must be positive")
        self.history_limit = history
        self.window = window
        self.keys = deque()
        self.counts = Counter()
        self.nov_flags = deque()
        self.novelty_sum = 0

    def _remove_key(self, key):
        self.counts[key] -= 1
        if not self.counts[key]:
            del self.counts[key]

    def add(self, key, undo):
        fresh = int(key not in self.counts)
        old_key = old_flag = None
        if len(self.keys) == self.history_limit:
            old_key = self.keys.popleft()
            self._remove_key(old_key)
        self.keys.append(key)
        self.counts[key] += 1
        if len(self.nov_flags) == self.window:
            old_flag = self.nov_flags.popleft()
            self.novelty_sum -= old_flag
        self.nov_flags.append(fresh)
        self.novelty_sum += fresh
        if undo is not None:
            undo.append((self, (old_key, old_flag)))

    def undo_add(self, evicted):
        old_key, old_flag = evicted
        self._remove_key(self.keys.pop())
        self.novelty_sum -= self.nov_flags.pop()
        if old_key is not None:
            self.keys.appendleft(old_key)
            self.counts[old_key] += 1
        if old_flag is not None:
            self.nov_flags.appendleft(old_flag)
            self.novelty_sum += old_flag


class _DriftStats:
    def __init__(self):
        self.taps = self.low_drift_taps = self.consec_low_drift = 0
        self.valid_drift_64 = self.valid_cycle_drift = 0
        self.min_drift_64 = self.min_cycle_drift = self.last_drift = None
        self.sum_drift_64 = 0.0
        self.cycle_samples = []

    def _drift_snapshot(self):
        return (
            self.taps,
            self.valid_drift_64,
            self.valid_cycle_drift,
            self.min_drift_64,
            self.min_cycle_drift,
            self.sum_drift_64,
            self.low_drift_taps,
            self.last_drift,
            self.cycle_samples.copy(),
        )

    def _restore_drift(self, snapshot):
        (
            self.taps,
            self.valid_drift_64,
            self.valid_cycle_drift,
            self.min_drift_64,
            self.min_cycle_drift,
            self.sum_drift_64,
            self.low_drift_taps,
            self.last_drift,
            self.cycle_samples,
        ) = snapshot

    def observe(self, drift_64, min_cycle_drift, *, threshold, mature, consecutive):
        self.taps += 1
        if drift_64 is not None and math.isfinite(drift_64):
            self.valid_drift_64 += 1
            self.sum_drift_64 += drift_64
            if self.min_drift_64 is None or drift_64 < self.min_drift_64:
                self.min_drift_64 = drift_64
        else:
            drift_64 = None
        if min_cycle_drift is None or not math.isfinite(min_cycle_drift):
            self.consec_low_drift = 0
            self.last_drift = None
            return None
        self.last_drift = (drift_64, min_cycle_drift)
        if self.min_cycle_drift is None or min_cycle_drift < self.min_cycle_drift:
            self.min_cycle_drift = min_cycle_drift
        self.valid_cycle_drift += 1
        if len(self.cycle_samples) < 256:
            self.cycle_samples.append(min_cycle_drift)
        else:
            # Deterministic reservoir sampling. The counter is also the PRNG input,
            # so a speculative rollback exactly reproduces sample replacements.
            n = self.valid_cycle_drift
            x = n * 0x9E3779B97F4A7C15 & _MASK
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & _MASK
            x = (x ^ (x >> 27)) * 0x94D049BB133111EB & _MASK
            index = (x ^ (x >> 31)) % n
            if index < 256:
                self.cycle_samples[index] = min_cycle_drift
        low = threshold is not None and min_cycle_drift <= threshold
        self.low_drift_taps += int(low)
        if low and mature:
            self.consec_low_drift += 1
            if self.consec_low_drift >= consecutive:
                self.consec_low_drift = 0
                return True
        else:
            self.consec_low_drift = 0
        return None

    def drift_summary(self):
        samples = sorted(self.cycle_samples)
        p10 = None
        if samples:
            pos = (len(samples) - 1) * 0.1
            i = int(pos)
            p10 = samples[i] + (pos - i) * (samples[math.ceil(pos)] - samples[i])
        return {
            "taps": self.taps,
            "min_drift_64": self.min_drift_64,
            "min_cycle_drift": self.min_cycle_drift,
            "low_drift_taps": self.low_drift_taps,
            "mean_drift_64": self.sum_drift_64 / self.valid_drift_64 if self.valid_drift_64 else None,
            "p10_cycle_drift": p10,
        }


class Detectors:
    def __init__(self, config, start=0):
        self.config = config
        self.first_hit = {}
        for width, hits, window, reason in (
            (24, config.ngram_24_hits, config.ngram_24_window, "windowed_ngram"),
            (32, config.ngram_32_hits, config.ngram_32_window, "windowed_ngram"),
            (32, config.macro_32_hits, config.macro_32_window, "macro_cycle"),
        ):
            if hits == 1 and window > 0:
                self.first_hit.setdefault(width, reason)
        self.exact_floor = self.prose_floor = start
        self.current_len = start
        self.novelty = (
            _NoveltyWindow(config.novelty_history, config.novelty_window)
            if config.max_novelty_for_soft_loop is not None
            else None
        )
        self.anchors = _Window(config.periodic_max_period + 1)
        self.grams24 = _Window(config.ngram_24_window)
        self.grams32 = _Window(
            max(
                config.ngram_32_window if config.ngram_32_hits else 0,
                config.macro_32_window if config.macro_32_hits else 0,
            )
        )
        self.periods = {}
        self.pending24 = []
        self.pending32 = []
        self.near_until = 0
        self.entropy = deque(maxlen=32)
        self.entropy_total = 0.0
        self.entropy_count = 0
        self.entropy_ema = None
        self.entropy16 = deque(maxlen=16)
        self.entropy16_total = 0.0
        self.entropy16_count = 0
        self.gdn = _DriftStats()
        self.router = _DriftStats()
        self._latest_cycle_drift: float | None = None
        self.lines = deque()
        self.line_counts = Counter()

    def small_snapshot(self):
        return (
            self.exact_floor,
            self.prose_floor,
            self.near_until,
            self.periods.copy(),
            self.pending24.copy(),
            self.pending32.copy(),
            self.entropy.copy(),
            self.entropy_total,
            self.entropy_count,
            self.entropy_ema,
            self.current_len,
            self.entropy16.copy(),
            self.entropy16_total,
            self.entropy16_count,
            self.gdn._drift_snapshot(),
            self.gdn.consec_low_drift,
            self.router._drift_snapshot(),
            self.router.consec_low_drift,
            self._latest_cycle_drift,
            self.lines.copy(),
            self.line_counts.copy(),
        )

    def restore_small(self, snap):
        (
            self.exact_floor,
            self.prose_floor,
            self.near_until,
            self.periods,
            self.pending24,
            self.pending32,
            self.entropy,
            self.entropy_total,
            self.entropy_count,
            self.entropy_ema,
            self.current_len,
            self.entropy16,
            self.entropy16_total,
            self.entropy16_count,
            drift,
            self.gdn.consec_low_drift,
            router,
            self.router.consec_low_drift,
            self._latest_cycle_drift,
            self.lines,
            self.line_counts,
        ) = snap
        self.gdn._restore_drift(drift)
        self.router._restore_drift(router)

    @property
    def last_drift(self):
        return self.gdn.last_drift

    def latest_cycle_drift(self) -> float | None:
        """Last finite cycle distance from either tap in the current evidence window."""
        return self._latest_cycle_drift

    @property
    def cycle_samples(self):
        return self.gdn.cycle_samples

    @property
    def consec_low_drift(self):
        return self.gdn.consec_low_drift

    def copy_drift_from(self, previous):
        # Start fresh streaks while retaining row-level distributions across real rewinds.
        self.gdn._restore_drift(previous.gdn._drift_snapshot())
        self.router._restore_drift(previous.router._drift_snapshot())

    def observe_state_drift(self, drift_64, min_cycle_drift, *, in_think, think_toks):
        cfg = self.config
        hit = self.gdn.observe(
            drift_64,
            min_cycle_drift,
            threshold=cfg.gdn_drift_threshold,
            mature=in_think and think_toks >= cfg.gdn_drift_min_think_toks,
            consecutive=cfg.gdn_drift_consec_taps,
        )
        if self.gdn.last_drift is not None:
            self._latest_cycle_drift = self.gdn.last_drift[1]
        if hit:
            span = cfg.gdn_tap_stride * cfg.gdn_drift_consec_taps
            return "gdn_state_stall", max(self.exact_floor, self.current_len - span)

    def observe_router_drift(self, jsd_64, min_cycle_jsd, *, in_think, think_toks):
        cfg = self.config
        hit = self.router.observe(
            jsd_64,
            min_cycle_jsd,
            threshold=cfg.router_drift_threshold,
            mature=in_think and think_toks >= cfg.router_drift_min_think_toks,
            consecutive=cfg.router_drift_consec_taps,
        )
        if self.router.last_drift is not None:
            self._latest_cycle_drift = self.router.last_drift[1]
        if hit:
            span = cfg.router_tap_stride * cfg.router_drift_consec_taps
            return "router_state_stall", max(self.exact_floor, self.current_len - span)

    def drift_summary(self):
        return self.gdn.drift_summary()

    def router_drift_summary(self):
        stats = self.router.drift_summary()
        return {
            "taps": stats["taps"],
            "low_drift_taps": stats["low_drift_taps"],
            "min_jsd_64": stats["min_drift_64"],
            "mean_jsd_64": stats["mean_drift_64"],
            "min_cycle_jsd": stats["min_cycle_drift"],
            "p10_cycle_jsd": stats["p10_cycle_drift"],
        }

    def recent_entropy_16(self):
        return self.entropy16_total / self.entropy16_count if self.entropy16_count else None

    def observe_entropy(self, entropy):
        if len(self.entropy16) == self.entropy16.maxlen and self.entropy16[0] is not None:
            self.entropy16_total -= self.entropy16[0]
            self.entropy16_count -= 1
        self.entropy16.append(entropy)
        if entropy is not None:
            self.entropy16_total += entropy
            self.entropy16_count += 1
        if len(self.entropy) == self.entropy.maxlen and self.entropy[0] is not None:
            self.entropy_total -= self.entropy[0]
            self.entropy_count -= 1
        self.entropy.append(entropy)
        if entropy is not None:
            self.entropy_total += entropy
            self.entropy_count += 1
            alpha = self.config.entropy_ema_alpha
            self.entropy_ema = (
                entropy if self.entropy_ema is None else (1 - alpha) * self.entropy_ema + alpha * entropy
            )

    def soft_ok(self):
        ceiling = self.config.max_entropy_for_soft_loop
        ratio = self.config.entropy_ema_ratio
        if ceiling is not None and ratio is not None and self.entropy_ema is not None:
            ceiling = min(ceiling, max(self.config.entropy_floor, ratio * self.entropy_ema))
        return (
            ceiling is None
            or not self.entropy_count
            or self.entropy_total <= ceiling * self.entropy_count
        )

    def novelty_ok(self):
        nov = self.novelty
        return (
            nov is None
            or len(nov.nov_flags) < nov.window
            or nov.novelty_sum <= self.config.max_novelty_for_soft_loop * len(nov.nov_flags)
        )

    def line(self, line, start, end, eligible):
        cfg = self.config
        if not cfg.param_line_hits or not cfg.param_line_window:
            return None
        key = None
        if eligible and len(line) >= cfg.param_min_line_chars and "&" not in line and "\\" not in line:
            key = re.sub(r"\d+", "#", line.strip())
            if len(line.strip()) < cfg.param_min_line_chars:
                key = None
        if len(self.lines) == cfg.param_line_window:
            stale, _ = self.lines.popleft()
            if stale is not None:
                self.line_counts[stale] -= 1
                if not self.line_counts[stale]:
                    del self.line_counts[stale]
        self.lines.append((key, start))
        if key is not None:
            self.line_counts[key] += 1
            if self.line_counts[key] >= cfg.param_line_hits - 1:
                self.near_until = max(self.near_until, end + 16)
            if self.line_counts[key] >= cfg.param_line_hits and self.soft_ok():
                return "parametric_spiral", next(pos for k, pos in self.lines if k == key)
        return None

    def _exact(self, ids, hashes, content, undo, key):
        cfg = self.config
        n = len(ids)
        if not cfg.exact_periodic_enabled or key is None:
            return None
        # Query at every offset, store one anchor in eight. A candidate lives for
        # the next seven offsets, covering periods and run boundaries off the grid.
        for prev in self.anchors.positions(key):
            period = n - prev
            if prev - 8 < self.exact_floor or period > cfg.periodic_max_period:
                break
            if period >= max(8, cfg.periodic_min_period):
                self.periods[period] = n + 7
        if n % 8 == 0:
            self.anchors.add(key, n, undo)
        for p in tuple(self.periods):
            if self.periods[p] < n:
                del self.periods[p]
        small = range(max(1, cfg.periodic_min_period), min(7, cfg.periodic_max_period) + 1)
        for p in (*small, *self.periods):
            span = max(cfg.periodic_min_span, p * cfg.periodic_min_reps)
            start = n - span
            if start < self.exact_floor or (content[n] - content[start]) * 2 <= span:
                continue
            if ids[-1] != ids[-1 - p]:
                continue
            width = span - p
            if _key(hashes, n, width) != _key(hashes, n - p, width):
                continue
            if ids[start : n - p] != ids[start + p : n]:
                continue
            while start > self.exact_floor and ids[start - 1] == ids[start + p - 1]:
                start -= 1
            return "exact_periodic", start
        return None

    def partial_cycle(self, ids, hashes, content, *, budget_exit=False):
        """Check prospective checkpoint boundaries for two already-identical periods."""
        cfg = self.config
        # Enabled prose indices already record early repeat hits in near_until.
        # An exact-only policy needs its own early signal at a prospective PUSH.
        if not cfg.exact_periodic_enabled or (
            not budget_exit
            and not cfg.ngram_non_overlapping
            and (
                cfg.ngram_24_hits
                and cfg.ngram_24_window
                or cfg.ngram_32_hits
                and cfg.ngram_32_window
                or cfg.macro_32_hits
                and cfg.macro_32_window
            )
        ):
            return False
        n = len(ids)
        small = range(max(1, cfg.periodic_min_period), min(7, cfg.periodic_max_period) + 1)
        for period in chain(small, self.periods):
            start = n - period * 2
            if (
                start >= self.exact_floor
                and content[n] - content[start] > period
                and _key(hashes, n, period) == _key(hashes, n - period, period)
                and ids[start : n - period] == ids[n - period : n]
            ):
                return True
        return False

    def _ngram(self, ids, hashes, content, width, index, pending, rules, undo):
        n = len(ids)
        if n - self.prose_floor < width:
            return None
        # Flush four neighboring offsets together. Every alignment contributes;
        # identical passages can have different separator lengths.
        if n % 4 == 0:
            for k, end in pending:
                index.add(k, end, undo)
            pending.clear()
        if (content[n] - content[n - width]) * 2 <= width:
            return None
        k = _key(hashes, n, width)
        soft = self.soft_ok() and self.novelty_ok()
        if width in self.first_hit and soft:
            pending.append((k, n))
            return self.first_hit[width], n - width
        hit = None
        if soft and (k in index.by_key or any(prev == k for prev, _ in pending)):
            positions = chain((end for prev, end in reversed(pending) if prev == k), index.positions(k))
            counts = [1] * len(rules)
            last_accepted = [n] * len(rules)
            gram = ids[n - width : n]
            for end in positions:
                distance = n - end
                if distance >= index.width:
                    break
                if ids[end - width : end] != gram:  # verify rolling-hash collisions
                    continue
                for j, (hits, window, reason) in enumerate(rules):
                    if window > distance and hits > 0:
                        if self.config.ngram_non_overlapping and end > last_accepted[j] - width:
                            continue
                        last_accepted[j] = end
                        self.near_until = max(self.near_until, n + 16)
                        counts[j] += 1
                        if counts[j] >= hits:
                            hit = (reason, end - width)
                            break
                if hit:
                    break
        pending.append((k, n))
        return hit

    def token(self, ids, hashes, content, prose, undo):
        cfg = self.config
        n = self.current_len = len(ids)
        k8 = (
            _key(hashes, n, 8)
            if n - self.exact_floor >= 8 and (cfg.exact_periodic_enabled or self.novelty is not None)
            else None
        )
        if k8 is not None and self.novelty is not None:
            self.novelty.add(k8, undo)
        exact = self._exact(ids, hashes, content, undo, k8)
        if exact:
            return exact
        if not prose:
            self.prose_floor = len(ids)
            return None
        if cfg.ngram_24_hits and cfg.ngram_24_window:
            hit = self._ngram(
                ids,
                hashes,
                content,
                24,
                self.grams24,
                self.pending24,
                ((cfg.ngram_24_hits, cfg.ngram_24_window, "windowed_ngram"),),
                undo,
            )
            if hit:
                return hit
        if (cfg.ngram_32_hits and cfg.ngram_32_window) or (cfg.macro_32_hits and cfg.macro_32_window):
            return self._ngram(
                ids,
                hashes,
                content,
                32,
                self.grams32,
                self.pending32,
                (
                    (cfg.ngram_32_hits, cfg.ngram_32_window, "windowed_ngram"),
                    (cfg.macro_32_hits, cfg.macro_32_window, "macro_cycle"),
                ),
                undo,
            )
        return None
