"""Shared archive layout, retrieval policy and session lifecycle."""

from __future__ import annotations

import copy
import math
import time
from array import array
from bisect import bisect_left
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from .bounded_kv_config import (
    LARGE_READOUT,
    LARGE_REPLAY,
    XL_REPLAY,
    BoundedKVConfig,
    TurnHeaders,
    depth_layer_groups,
    format_replay_tokens,
    interleave_rankings,
    merge_intervals,
    orthogonal_rotation_np,
    split_prompt_for_recall,
    split_prompt_for_top_query,
)

BLOCK = 16384
# Keep each float32 workspace in the median and softmax reductions within 2 MiB.
_VOTE_ELEMENTS = 1 << 19


class DeviceVotes:
    """Keep pooling, row statistics and accumulation on the device until a complete vote vector is ready."""

    def _sum_last(self, x):
        # Use the same balanced reduction tree on both backends. A small error in
        # the log normalizer otherwise gets amplified by squaring and summing.
        n = x.shape[-1]
        size = 1 << (n - 1).bit_length()
        if size > n:
            x = self._pad(x, 0, size - n, 0)
        while size > 1:
            size //= 2
            x = x[..., :size] + x[..., size:]
        return x

    def _exp(self, x):
        # Both exponentials have bounded, non-positive arguments. Reduce to
        # |r| <= log(2)/2 before evaluating exp(r) with identical float32 ops.
        k = self._round(x * math.log2(math.e))
        hi = 0.693359375  # Exact leading part of log(2) for the integer product.
        r = (x - k * hi) - k * (math.log(2) - hi)
        p = 1 / math.factorial(8)
        for i in range(7, 0, -1):
            p = 1 / math.factorial(i) + r * p
        return (1 + r * p) * (2.0**k)

    def _log_normalizer(self, x):
        # x >= 1 after max subtraction. Split x = 2**k * m with 1 <= m < 2.
        # log(m) = 2 atanh((m - 1) / (m + 1)), whose argument is below 1/3.
        bits = x.view(self._int32)
        k = (bits >> 23) - 127
        m = (bits - (k << 23)).view(self._float32)
        y = (m - 1) / (m + 1)
        square = y * y
        p = 1 / 15
        for i in range(13, 0, -2):
            p = 1 / i + square * p
        return self._float(k) * math.log(2) + 2 * y * p

    def _vote_terms(self, maxima, active):
        d, mad, flat = self._center_votes(maxima, active)
        rms = self._sqrt(self._sum_last(d * d) / len(active))
        scale = self._maximum(mad * 1.4826, rms * 0.25)
        z = d / self._clip(scale, 1e-6, math.inf)
        logits = 2 * self._clip(z, -10, 20)
        logits = logits - self._max(logits, -1)[:, None]
        # Expand log-softmax in KL so the same exponential serves both sums.
        e = self._exp(logits)
        total = self._sum_last(e)
        kl = math.log(len(active)) - self._log_normalizer(total) + self._sum_last(e * logits) / total
        return z, self._where(flat, 0, self._clip(kl, 0, math.inf))

    def _vote_sum(self, z, kl, soft):
        weight, scale, cutoff = (self._sqrt(kl), 5.0, 1.35) if soft else (kl * kl, 8.0, 2.5)
        # tanh saturates at one in float32 by 10. Reuse the same exponential.
        e = self._exp(-2 * self._clip((z - cutoff) / scale, 0, 10))
        excess = (1 - e) / (1 + e)
        return self._sum_last((weight * scale * excess).swapaxes(0, 1)).reshape(-1)

    def _robust_votes(self, maxima, active, *, soft=False):
        if len(active) <= 1:
            return np.zeros(len(active), np.float32)
        terms = self._vote_terms(maxima, self._array(active, maxima))
        return self._numpy(self._vote_sum(*terms, soft))


def trimmed_z_np(s):
    """Estimate the background without the strongest five percent of votes."""
    if len(s) <= 1:
        return np.zeros_like(s)
    # Include all ties at the lower 95th-percentile order statistic.
    k = 95 * (len(s) - 1) // 100
    bg = s[s <= np.partition(s, k)[k]]
    if len(bg) < 2:
        bg = s
    return np.maximum((s - bg.mean()) / max(bg.std(), 1e-6), 0.0)


def exclude_seeds(eligible, seeds, radius):
    mask = eligible.copy()
    for c in seeds:
        mask[max(0, c - radius) : c + radius + 1] = False
    return mask


def _rank_peaks(scores, eligible, *, local=True):
    x = np.where(eligible, scores, -np.inf)
    if local:
        padded = np.pad(x, 1, constant_values=-np.inf)
        eligible = eligible & (x >= padded[:-2]) & (x >= padded[2:])
    ids = np.flatnonzero(eligible)
    return ids[np.argsort(-x[ids], kind="stable")].tolist()


def _peaks(scores, eligible, limit, threshold=0, separation=3, *, avoid=(), distance=3):
    peaks = []
    for c in _rank_peaks(scores, eligible):
        if scores[c] < threshold:
            break
        if all(abs(c - p) >= separation for p in peaks) and all(abs(c - p) >= distance for p in avoid):
            peaks.append(c)
            if len(peaks) == limit:
                break
    return peaks


def first_seeds(scores, eligible, radius):
    if not eligible.any():
        return []
    threshold = max(4.5, 0.50 * scores.max())
    seeds = _peaks(scores, eligible, 2, threshold, separation=radius)
    return seeds or _peaks(scores, eligible, 1, -np.inf, separation=radius)


def collect_peaks(hops, seeds, *, separation=3):
    """Return centers in retention order, with their source scores for growth."""
    scores, eligible = hops[0]
    if not eligible.any():
        return {}
    primary = _peaks(scores, eligible, 28, max(4.5, 0.25 * scores.max()), separation=separation)
    chosen = {c: float(scores[c]) for c in seeds}
    for (curve, mask), count, fraction in zip(hops[1:], (8, 5), (0.16, 0.20)):
        bridges = _peaks(
            curve,
            mask,
            count,
            max(4.0, fraction * curve.max()),
            separation=separation,
            avoid=chosen,
            distance=separation,
        )
        chosen.update((c, float(curve[c])) for c in bridges)

    remaining = [c for c in primary if all(abs(c - p) >= separation for p in chosen)][: max(0, 28 - len(seeds))]
    late = eligible.copy()
    late[: int(0.70 * np.flatnonzero(eligible)[-1])] = False
    tail = _peaks(scores, late, 2, 3.0, separation=separation, avoid=(*chosen, *remaining), distance=4)
    chosen.update((c, float(scores[c])) for c in (*tail, *remaining))
    if len(chosen) < 4:
        for c in _rank_peaks(scores, eligible, local=False):
            if all(abs(c - p) >= separation for p in chosen):
                chosen[c] = float(scores[c])
                if len(chosen) == 4:
                    break
    return dict(list(chosen.items())[:32])


class TurnRoleIndex:
    """Index only changes of speaker and controls that affect rendered length."""

    def __init__(self, tok_or_headers, cold_ids):
        h = tok_or_headers if isinstance(tok_or_headers, TurnHeaders) else TurnHeaders.probe(tok_or_headers)
        self.headers = h
        # A persistent NumPy view would prevent the session from appending tokens.
        self.cold = cold_ids if isinstance(cold_ids, array) else np.asarray(cold_ids, dtype=np.int32)
        self.length = len(self.cold)
        self._openings = h.user_open, h.assistant_open
        code = "H" if self.length <= 65536 else "I"
        self.starts = array(code)
        # A single bit identifies a speaker. A population count gives the number
        # of each header type between two binary searches.
        roles = bytearray()
        self._stray = array(code)
        self._legacy_delta = None
        self._has_stray = False
        end = 0
        for p in np.flatnonzero(np.isin(self.cold, list(h.controls))):
            p = int(p)
            if p < end:
                continue
            token = int(self.cold[p])
            for role, opening in enumerate(self._openings):
                if opening and token == opening[0] and tuple(self.cold[p : p + len(opening)]) == opening:
                    self.starts.append(p)
                    roles.append(role)
                    end = p + len(opening)
                    break
            else:
                self._has_stray = True
                delta = len(h.legacy.get(token, h.separator)) - 1
                if delta or len(h.separator) != 1:
                    if self._legacy_delta is None and delta != len(h.separator) - 1:
                        self._legacy_delta = array(
                            "i", (i * (len(h.separator) - 1) for i in range(len(self._stray) + 1))
                        )
                    self._stray.append(p)
                    if self._legacy_delta is not None:
                        self._legacy_delta.append(self._legacy_delta[-1] + delta)
        self._assistants = int.from_bytes(np.packbits(roles, bitorder="little").tobytes(), "little")
        self.internal = bool(self.starts and self.starts[-1] > 0)
        # A template can place a beginning-of-sequence token or system preamble
        # before a lone user message. Neither introduces a second speaker.
        if len(self.starts) == 1 and self.starts[0] == len(h.preamble) and not self._role(0):
            self.internal = tuple(self.cold[: self.starts[0]]) != h.preamble

    def _role(self, i):
        return (self._assistants >> i) & 1

    def _end(self, i):
        return self.starts[i] + len(self._openings[self._role(i)])

    @property
    def turns(self):
        return [(start, self._end(i), self._role(i)) for i, start in enumerate(self.starts)]

    @property
    def nbytes(self):
        offsets = (self.starts, self._stray, self._legacy_delta)
        return sum(len(a) * a.itemsize for a in offsets if a is not None) + (len(self.starts) + 7) // 8

    def _ranges(self, intervals, tagged, legacy):
        """Clip partial headers identically for measurement and final rendering."""
        for lo, hi in merge_intervals(intervals):
            if not 0 <= lo < hi <= self.length:
                raise ValueError("Replay outside archive")
            i = bisect_left(self.starts, lo)
            j = bisect_left(self.starts, hi)
            prefix = ()
            if not legacy:
                if i and (i == len(self.starts) or self.starts[i] != lo):
                    if tagged:
                        prefix = self.headers.tags[self._role(i - 1)]
                    lo = max(lo, self._end(i - 1))
                if j:
                    hi = max(hi, self._end(j - 1))
            yield lo, hi, i, j, prefix

    def rendered_length(self, intervals, *, preserve_roles=True, legacy=False):
        h = self.headers
        legacy = legacy or not h.user_open
        tagged = preserve_roles and self.internal
        sep = len(h.separator)
        if legacy:
            changes = [len(h.legacy.get(opening[0], h.separator)) - 1 if opening else 0 for opening in self._openings]
        else:
            changes = [(len(h.tags[i]) if tagged else sep) - len(opening) for i, opening in enumerate(self._openings)]
        total = 0
        for lo, hi, i, j, prefix in self._ranges(intervals, tagged, legacy):
            if total:
                total += sep
            assistants = ((self._assistants >> i) & ((1 << (j - i)) - 1)).bit_count()
            total += hi - lo + len(prefix) + (j - i - assistants) * changes[0] + assistants * changes[1]
            if self._stray:
                a, b = bisect_left(self._stray, lo), bisect_left(self._stray, hi)
                if legacy and self._legacy_delta is not None:
                    total += self._legacy_delta[b] - self._legacy_delta[a]
                else:
                    total += (b - a) * (sep - 1)
        return total

    def format_intervals(self, intervals, *, preserve_roles=True, max_tokens=None, legacy=False):
        h = self.headers
        legacy = legacy or not h.user_open
        tagged = preserve_roles and self.internal
        result = []

        def append(lo, hi):
            tokens = self.cold[lo:hi].tolist()
            if not self._has_stray and not (legacy and self.starts):
                result.extend(tokens)
                return
            for token in tokens:
                if token in h.controls:
                    result.extend(h.legacy.get(token, h.separator) if legacy else h.separator)
                else:
                    result.append(token)

        for lo, hi, i, j, prefix in self._ranges(intervals, tagged, legacy):
            if result:
                result.extend(h.separator)
            result.extend(prefix)
            if not legacy:
                for k in range(i, j):
                    append(lo, self.starts[k])
                    result.extend(h.tags[self._role(k)] if tagged else h.separator)
                    lo = self._end(k)
            append(lo, hi)
        return result if max_tokens is None else result[:max_tokens]


@dataclass
class _Replay:
    """Per-query inputs referencing the session's document indexes."""

    turns: TurnRoleIndex
    query_ids: list[int]
    cfg: BoundedKVConfig
    ngrams: Callable[[], FastNgramIndex]
    structure: Callable[[], StructureIndex] | None = None
    suffix_length: int = 0
    structure_ms: float = 0.0

    @property
    def scale(self):
        window = self.cfg.readout_window
        if not self.cfg.structured_repair or window == LARGE_READOUT:
            return 1.0
        return max(1.0, (window - len(self.query_ids) - max(32, self.suffix_length)) / 8000.0)

    def query_links(self, mask, initial):
        return self.ngrams().query_links(self.query_ids, mask, initial)

    def allocate(self, values, budget, *, points=None):
        return allocate_windows(
            values,
            self.turns.length,
            micro_span=self.cfg.micro_span,
            budget_tokens=budget,
            separator_tokens=len(self.turns.headers.separator),
            measure=self.turns.rendered_length,
            distributed=points is not None,
            points=points,
            readout_window=self.cfg.readout_window,
            scale=self.scale if self.cfg.structured_repair else None,
        )


def _normalize_evidence(x, mask):
    if not mask.any():
        return np.zeros_like(x)
    scale = max(0.01, float(np.quantile(x[mask], 0.99)), float(x.max()) * 0.35)
    return x / scale


def _spread(x, weights=(0.45, 0.8, 1, 0.8, 0.45)):
    p = np.pad(x, len(weights) // 2)
    return np.maximum.reduce([w * p[i : i + len(x)] for i, w in enumerate(weights)])


def bridge_gain(reference, updated, valid):
    """Reward newly prominent matches after accounting for nearby first-pass evidence."""
    if valid.sum() < 8:
        return updated
    sx = max(1.0, float(np.quantile(reference[valid], 0.98)))
    sy = max(1.0, float(np.quantile(updated[valid], 0.98)))
    prior = reference * (sy / sx)
    expected = _spread(np.where(valid, prior, 0), (0.65, 1, 0.65))
    return np.where(valid, 0.55 * updated + 1.15 * np.maximum(0, updated - expected), 0)


def _raw_cost(windows, sep):
    return sum(b - a for a, b in windows) + max(0, len(windows) - 1) * sep


def _fingerprints(ids, width):
    """Unsigned polynomial fingerprints, including wraparound at 64 bits."""
    size = max(0, len(ids) - width + 1)
    hashes = np.asarray(ids[:size], dtype=np.uint64).copy()
    for j in range(1, width):
        hashes *= np.uint64(1_000_003)
        hashes += ids[j : j + size]
    return hashes


class Postings(NamedTuple):
    keys: np.ndarray
    offsets: np.ndarray
    spans: np.ndarray
    weights: np.ndarray


class Edges(NamedTuple):
    edge_u: np.ndarray
    edge_v: np.ndarray
    edge_w: np.ndarray


class FastNgramIndex:
    """Host-only postings and aggregated span pairs. No query enters the build."""

    def __init__(self, cold_ids, micro_span=BoundedKVConfig.micro_span):
        ids = np.asarray(cold_ids, dtype=np.uint64).reshape(-1)
        self.length = len(ids)
        self.nspans = math.ceil(self.length / micro_span)
        self.tables = []
        codes, weights = [], []
        if len(ids) >= 16:
            for width, factor in enumerate((0.32, 1.0, 0.85, 0.5), 1):
                h = _fingerprints(ids, width)
                order = h.argsort(kind="stable")
                ordered = h[order]
                starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
                counts = np.diff(np.r_[starts, len(h)])
                freq = np.repeat(counts, counts)
                cap = 12 if width == 1 else 64
                rare = counts <= cap
                offsets = np.r_[0, counts[rare].cumsum()].astype(np.int32)
                self.tables.append(
                    Postings(
                        ordered[starts[rare]],
                        offsets,
                        (order[freq <= cap] // micro_span).astype(np.int32),
                        factor / np.sqrt(counts[rare]),
                    )
                )
                cap = 5 if width == 1 else 10
                keep = (freq >= 2) & (freq <= cap)
                positions, keys, freq = order[keep], ordered[keep], freq[keep]
                # A group has at most cap positions. Pair entire diagonals of
                # the sorted posting list, never individual tokens in Python.
                for shift in range(1, cap):
                    a, b = positions[:-shift], positions[shift:]
                    ok = (keys[:-shift] == keys[shift:]) & (b - a >= 96)
                    u, v = a[ok] // micro_span, b[ok] // micro_span
                    # Stable sorting keeps each pair in document order.
                    codes.append((u.astype(np.uint64) << 32) | v.astype(np.uint64))
                    weights.append(factor / np.sqrt(freq[:-shift][ok] - 1))
        if codes:
            keys, inverse = np.unique(np.concatenate(codes), return_inverse=True)
            sums = np.bincount(inverse.ravel(), weights=np.concatenate(weights))
        else:
            keys, sums = np.empty(0, np.uint64), np.empty(0)
        self.edge_u = (keys >> 32).astype(np.int32)
        self.edge_v = (keys & ((1 << 32) - 1)).astype(np.int32)
        self.edge_w = np.minimum(3.2, np.sqrt(sums))

    @property
    def nbytes(self):
        return sum(x.nbytes for t in self.tables for x in t) + sum(
            x.nbytes for x in (self.edge_u, self.edge_v, self.edge_w)
        )

    def direct(self, query_ids, mask):
        q = np.asarray(query_ids, dtype=np.uint64)
        direct = np.zeros(self.nspans)
        for width, t in enumerate(self.tables, 1):
            if len(q) < width:
                break
            h = np.unique(_fingerprints(q, width))
            lookup = np.searchsorted(t.keys, h)
            inside = lookup < len(t.keys)
            matched = lookup[inside]
            matched = matched[t.keys[matched] == h[inside]]
            if not len(matched):
                continue
            starts = t.offsets[matched]
            sizes = t.offsets[matched + 1] - starts
            # Expand only the matched ranges of the compressed posting list.
            ends = sizes.cumsum()
            positions = np.arange(ends[-1]) + np.repeat(starts + sizes - ends, sizes)
            np.add.at(direct, t.spans[positions], np.repeat(t.weights[matched], sizes))
        return np.minimum(direct, 4.0) * mask

    def query_links(self, query_ids, mask, initial):
        source = _spread(initial)
        active = (source[self.edge_u] > 0.045) | (source[self.edge_v] > 0.045)
        return self.direct(query_ids, mask), Edges(self.edge_u[active], self.edge_v[active], self.edge_w[active])


def propagate(source, links, mask):
    """Five parallel segmented maxima. Equal votes occupy distinct slots."""
    u, v, w = links
    dest = np.concatenate((u, v))
    x = np.concatenate((source[v] * w, source[u] * w))
    n = len(mask)
    result = np.zeros(n)
    remaining = np.full(n, 5)
    for j in range(5):
        if not len(x):
            break
        best = np.full(n, -np.inf)
        np.maximum.at(best, dest, x)
        winners = x == best[dest]
        take = np.minimum(remaining, np.bincount(dest[winners], minlength=n))
        best[take == 0] = 0
        result += best * (0.4 * take + (0.6 if j == 0 else 0.0))
        remaining -= take
        keep = ~winners & (remaining[dest] > 0)
        dest, x = dest[keep], x[keep]
    return result * mask


def _covered_bonus(links, covered):
    u, v, w = links
    weight = np.minimum(2.0, w)
    return 0.42 * (
        np.bincount(u, weights=weight * covered[v], minlength=len(covered))
        + np.bincount(v, weights=weight * covered[u], minlength=len(covered))
    )


def _fast_peaks(scores, eligible, limit, threshold=0, separation=3, *, avoid=(), distance=3):
    """Frozen peak order, including ties. A sub-threshold neighbor cannot win."""
    if limit <= 0:
        return []
    ids = np.flatnonzero(eligible & (scores >= threshold))
    if not len(ids):
        return []
    values = scores[ids]
    adjacent = np.diff(ids) == 1
    local = np.ones(len(ids), dtype=bool)
    local[1:] &= ~adjacent | (values[1:] >= values[:-1])
    local[:-1] &= ~adjacent | (values[:-1] >= values[1:])
    ids = ids[local]
    out = []
    for i in np.argsort(-scores[ids], kind="stable"):
        c = int(ids[i])
        if all(abs(c - p) >= separation for p in out) and all(abs(c - p) >= distance for p in avoid):
            out.append(c)
            if len(out) >= limit:
                break
    return out


def _pairs(ids, shift=32):
    pairs = np.left_shift(ids[:-1], shift, dtype=np.uint64)
    pairs |= ids[1:]
    return pairs


def _groups(keys):
    """Stable order keeps the positions of each key in document order."""
    # Sorting contiguous integers avoids random key reads during argsort.
    # Pack the position as the tie breaker only when this is lossless.
    bits = max(0, len(keys) - 1).bit_length()
    if int(keys.max(initial=0)).bit_length() + bits <= 64:
        packed = np.left_shift(keys, bits, dtype=np.uint64)
        packed |= np.arange(len(keys), dtype=np.uint32)
        packed.sort()
        order = (packed & ((1 << bits) - 1)).astype(np.int32)
        packed >>= bits
        ordered = packed.astype(keys.dtype, copy=False)
    else:
        order = keys.argsort(kind="stable").astype(np.int32)
        ordered = keys[order]
    starts = np.flatnonzero(ordered[1:] != ordered[:-1]).astype(np.int32) + 1
    offsets = np.empty(len(starts) + 1 + bool(len(keys)), dtype=np.int32)
    offsets[0] = 0
    offsets[1:-1] = starts
    offsets[-1] = len(keys)
    return ordered[offsets[:-1]], offsets, order


def _rare(groups, cap):
    keys, offsets, pos = groups
    counts = np.diff(offsets)
    keep = counts <= cap
    if keep.all():
        return groups
    rare = keys[keep]
    indptr = np.empty(len(rare) + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(counts[keep], out=indptr[1:])
    return rare, indptr, pos[np.repeat(keep, counts)]


def _matches(keys, offsets, wanted):
    """Return matching query indices, posting starts and frequencies, in query order."""
    idx = keys.searchsorted(wanted)
    valid = np.flatnonzero(idx < len(keys))
    valid = valid[keys[idx[valid]] == wanted[valid]]
    idx = idx[valid]
    starts = offsets[idx]
    return valid, starts, offsets[idx + 1] - starts


class StructureIndex:
    """Immutable document features and rare postings. The archive owns cold_ids."""

    def __init__(self, cold_ids, micro_span=BoundedKVConfig.micro_span):
        ids = np.asarray(cold_ids, dtype=np.int32)
        # Keep no exported buffer on a growing archive, even if a caller retains this index.
        self.cold_ids = cold_ids if isinstance(cold_ids, array) else ids
        if ids.ndim != 1 or micro_span <= 0:
            raise ValueError("Expected a token vector and a positive block size")
        self.micro_span = micro_span
        m = (len(ids) + micro_span - 1) // micro_span
        tokens = ids.view(np.uint32)
        self.uni_keys, self.uni_offsets, self.uni_pos = _rare(_groups(tokens), 48)
        shift = max(1, int(tokens.max(initial=0)).bit_length())
        pairs = _pairs(tokens, shift)
        groups = _groups(pairs)
        self.novelty, lags = self._repeats(pairs, groups, m)
        self.bi_keys, self.bi_offsets, self.bi_pos = _rare(groups, 96)
        del groups, pairs
        # Export the canonical fixed-width pair keys for binary search.
        if shift != 32:
            high = self.bi_keys >> shift
            self.bi_keys &= (1 << shift) - 1
            high <<= 32
            self.bi_keys |= high
            del high
        self.regular, self.period = self._periods(lags, m)

    @property
    def nbytes(self) -> int:
        return sum(
            a.nbytes
            for a in (
                self.novelty,
                self.regular,
                self.period,
                self.uni_keys,
                self.uni_offsets,
                self.uni_pos,
                self.bi_keys,
                self.bi_offsets,
                self.bi_pos,
            )
        )

    def _repeats(self, pairs, groups, m):
        span = self.micro_span
        repeat = np.zeros(m * span, dtype=np.float32)
        lags = np.zeros(193, dtype=np.int64)
        # A unique leading pair guarantees a unique four-gram. Refine only
        # non-singleton groups, preserving occurrence order for equal suffixes.
        _, offsets, order = groups
        counts = np.diff(offsets)
        keep = np.repeat(counts > 1, counts)
        keep &= order < len(pairs) - 2
        idx = order[keep]
        if len(idx):
            left, right = pairs[idx], pairs[idx + 2]
            same = left[1:] == left[:-1]
            if np.any(same & (right[1:] < right[:-1])):
                perm = np.lexsort((right, left))
                idx, left, right = idx[perm], left[perm], right[perm]
                same = left[1:] == left[:-1]
            same &= right[1:] == right[:-1]
            lengths = np.diff(np.r_[0, np.flatnonzero(~same) + 1, len(idx)])
            repeat[idx + 3] = np.repeat((1.0 - 1.0 / lengths).astype(np.float32), lengths)
            dist = np.diff(idx)[same]
            lags = np.bincount(dist[(dist >= 8) & (dist <= 192)], minlength=193)
        return 1.0 - repeat.reshape(m, span).mean(1), lags

    def _periods(self, lags, m):
        ids, span = np.asarray(self.cold_ids), self.micro_span
        n = len(ids)
        regular = np.zeros(m, dtype=np.float32)
        period = np.zeros(m, dtype=np.int32)
        chunk = max(1, 262_144 // span) * span
        for d in np.argsort(-lags, kind="stable")[:12]:
            if lags[d] < 3:
                break
            # Use global offsets across chunk boundaries. Smooth only after
            # reduction so the first/last block of each chunk has both neighbors.
            p = np.zeros(m + 2, dtype=np.float32)
            eq = np.empty(min(chunk, m * span), dtype=np.float32)
            for start in range(0, n, chunk):
                stop = min(n, start + chunk)
                lo = max(start, d)
                eq[: lo - start] = 0
                eq[lo - start : stop - start] = ids[lo:stop] == ids[lo - d : stop - d]
                blocks = (stop - start + span - 1) // span
                eq[stop - start : blocks * span] = 0
                first = 1 + start // span
                p[first : first + blocks] = eq[: blocks * span].reshape(-1, span).mean(1)
            smooth = (p[:-2] + 2 * p[1:-1] + p[2:]) * 0.25
            period[smooth > regular] = d
            np.maximum(regular, smooth, out=regular)
        return regular, period

    def query(self, query_ids, mask, strength, direct):
        """Score only query postings, frontier neighborhoods and block arrays."""
        span, m = self.micro_span, len(mask)
        if m != len(self.novelty):
            raise ValueError("Mask and document block counts disagree")
        query = np.asarray(query_ids, dtype=np.int32).view(np.uint32)
        qpair = np.unique(_pairs(query))
        # Accumulate in double precision to avoid drift when many hits fall
        # in one block. The frozen policy normalizes float32 block scores.
        exact = np.zeros(m, dtype=np.float64)
        for keys, offsets, pos, wanted, pair in (
            (self.uni_keys, self.uni_offsets, self.uni_pos, np.unique(query), False),
            (self.bi_keys, self.bi_offsets, self.bi_pos, qpair, True),
        ):
            _, starts, counts = _matches(keys, offsets, wanted)
            if not len(starts):
                continue
            # Gather the disjoint posting slices in one pass. Each slice
            # shifts by its original start minus its start in the packed list.
            shift = starts + counts - np.cumsum(counts, dtype=np.int32)
            offsets = np.repeat(shift, counts)
            offsets += np.arange(len(offsets), dtype=np.int32)
            hits = pos[offsets]
            weights = np.repeat(1.0 / np.sqrt(counts), counts)
            np.add.at(exact, hits // span, weights if pair else 0.55 * weights)
            if pair:
                np.add.at(exact, (hits + 1) // span, 0.55 * weights)
        exact = _normalize_evidence(exact.astype(np.float32) * mask, mask)
        roots = (
            0.8 * np.minimum(exact, 2.5)
            + 0.65 * np.minimum(_normalize_evidence(direct, mask), 2.5)
            + 0.45 * np.minimum(strength, 2.5)
        ) * mask
        lexical = self._walk(roots, mask, strength, set(qpair))
        return exact, lexical, self.novelty, self.regular, self.period

    def _walk(self, roots, mask, strength, qpair):
        span = self.micro_span
        tokens = np.asarray(self.cold_ids).view(np.uint32)
        lexical = np.zeros(len(mask))
        if not len(roots) or not roots.any():
            return lexical
        frontier = _fast_peaks(roots, mask, 8, 0.25 * float(roots.max()), 4)
        if not frontier:
            return lexical
        visited = set(frontier)
        power = roots
        for depth in range(3):
            incoming = np.zeros_like(lexical)
            peak = max(0.01, max(float(power[c]) for c in frontier))
            for c in frontier:
                a, b = max(0, span * c - 24), span * c + 2 * span
                codes = _pairs(tokens[a : b + 1])
                which, starts, counts = _matches(self.bi_keys, self.bi_offsets, codes)
                weight = float(power[c]) / peak
                local = {}
                seen = set()
                for i in np.flatnonzero((counts >= 2) & (counts <= 12)):
                    key = codes[which[i]]
                    if key in seen or key in qpair:
                        continue
                    seen.add(key)
                    start, count = starts[i], counts[i]
                    rarity = 1.0 / math.sqrt(count - 1)
                    for j in self.bi_pos[start : start + count]:
                        k = int(j) // span
                        if mask[k] and abs(k - c) > 2:
                            local[k] = local.get(k, 0) + rarity
                for k, val in local.items():
                    incoming[k] += weight * min(3.5, val)
            if not incoming.any():
                break
            incoming *= 0.55 + 0.45 * np.minimum(1.5, strength)
            incoming *= mask
            scaled = _normalize_evidence(incoming, mask)
            np.maximum(lexical, scaled * (0.78**depth), out=lexical)
            active = mask.copy()
            for c in visited:
                active[max(0, c - 2) : c + 3] = False
            frontier = _fast_peaks(incoming, active, 6, 0.28 * float(incoming.max()), 3)
            if not frontier:
                break
            visited.update(frontier)
            power = incoming
        return lexical


def _cost(windows, sep, measure):
    raw = _raw_cost(windows, sep)
    return raw if measure is None else max(raw, measure(windows))


def allocate_windows(
    values,
    n,
    *,
    micro_span=BoundedKVConfig.micro_span,
    budget_tokens=BoundedKVConfig.replay_budget,
    separator_tokens=1,
    measure=None,
    distributed=False,
    points=None,
    readout_window=BoundedKVConfig.readout_window,
    scale=None,
):
    """Place compact windows for diffuse matches or grow context around strong peaks."""
    sep, budget = separator_tokens, budget_tokens
    extended = scale is not None or readout_window >= LARGE_READOUT
    scale = scale if scale is not None else 1.0

    def cost(windows):
        return _cost(windows, sep, measure)

    centers = list(values)
    if distributed:
        centers.sort(key=lambda c: (-values[c], c))

    def interval(c, width):
        p = points[c] if points is not None else c * micro_span + min(20, micro_span - 1)
        back = min(width // 4, 64) if extended else width // 2
        return max(0, p - back), min(n, p + width - back)

    gap = 5 if distributed else 32
    width = round(128 * scale) if extended else 96
    cap = round(448 * scale)
    if distributed and extended:
        width = max(64, min(width, 256, (budget // max(len(centers), 1) - sep) // 4 * 4))
    elif distributed:
        count = min(len(centers), max(1, budget // (48 + sep)))
        width = max(40, min(88, (budget // max(1, count) - sep - 2) // 4 * 4))
    windows, retained = [], []
    for c in centers:
        trial = merge_intervals(windows + [interval(c, width)], gap)
        if _raw_cost(trial, sep) <= budget:
            retained.append(c)
            windows = trial
        elif not distributed:
            break
    while retained and cost(windows) > budget:
        if distributed and width > (64 if extended else 36):
            width -= 4
        else:
            retained.pop()
        windows = merge_intervals([interval(c, width) for c in retained], gap)
    if not retained:
        return [], 0
    centers = sorted(retained)
    steps = dict.fromkeys(centers, 0)
    widths = dict.fromkeys(centers, width)
    used = cost(windows)
    rounds = 0
    while used < budget and (extended or rounds < 160):
        rounds += 1
        best = None
        current = _raw_cost(windows, sep)
        step = min(16 if distributed else 64, budget - used)
        i = 0
        for c in centers:
            inc = step
            if distributed:
                w = widths[c]
                if extended:
                    inc = min(step, cap - w)
                elif w >= 256:
                    continue
                if inc <= 0:
                    continue
                trial = merge_intervals(windows + [interval(c, w + inc)], gap)
                delta = _raw_cost(trial, sep) - current
                if delta <= 0:
                    widths[c] += inc
                    continue
                if delta > budget - used:
                    continue
                priority = math.sqrt(max(0.001, values[c])) * inc / ((w + 8) * delta)
            else:
                while i + 1 < len(windows) and c * micro_span >= windows[i][1]:
                    i += 1
                lo, hi = windows[i]
                backward = (steps[c] % 4 == 0 and lo > 0) or hi == n
                if backward and not lo:
                    continue
                trial = windows.copy()
                trial[i] = (max(0, lo - step), hi) if backward else (lo, min(n, hi + step))
                trial = merge_intervals(trial, gap)
                priority = max(0.001, values[c]) ** 2 / max(1, hi - lo)
            key = priority, values[c], -c
            if best is None or key > best[0]:
                best = key, c, trial, inc
        if best is None:
            break
        _, c, trial, inc = best
        length = cost(trial)
        if length > budget or (extended and length <= used):
            break
        windows, used = trial, length
        steps[c] += 1
        widths[c] += inc
    return windows, len(retained)


def dominant(hops, ranked, n, budget, sep, *, micro_span=BoundedKVConfig.micro_span, measure=None, scale=1.0):
    """Fit the core and satellites into the original budget, including speaker labels."""
    cap = remaining = min(round(BoundedKVConfig.replay_budget * scale), budget)
    while remaining > 0:
        windows = _dominant_plan(hops, ranked, n, remaining, sep, micro_span, scale)
        excess = _cost(windows, sep, measure) - cap
        if excess <= 0:
            return windows
        remaining -= excess
    return []


def _dominant_plan(hops, ranked, n, budget, sep, micro_span, scale):
    """Optimize a tapered core and the marginal benefit of separate supporting windows."""
    if not ranked or not n or budget <= 0:
        return []
    center = ranked[0] * micro_span
    width = min(budget, round(2400 * scale), n)
    prior = max(0, min(n - width, center - width // 3))
    if width < 256:
        return [(prior, prior + width)]
    margin = min(192, width // 5)
    left = max(0, center + micro_span + margin - width)
    right = min(n - width, center - margin)
    if left > right:
        left = right = prior
    evidence = np.zeros(len(hops[0][0]), dtype=np.float32)
    for j, (curve, mask) in enumerate(hops):
        support = np.where(mask, np.clip(curve - 2.5, 0, 6), 0)
        evidence = np.maximum(evidence, support * (1 if j == 0 else 0.8))
    positions = np.arange(len(evidence)) * micro_span + micro_span // 2
    taper = min(224, width // 4)

    def value(lo, hi):
        edge = np.minimum(positions - lo, hi - positions)
        return float((np.clip(edge / taper, 0, 1) * evidence).sum())

    candidates = [prior, left, right, *range(left, right + 1, micro_span)]
    start = max(candidates, key=lambda a: value(a, a + width) - 0.75 * abs(a - prior) / width)
    end = start + width
    windows = [(start, end)]
    spare = max(0, min(n, budget) - width)
    if not spare:
        return windows
    padded = np.pad(evidence, 1)
    satellites = []
    for c in ranked[1:]:
        a, b = max(0, c * micro_span - 40), min(n, c * micro_span + 72)
        if a < b and (a < start or b > end):
            power = evidence[c] + 0.5 * (padded[c] + padded[c + 2])
            satellites.append((c, a, b, power))
    original, best_gain = value(start, end), -np.inf
    extra_max = min(spare, round(768 * scale))
    for extra in sorted(set(range(0, extra_max + 1, 96)) | {extra_max}):
        for back in sorted(set(range(0, extra + 1, 96)) | {extra}):
            lo, hi = start - back, end + extra - back
            if lo < 0 or hi > n:
                continue
            plan, used = [(lo, hi)], hi - lo
            gain = value(lo, hi) - original
            for c, a, b, power in satellites:
                if any(x <= c * micro_span + micro_span // 2 < y for x, y in plan):
                    continue
                trial = merge_intervals(plan + [(a, b)])
                size = _raw_cost(trial, sep)
                if size <= budget:
                    gain += power * min(1, max(0, size - used) / max(1, b - a))
                    used, plan = size, trial
            gain -= 0.15 * extra / spare
            if gain > best_gain + 1e-6:
                best_gain, windows = gain, plan
    return windows


def _cover(windows, loc):
    covered = np.zeros(len(loc), dtype=bool)
    for a, b in windows:
        covered |= (loc >= a) & (loc < b)
    return covered


def _compress(windows, regular, novelty, period, exact, strength, sep, micro=BoundedKVConfig.micro_span):
    """Excise the middle of long periodic runs, protecting query and high-scoring spans."""
    if not windows or len(regular) < 8:
        return windows
    dense = (regular >= 0.58) & (novelty < 0.72) & (period <= 48)
    dense &= period > 0
    if dense.sum() < 6:
        return windows
    protected = (exact > 0.35) | (strength > 1.5)
    dense &= ~protected
    boundaries = np.flatnonzero(np.diff(dense, prepend=False, append=False))
    cuts = []
    for start, end in boundaries.reshape(-1, 2).tolist():
        if end - start >= 5:
            a, b = micro * (start + 1), micro * (end - 1)
            if b - a > sep + 48:
                cuts.append((a, b))
    if not cuts:
        return windows
    out = []
    for a, b in windows:
        cursor = a
        for x, y in cuts:
            if y <= cursor or x >= b:
                continue
            lo, hi = max(cursor, x), min(b, y)
            if hi - lo <= sep + 32:
                continue
            if lo - cursor >= 32:
                out.append((cursor, lo))
            cursor = hi
        if b - cursor >= 24:
            out.append((cursor, b))
    if out and _raw_cost(out, sep) < _raw_cost(windows, sep):
        return out
    return windows


def repair(ctx, windows, hops, budget, graph=None, *, concentrated=False):
    """Recover compact linked evidence, including separators and labels in the cap."""
    n, sep = ctx.turns.length, len(ctx.turns.headers.separator)
    micro = ctx.cfg.micro_span
    measure = ctx.turns.rendered_length
    used = _cost(windows, sep, measure)
    structured = ctx.cfg.structured_repair
    if not structured and ctx.cfg.readout_window >= LARGE_READOUT:
        budget = min(budget, used + 1536)
    if not windows or budget - used < 40 or n < 256:
        return windows
    scores, mask = hops[0]
    strength = np.minimum(_normalize_evidence(scores, mask), 2.5)
    for curve, valid in hops[1:]:
        strength = np.maximum(strength, 0.72 * np.minimum(_normalize_evidence(curve, valid), 2.5))
    loc = np.arange(len(mask)) * micro + micro // 2
    covered = _cover(windows, loc)
    direct, links = graph if graph is not None else ctx.query_links(mask, strength)
    source = _spread(strength) * (0.2 + 0.8 * covered) + 0.9 * direct
    linked = propagate(source, links, mask)
    evidence = 1.8 * direct + 0.24 * strength + linked
    evidence += 0.31 * propagate(np.minimum(linked, 2.5), links, mask)
    forward = 72 if concentrated else 88
    if not structured:
        if ctx.cfg.readout_window < LARGE_READOUT:
            forward = 64
        plan, steps, blocked = windows, 32, covered
        saved = 0
        candidates = _peaks(evidence, mask & ~covered, 112, 0.35, 2)
        bounds = {c: (max(0, micro * c - 24), min(n, micro * c + forward)) for c in candidates}
    else:
        index = ctx.structure()
        start = time.perf_counter()
        exact, lexical, novelty, regular, period = index.query(ctx.query_ids, mask, strength, direct)
        ctx.structure_ms = 1000 * (time.perf_counter() - start)
        structural = 0.85 * np.minimum(exact, 2.5) + 0.68 * np.minimum(lexical, 2.5)
        structural *= mask
        uncovered = mask & ~covered
        outside = _fast_peaks(structural, uncovered, 10, 0.15, 3)
        inside = _fast_peaks(structural, mask & covered, 10, 0.15, 3)
        missing = sum(float(structural[c]) for c in outside)
        retained = sum(float(structural[c]) for c in inside)
        uncertainty = missing / max(0.01, missing + retained)
        plan = _compress(windows, regular, novelty, period, exact, strength, sep, micro)
        if plan != windows:
            measured = _cost(plan, sep, measure)
            if measured <= used:
                used = measured
                covered = _cover(plan, loc)
            else:
                plan = windows
        saved = max(0, _raw_cost(windows, sep) - _raw_cost(plan, sep))
        structural_mode = missing > 0 and missing >= 0.5 * retained
        aggressive = structural_mode or saved > 0
        multiplier = ctx.scale
        extra = round(1536 * multiplier)
        if not aggressive:
            budget = min(budget, used + extra)
        elif concentrated and not saved:
            budget = min(
                budget,
                used
                + extra
                + (
                    int(2048 * uncertainty)
                    if ctx.cfg.readout_window == LARGE_READOUT
                    else round(2048 * multiplier * uncertainty)
                ),
            )
        scale = max(0.1, float(np.quantile(evidence[mask], 0.99)), 0.25 * float(evidence.max()))
        mix = 0.18 + 0.52 * uncertainty
        evidence = evidence + scale * mix * structural
        if saved:
            p = np.pad(regular, 2)
            edges = np.maximum(p[:-4], p[4:]) - regular
            edges = np.maximum(edges, 0) * novelty
            proximity = _spread(strength, (0.4, 0.65, 1, 0.65, 0.4))
            evidence += scale * edges * (0.6 + proximity)
            evidence *= 1 - 0.48 * regular * (exact < 0.1)
        candidates = _fast_peaks(evidence, mask & ~covered, 112, 0.35, 2)
        for c in outside:
            if c not in candidates:
                candidates.append(c)
        blocked = np.zeros(len(mask), dtype=bool)
        steps = min(64, round(48 * multiplier))
        if ctx.cfg.readout_window == LARGE_READOUT and not aggressive:
            steps = 32
        bounds = {}
        for c in candidates:
            back, ahead = 24, forward
            if structural_mode and structural[c] > 0.35:
                d = int(period[c])
                if regular[c] >= 0.32 and d >= 48:
                    back = min(64, max(32, d // 3))
                    ahead = min(208, max(forward, d + 24))
                elif lexical[c] > exact[c]:
                    back, ahead = 36, max(ahead, 104)
            if saved and novelty[c] > 0.68:
                back, ahead = max(back, 48), max(ahead, 128)
            bounds[c] = max(0, micro * c - back), min(n, micro * c + ahead)
    for _ in range(steps):
        if structured and budget - used < 24:
            break
        current = _raw_cost(plan, sep)
        bonus = _covered_bonus(links, covered)
        best = None
        for c, (a, b) in bounds.items():
            if covered[c] or blocked[c]:
                continue
            trial = merge_intervals(plan + [(a, b)], 6)
            delta = _raw_cost(trial, sep) - current
            if delta <= 0 or used + delta > budget:
                continue
            gain = evidence[c] + bonus[c]
            key = gain / (delta + 24), gain, -c
            if best is None or key > best[0]:
                best = key, c, trial, a, b
        if best is None:
            break
        _, c, trial, a, b = best
        length = _cost(trial, sep, measure)
        blocked[c] = True
        if length <= budget:
            plan, used = trial, length
            covered |= (loc >= a) & (loc < b)
    if structured and saved and np.any(mask & (regular >= 0.48)):
        trial = _compress(plan, regular, novelty, period, exact, strength, sep, micro)
        if trial and _cost(trial, sep, measure) <= used:
            plan = trial
    return plan


def diversified(session, ctx, raw, mixed, mask, budget, fine_mask, fine, soft, cached):
    """Localize diffuse or crowded evidence with softer votes and independent follow-ups."""
    n, micro = ctx.turns.length, ctx.cfg.micro_span
    peaks = _fast_peaks if ctx.cfg.structured_repair else _peaks
    parts = 2 if micro % 2 == 0 else 1
    fine_width = micro // parts

    def paired(x):
        return np.pad(x, (0, parts * len(mask) - len(x))).reshape(-1, parts).max(1)

    curves = [_normalize_evidence(x, mask) for x in (raw, mixed, soft, cached, paired(fine))]
    combined = np.mean(curves, axis=0) + 0.25 * np.max(curves, axis=0)
    padded = np.pad(combined, 2)
    score = combined + 0.09 * sum(padded[i : i + len(mask)] for i in range(5))
    graph = ctx.query_links(mask, score)
    direct, links = graph
    score += 0.52 * np.minimum(direct, 2.5)
    anchors = peaks(score, mask, 6, separation=5)
    bridge, support = np.zeros_like(score), np.zeros_like(score)
    fine_bridge, linked = np.zeros_like(fine), []
    for i, c in enumerate(anchors[:5]):
        snippet = ctx.turns.format_intervals([(max(0, c * micro - 56), min(n, c * micro + 104))])
        valid = exclude_seeds(mask, [c], 4)
        if not snippet or valid.sum() < 2:
            continue
        state = session._project_followup(snippet[: min(192, budget)], ctx.query_ids)
        if i < 2:
            valid_fine = np.repeat(valid, parts)[: len(fine)] & fine_mask
            updated, detail = session._score_adaptive_hop(
                *state, fine_width, (valid, micro, True), (valid_fine, fine_width, True)
            )
            fine_bridge = np.maximum(
                fine_bridge, _normalize_evidence(bridge_gain(fine, detail, valid_fine), valid_fine)
            )
        else:
            (updated,) = session._score_adaptive_hop(*state, micro, (valid, micro, True))
        gain = bridge_gain(soft, updated, valid)
        contrast = _normalize_evidence(gain, valid)
        weight = 1.0 if i < 2 else 0.75
        bridge = np.maximum(bridge, weight * contrast)
        support += np.minimum(contrast, 2) * weight
        linked.extend(peaks(gain, valid, 6, separation=2, avoid=linked, distance=2))
    detail = _normalize_evidence(fine, fine_mask) + 0.65 * fine_bridge
    score += 0.78 * bridge + 0.14 * support + 0.20 * paired(detail)
    source = _spread(_normalize_evidence(score, mask)) + direct
    anchor_mass = np.zeros_like(score)
    anchor_mass[anchors] = 1
    source += 1.3 * _spread(anchor_mass, (0.55, 0.9, 1, 0.9, 0.55))
    relational = propagate(source, links, mask)
    score += 0.82 * _normalize_evidence(relational, mask)
    chosen = peaks(score, mask, 48, separation=2)
    for curve in curves + [relational, direct]:
        chosen.extend(peaks(curve, mask, 5, separation=2, avoid=chosen, distance=2))
    chosen = list(dict.fromkeys(chosen + anchors[:5] + linked))
    chosen.extend(peaks(score, mask, 24, separation=1, avoid=chosen, distance=1))
    points, values = {}, {}
    for c in chosen[:96]:
        pair = detail[parts * c : parts * (c + 1)]
        points[c] = min(n - 1, c * micro + min(11, fine_width - 1) + fine_width * int(np.argmax(pair)))
        boost = 1 + 0.65 * (c in anchors[:4]) + 0.28 * (c in linked)
        values[c] = max(0.05, float(score[c])) * boost
    windows, count = ctx.allocate(values, budget, points=points)
    return windows, count, [(score, mask), (mixed, mask)], graph


def dimension_selector(mask, concatenate):
    """Use views for contiguous coordinates and join only the runs that are needed."""
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    runs = [slice(int(a), int(b)) for a, b in edges.reshape(-1, 2)]
    if not runs:
        return lambda x: x[..., :0]
    if len(runs) == 1:
        return lambda x: x[..., runs[0]]
    return lambda x: concatenate([x[..., run] for run in runs], -1)


def fork_native_layer(layer, tensor_type, clone):
    """Copy nested recurrent state as well as direct attention tensors."""

    def duplicate(x):
        if isinstance(x, tensor_type):
            return clone(x)
        if isinstance(x, dict):
            return {key: duplicate(value) for key, value in x.items()}
        if isinstance(x, list):
            return [duplicate(value) for value in x]
        if type(x) is tuple:
            return tuple(duplicate(value) for value in x)
        return x

    branch = copy.copy(layer)
    for key, value in vars(layer).items():
        setattr(branch, key, duplicate(value))
    return branch


def residual_layers(n):
    return min(2, n - 1), n // 2


def bos_token(tokenizer, config):
    bos = getattr(tokenizer, "bos_token_id", None)
    return getattr(config, "bos_token_id", None) if bos is None else bos


def query_input(tokenizer, ids, config):
    bos = bos_token(tokenizer, config)
    if bos is None:
        return ids, 0
    return (ids if ids[0] == bos else [bos, *ids]), 1


@dataclass(frozen=True)
class Projection:
    layer: int
    mean: object
    matrix: object

    def whiten(self, x):
        return (x - self.mean) @ self.matrix


def _orthonormal(x):
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    if not len(s):
        return u
    return u[:, s > max(1.0, float(s[0])) * max(x.shape) * np.finfo(x.dtype).eps]


def _remove_basis(v, basis):
    return v - (v @ basis) @ basis.T


class Complements:
    """Track the directions left after removing the query and selected blocks at each tap."""

    def __init__(self, centers, query):
        self.topic, self.values, self.chosen = [], [], []
        for blocks, q in zip(centers, query, strict=True):
            basis = _orthonormal(np.asarray(q, np.float32).T)
            v = _remove_basis(np.asarray(blocks, np.float32), basis)
            norm = np.linalg.norm(v, axis=(-2, -1), keepdims=True)
            self.topic.append(basis)
            self.values.append(np.divide(v, norm, out=np.zeros_like(v), where=norm > 1e-5))
            self.chosen.append(np.empty((v.shape[-1], 0), np.float32))

    def novelty(self):
        return np.sqrt(sum(np.square(v).sum((-2, -1)) for v in self.values) / len(self.values))

    def add(self, b):
        for i, v in enumerate(self.values):
            old = self.chosen[i]
            basis = np.concatenate([self.topic[i], old], axis=1)
            new = _orthonormal(_remove_basis(v[b], basis).T)
            self.chosen[i] = np.concatenate([old, new], axis=1)
            self.values[i] = _remove_basis(_remove_basis(v, new), new)


def gate_pool(rank, gate="relative", minimum=5):
    rank = np.asarray(rank)
    order = np.argsort(-rank, kind="stable")
    if gate == "relative":
        eligible = (rank > 0) & (rank >= 0.20 * rank.max(initial=0))
    elif gate == "top12":
        eligible = np.zeros(len(rank), bool)
        eligible[order[:12]] = True
    else:
        raise ValueError(f"Unknown relevance gate {gate}")
    eligible[order[:minimum]] = True
    return eligible


def _best(gain, rank, mask):
    best = mask & (gain == gain[mask].max())
    return int(np.argmax(np.where(best, rank, -np.inf)))


def _coverage(p, w, rank, chosen):
    if not chosen:
        return rank
    p = p.reshape(-1, len(rank))
    return (w.reshape(-1) * (1 - p[:, chosen]).prod(-1)) @ p


def select_diverse_blocks(block_p, block_w, block_rank, centers, query, *, count=4, gate="relative") -> list[int]:
    """Greedily cover query demands using the unrepresented part of each block."""
    mask = gate_pool(block_rank, gate, count + 1)
    space = Complements(centers, query)
    chosen = []
    for _ in range(min(count, len(block_rank))):
        gain = _coverage(block_p, block_w, block_rank, chosen) * space.novelty()
        b = _best(gain, block_rank, mask)
        chosen.append(b)
        mask[b] = False
        space.add(b)
    return chosen


def select_diverse_spans(
    span_scores_np, block_p, block_w, block_rank, centers, query, *, span_size, block_size, count, eligible
) -> list[int]:
    """Prefer new evidence, retaining a relevance floor for further hits in the same block."""
    scores = np.asarray(span_scores_np)
    mask = np.asarray(eligible, bool).copy()
    parent = np.arange(len(scores)) // (block_size // span_size)
    space = Complements(centers, query)
    visits = np.zeros(len(block_rank), int)
    chosen, seen = [], []
    for _ in range(min(count, int(mask.sum()))):
        relevance = _coverage(block_p, block_w, block_rank, seen)
        remaining = np.divide(
            relevance, block_rank, out=np.ones_like(relevance, dtype=np.float32), where=block_rank > 0
        )
        # A duplicate retains some weight. Weak distractors cannot force a block quota.
        weight = np.maximum(0.20, space.novelty() * np.sqrt(remaining))
        if (mask & (visits[parent] == 0)).any():
            weight = weight / np.sqrt(1 + visits)
        i = _best(scores * weight[parent], scores, mask)
        b = int(parent[i])
        if not visits[b]:
            space.add(b)
            seen.append(b)
        visits[b] += 1
        chosen.append(i)
        mask[i] = False
    return chosen


def _block_demand(maxima, eligible, spans_per_block, tau):
    """Pool token matches before normalizing. Short final blocks have no padded votes."""
    x = np.where(eligible, maxima, -np.inf)
    x = np.pad(x, ((0, 0), (0, -x.shape[1] % spans_per_block)), constant_values=-np.inf)
    x = x.reshape(len(x), -1, spans_per_block).max(-1)
    valid = np.isfinite(x[0])
    p = np.zeros_like(x)
    x = x[:, valid]
    if x.shape[1] == 0:
        return p, np.zeros(len(p), np.float32), np.zeros(p.shape[1], np.float32)
    center = x - x.mean(-1, keepdims=True)
    logits = tau * center / (np.sqrt(np.square(center).mean(-1, keepdims=True)) + 1e-6)
    logits -= logits.max(-1, keepdims=True)
    logp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    p[:, valid] = np.exp(logp)
    w = np.maximum((p[:, valid] * (logp + math.log(x.shape[1]))).sum(-1), 0)
    w[x.max(-1) == x.min(-1)] = 0
    return p, w, w @ p


class _SpanIndex:
    """Backend primitives keep token-sized matrices on the device."""

    def _pool_view(self, span_size):
        """Rescan immutable pages without changing the archive or its page boundaries."""
        view = copy.copy(self)
        view.span_size = span_size
        pending = deque()

        def schedule(page):
            # Lazy devices otherwise retain the unpacked keys of every queued page.
            self._schedule(page)
            pending.append(page)
            if len(pending) >= 3:
                self._realize(pending.popleft())

        view._schedule = schedule
        return view

    def pool_maxima(self, maxima, width, target):
        """Pool before masking, with no votes from the incomplete final span's padding."""
        if width <= 0 or target < width or target % width:
            raise ValueError("Expected an integer multiple of the scan width")
        return maxima if width == target else self._pool(maxima, target // width)

    @staticmethod
    def _chunk_limit(tensor=None):
        return _VOTE_ELEMENTS

    def _reduce_maxima(self, batches, width, requests):
        # Requests sharing an active set and resolution also share the median,
        # scale and softmax. Only the weight and excess differ for soft votes.
        groups = {}
        totals = [None] * len(requests)
        for i, (active, target, _) in enumerate(requests):
            if len(active) > 1:
                groups.setdefault((target, id(active)), []).append(i)
        if groups:
            max_active = max(len(active) for active, _, _ in requests)
            columns = {}
            for maxima in batches:
                self._realize(maxima)
                step = max(1, self._chunk_limit(maxima) // max_active)
                for start in range(0, len(maxima), step):
                    rows = maxima[start : start + step]
                    for key, indices in groups.items():
                        target, _ = key
                        if key not in columns:
                            columns[key] = self._array(requests[indices[0]][0], rows)
                        pooled = self.pool_maxima(rows, width, target)
                        terms = self._vote_terms(pooled, columns[key])
                        for i in indices:
                            votes = self._vote_sum(*terms, requests[i][2])
                            totals[i] = votes if totals[i] is None else totals[i] + votes
                        self._realize(*(totals[i] for i in indices))
        return tuple(
            np.zeros(len(active), np.float32) if total is None else self._numpy(total)
            for total, (active, _, _) in zip(totals, requests, strict=True)
        )

    def scan_votes(self, queries, width, requests):
        batches = self._pool_view(width)._maxima_batches(queries)
        return self._reduce_maxima(batches, width, requests)

    def robust_votes(self, queries, active, *, span_size, soft=False):
        return self.scan_votes(queries, span_size, [(active, span_size, soft)])[0]

    def _pool(self, sim, size, *, skip=0, offset=0):
        n = sim.shape[-1]
        end = -(offset + n) % size
        if skip or end or offset:
            sim = self._pad(sim[..., skip:], offset + min(skip, n), end, -math.inf)
        return self._max(sim.reshape(-1, (offset + n + end) // size, size), -1)

    def _scores(self, maxima, eligible):
        # A very short span can consist entirely of masked opening positions.
        mask = self._array(eligible, maxima) & (maxima[0] > -math.inf)
        scores = self._span_scores(self._float(maxima), mask, self.cfg.tau)
        return self._where(mask, scores, 0)


class BinaryIndex(_SpanIndex):
    """Keep completed pages immutable. Only the current page grows during archiving."""

    def __init__(self, cfg=None, projections=None, *, taps=(0, 1), document_start=0, storage_tier: str | None = None):
        self.cfg = cfg or BoundedKVConfig()
        if storage_tier is not None and storage_tier != self.cfg.residual_storage_tier:
            self.cfg = replace(self.cfg, residual_storage_tier=storage_tier)
        self.storage_tier = self.cfg.residual_storage_tier
        self.projections = projections
        self.taps = taps if projections is None else tuple(p.layer for p in projections)
        self.span_size = self.cfg.span_size
        self.page_size = max(1, BLOCK // self.span_size) * self.span_size
        self._ids = array("i")
        self._pages = []
        self.n_tokens = self._capacity = 0
        self._pending = [[], []]
        self._buffered = 0
        self.zca_fit_ms = 0.0
        self.sink_skip = 0 if document_start else self.cfg.sink_skip
        if self.cfg.diverse_blocks:
            self._centers = []
            self._partial = self._partial_centers = None

    @property
    def cold_ids(self):
        return np.frombuffer(self._ids, dtype=np.int32)

    @property
    def codes(self):
        return tuple(self._cat([page[i] for page in self._pages]) for i in range(2))

    @property
    def spans(self):
        return math.ceil(len(self._ids) / self.span_size)

    def _binary_bytes(self):
        return sum(x.nbytes for page in self._pages for x in page)

    def memory_bytes(self):
        centers = 0
        if self.cfg.diverse_blocks:
            centers = sum(x.nbytes for x in self._centers)
            if self._partial_centers is not None:
                centers += self._partial_centers.nbytes
        return {
            "binary_index_bytes": self._binary_bytes(),
            "diverse_centroid_bytes": centers,
            "cold_token_bytes": self.cold_ids.nbytes,
            "projection_bytes": sum(p.mean.nbytes + p.matrix.nbytes for p in self.projections or ()),
        }

    def memory_breakdown(self):
        """Count allocated codes by logical tier, including on unified memory."""
        sizes = self.memory_bytes()
        binary = sizes["binary_index_bytes"]
        host = binary if self.storage_tier == "host" else 0
        hbm = binary - host
        cold = host + sizes["cold_token_bytes"] + sizes["diverse_centroid_bytes"]
        partial = self._partial.nbytes if self.cfg.diverse_blocks and self._partial is not None else 0
        n = max(1, self.n_tokens)
        return {
            **sizes,
            "hbm_router_bytes": 0,
            "host_binary_bytes": host,
            "hbm_binary_bytes": hbm,
            "fixed_bytes": sizes["projection_bytes"] + partial,
            "hbm_bytes_per_tok": hbm / n,
            "host_bytes_per_tok": cold / n,
            "total_bytes_per_tok": (hbm + cold) / n,
            "n_tokens": self.n_tokens,
            "capacity_tokens": self._capacity,
        }

    def _encode(self, residuals):
        if self.cfg.diverse_blocks:
            dense = self._stack([p(h) for p, h in zip(self.projections, residuals, strict=True)])
            codes = tuple(self._pack_signs(x) for x in dense)
            self._append_centers(dense)
        else:
            codes = tuple(self._pack(p, h) for p, h in zip(self.projections, residuals, strict=True))
        self._store(codes)

    def _store(self, codes):
        start = 0
        while start < len(codes[0]):
            if not self._pages or len(self._pages[-1][0]) == self.page_size:
                self._pages.append([x[:0] for x in codes])
            page = self._pages[-1]
            end = min(len(codes[0]), start + self.page_size - len(page[0]))
            for i, x in enumerate(codes):
                page[i] = self._cat([page[i], x[start:end]])
            self._realize(*page)
            start = end
        self.n_tokens += start
        self._capacity = self.n_tokens

    def _append_centers(self, dense):
        size = self.cfg.block_size
        self._partial_centers = None
        # Give complete and partial chunks the same precision, independent of their boundaries.
        dense = self._half(dense)
        if self._partial is not None:
            dense = self._cat([self._partial, dense], 1)
        while dense.shape[1] >= size:
            self._centers.append(self._fit_centers(dense[:, :size], len(self._centers)))
            dense = dense[:, size:]
        self._partial = self._buffer(dense) if dense.shape[1] else None

    def _fit_centers(self, dense, block):
        skip = self.sink_skip if block == 0 else 0
        return self._numpy(self._fit_block_centroids(dense, self.cfg.block_centroids, skip))

    @property
    def centers(self):
        """The unfinished block stays extendible. Completed blocks are never refit."""
        if self.cfg.diverse_blocks:
            blocks = self._centers
            if self._partial is not None:
                if self._partial_centers is None:
                    self._partial_centers = self._fit_centers(self._partial, len(blocks))
                blocks = [*blocks, self._partial_centers]
        else:
            # Explicit block retrieval also works on a plain binary archive.
            codes = self.codes
            blocks = []
            for start in range(0, len(self._ids), self.cfg.block_size):
                part = slice(start, start + self.cfg.block_size)
                dense = self._stack([self._dense(x[part]) for x in codes])
                blocks.append(self._fit_centers(dense, len(blocks)))
        return np.stack(blocks, axis=1)

    def demand(self, queries, eligible):
        maxima = self._joint_maxima(queries, self.sink_skip)
        scores = self._scores(maxima, eligible)
        self._realize(maxima, scores)
        block = _block_demand(
            self._numpy(self._float(maxima)), eligible, self.cfg.block_size // self.span_size, self.cfg.tau
        )
        query = tuple(self._numpy(self._dense(q)) for q in queries)
        return block, self._numpy(scores), query

    def _joint_maxima(self, queries, sink_skip):
        return self._cat([self._maxima(q, i, sink_skip) for i, q in enumerate(queries)])

    def _pool_view(self, width):
        if width <= 0:
            raise ValueError("Expected a positive scan width")
        self.finalize_calibration()
        return super()._pool_view(width)

    def span_maxima(self, queries, width=32):
        """Return rows in tap order, excluding the opening sink from the maxima."""
        return self._pool_view(width)._joint_maxima(queries, self.sink_skip)

    def _maxima_batches(self, queries):
        step = max(1, self._chunk_limit(queries[0]) // max(self.spans, min(self.n_tokens, self.page_size), 1))
        if sum(map(len, queries)) <= step:
            yield self._joint_maxima(queries, self.sink_skip)
            return
        for i, q in enumerate(queries):
            for start in range(0, len(q), step):
                yield self._maxima(q[start : start + step], i, self.sink_skip)

    def append(self, token_ids, residuals):
        if len(residuals) != 2 or any(len(x) != len(token_ids) for x in residuals):
            raise ValueError("Expected two residual vectors per token")
        self._ids.frombytes(np.asarray(token_ids, np.int32).tobytes())
        if self.projections is None:
            n = min(len(token_ids), self.cfg.calibration_tokens - self._buffered)
            for queue, x in zip(self._pending, residuals, strict=True):
                queue.append(self._buffer(x[:n]))
            self._buffered += n
            if self._buffered < self.cfg.calibration_tokens:
                return
            self.finalize_calibration()
            residuals = tuple(x[n:] for x in residuals)
        if len(residuals[0]):
            self._encode(residuals)

    def finalize_calibration(self):
        if self.projections is not None or not self._buffered:
            return
        samples = [self._cat(xs) for xs in self._pending]
        self._sync(*samples)
        start = time.perf_counter()
        self.projections = tuple(
            self._fit(x, layer=self.taps[i], bits=self.cfg.bits, ridge=self.cfg.ridge, seed=42 + i)
            for i, x in enumerate(samples)
        )
        self._encode(samples)
        self._pending.clear()
        self._buffered = 0
        self._sync(*self._pages[-1])
        self.zca_fit_ms = 1000 * (time.perf_counter() - start)

    def project(self, residuals):
        self.finalize_calibration()
        return tuple(p(h) for p, h in zip(self.projections, residuals, strict=True))

    def _seed_codes(self, seeds, scale):
        samples = []
        for seed in seeds:
            page, start = divmod(seed * self.span_size, self.page_size)
            samples.append(self._pages[page][scale][start : start + self.span_size])
        return self._cat(samples)

    def chain(self, queries, exact_recent_len=0, *, rank=None):
        self.finalize_calibration()
        spans = np.arange(self.spans)
        starts = spans * self.span_size
        eligible = (starts < len(self._ids) - exact_recent_len) | (starts + self.span_size > len(self._ids))
        if not eligible.any():
            eligible[:] = True
        hops = []
        for count in self.cfg.hops:
            if hops:
                seeds = hops[-1][: self.cfg.seeds]
                for seed in seeds:
                    eligible &= np.abs(spans - seed) > 1
                if not eligible.any():
                    break
                queries = tuple(self._seed_codes(seeds, i) for i in range(2))
            if not eligible.any():
                break
            winners = (rank or self._rank)(queries, eligible, min(count, int(eligible.sum())))
            hops.append(winners)
            eligible[winners] = False
        return hops

    def retrieve(self, queries, exact_recent_len=0):
        return sorted(i for hop in self.chain(queries, exact_recent_len) for i in hop)


def _heads(xs, i):
    """Index a mapping or stack of (heads, tokens, coordinates) tensors."""
    return xs if getattr(xs, "ndim", None) == 3 else xs[i]


class NoPEKeyIndex(_SpanIndex):
    """Causally centered, rotated key pages, one payload per distinct key owner."""

    def __init__(self, cfg, owners=(0,), *, document_start=0):
        if not cfg.qk_bits:
            raise ValueError("The key index requires one or two bits")
        self.cfg = cfg
        self.span_size = cfg.span_size
        self.groups = depth_layer_groups(owners, cfg.qk_depth)
        self.sink_skip = 0 if document_start else cfg.sink_skip
        self.page_size = max(1, 4096 // cfg.span_size) * cfg.span_size
        self.means, self.rotations = {}, {}
        self._pages = {owner: [] for owner in self.groups}
        self._pending = {owner: [] for owner in self.groups}
        self._buffered = 0

    def append(self, keys):
        keys = {i: _heads(keys, i) for i in self.groups}
        length = next(iter(keys.values())).shape[-2]
        if not self.means:
            n = min(length, self.cfg.calibration_tokens - self._buffered)
            for i, k in keys.items():
                self._pending[i].append(self._buffer(k[:, :n]))
            self._buffered += n
            if self._buffered < self.cfg.calibration_tokens:
                return
            self.finalize_calibration()
            keys = {i: k[:, n:] for i, k in keys.items()}
            length -= n
        if length:
            for i, k in keys.items():
                self._encode(i, k)

    def finalize_calibration(self):
        if not self._buffered:
            return
        for i, chunks in self._pending.items():
            k = self._cat(chunks, 1)
            heads, n, d = k.shape
            valid = self._float(k[:, self.sink_skip :])
            self.means[i] = valid.sum(1)[:, None] / max(1, n - self.sink_skip)
            matrix = np.stack([orthogonal_rotation_np(d, 1000 * i + h) for h in range(heads)])
            self.rotations[i] = self._array(matrix, k)
            self._encode(i, k)
        self._pending.clear()
        self._buffered = 0

    def _encode(self, owner, keys):
        x = self._rotate(self._float(keys) - self.means[owner], self.rotations[owner])
        codes, scales = self._quantize(x, self.cfg.qk_bits)
        pages = self._pages[owner]
        start = 0
        while start < keys.shape[1]:
            tail = pages.pop() if pages and pages[-1][0].shape[1] < self.page_size else None
            end = min(keys.shape[1], start + self.page_size - (tail[0].shape[1] if tail else 0))
            page = (codes[:, start:end], scales[:, start:end])
            if tail:
                page = tuple(self._cat([a, b], 1) for a, b in zip(tail, page, strict=True))
            self._schedule(*page)
            pages.append(page)
            start = end

    def memory_bytes(self):
        return {"qk_index_bytes": sum(x.nbytes for pages in self._pages.values() for page in pages for x in page)}

    def _owner_queries(self, query_nope_heads, owner, step=None):
        g, d, _ = self.rotations[owner].shape

        def layers():
            for i in self.groups[owner]:
                yield _heads(query_nope_heads, i).reshape(g, -1, d)

        # Combine layers when they fit. Otherwise split before rotation, whose
        # float32 intermediates can exceed the size of the pooled maxima.
        if step is None or sum(q.shape[1] for q in layers()) <= step:
            yield self._cat(list(layers()), 1)
        else:
            for q in layers():
                for start in range(0, q.shape[1], step):
                    yield q[:, start : start + step]

    def _owner_maxima(self, owner, q):
        q = self._half(self._rotate(q, self.rotations[owner]))
        reduced = []
        for j, (codes, scales) in enumerate(self._pages[owner]):
            k = self._unpack(codes, scales, self.cfg.qk_bits, q.shape[-1])
            skip = max(0, self.sink_skip - j * self.page_size)
            maxima = self._pool(q @ k.swapaxes(-1, -2), self.span_size, skip=skip)
            self._schedule(maxima)
            reduced.append(maxima)
        return self._cat(reduced, -1)

    def _span_maxima(self, query_nope_heads):
        self.finalize_calibration()
        return self._cat(
            [self._owner_maxima(i, q) for i in self.groups for q in self._owner_queries(query_nope_heads, i)]
        )

    def scan_votes(self, queries, width, requests):
        self.finalize_calibration()
        return super().scan_votes(queries, width, requests)

    def _maxima_batches(self, query_nope_heads):
        for owner, pages in self._pages.items():
            # A shared owner can have many query layers. Limit pooled half-precision
            # rows to 4 MiB, then reduce them in smaller float32 batches.
            columns = sum(math.ceil(page[0].shape[1] / self.span_size) for page in pages)
            heads = self.rotations[owner].shape[0]
            sample = pages[0][0] if pages else None
            step = max(1, 4 * self._chunk_limit(sample) // (heads * max(columns, self.page_size)))
            for q in self._owner_queries(query_nope_heads, owner, step):
                yield self._owner_maxima(owner, q)

    def score_spans(self, query_nope_heads, eligible, *, block_size=None):
        maxima = self._span_maxima(query_nope_heads)
        if block_size:
            maxima = self._pool(maxima, block_size // self.cfg.span_size)
        return self._scores(maxima, eligible)

    def demand(self, query_nope_heads, eligible):
        maxima = self._span_maxima(query_nope_heads)
        scores = self._numpy(self._scores(maxima, eligible))
        blocks = _block_demand(
            self._numpy(maxima), eligible, self.cfg.block_size // self.cfg.span_size, self.cfg.tau
        )
        return blocks, scores


def pq_schedule(shape, m, k, steps):
    """E-means mini-batches and cosine learning rates, followed by one hard epoch."""
    if len(shape) < 2 or min(*shape, m, k, steps) < 1 or shape[-1] % m:
        raise ValueError("Expected nonempty vectors, positive sizes and rank divisible by the subspace count")
    n = shape[-2]
    k = min(k, n)
    batch = min(n, max(1, round(0.035 * k**0.13 * n**0.88 * steps**0.81)))
    peak = min(1.0, 0.824 * k**-0.46 * batch**0.90 * n**-0.45 * steps**-0.11)
    epochs = max(1, steps - 1)
    updates = epochs * math.ceil(n / batch)
    rates = [peak * (1 + math.cos(math.pi * i / max(1, updates - 1))) / 2 for i in range(updates)]
    return k, batch, np.reshape(rates, (epochs, -1)).tolist()


class CompactNoPEKeyIndex(NoPEKeyIndex):
    """Route queries through nested bounding boxes before reading product codes."""

    def __init__(
        self,
        cfg,
        owners=(0,),
        *,
        document_start=0,
        super_page_factor: int | None = None,
        max_routed_pages: int | None = None,
    ):
        if super_page_factor is not None:
            cfg = replace(cfg, qk_super_page_factor=super_page_factor)
        if max_routed_pages is not None:
            cfg = replace(cfg, qk_max_routed_pages=max_routed_pages)
        super().__init__(cfg, owners, document_start=document_start)
        self.all_groups = self.groups
        self.rank = cfg.qk_rank
        self.pq_subspaces = cfg.qk_pq_subspaces
        self.page_size = self.page_tokens = cfg.qk_page_tokens
        self.super_page_factor = cfg.qk_super_page_factor
        self.max_routed_pages = cfg.qk_max_routed_pages
        self.k_min = self.k_max = self.super_k_min = self.super_k_max = None
        self.storage_tier = cfg.qk_storage_tier
        self._pending_queries = {}
        self._slices, self.active_heads, self.head_scores = {}, {}, {}
        self.n_tokens = self.total_kv_heads = self.active_kv_heads = 0
        self._capacity = self._reserved = 0

    @property
    def n_pages(self):
        return math.ceil(self.n_tokens / self.page_tokens)

    @property
    def n_super(self):
        return math.ceil(self.n_pages / self.super_page_factor)

    def reserve(self, n_tokens):
        """Defer allocation until calibration determines the retained head count."""
        self._reserved = max(self._reserved, n_tokens)

    def append(self, keys, queries=None):
        length = _heads(keys, next(iter(self.groups))).shape[1]
        start = 0
        if not self.means:
            start = min(length, self.cfg.calibration_tokens - self._buffered)
            for owner, layers in self.groups.items():
                self._pending[owner].append(self._sample(_heads(keys, owner)[:, :start]))
                if queries is not None:
                    for i in layers:
                        self._pending_queries.setdefault(i, []).append(self._sample(_heads(queries, i)[:, :start]))
            self._buffered += start
            if self._buffered < self.cfg.calibration_tokens:
                return
            self.reserve(self._buffered + length - start)
            self.finalize_calibration()
        if start < length:
            self._ensure_capacity(self.n_tokens + length - start)
            for lo in range(start, length, self._chunk_size):
                x = self._selected_keys(keys, slice(lo, lo + self._chunk_size))
                self._store(self._rotate(x - self._mean, self._basis))

    def _specificity(self, keys, layers):
        """Mean KL from uniform attention over keys at least 32 tokens in the past."""
        h, n, d = keys.shape
        first = max(512 if n > 512 else n // 2, self.sink_skip + 32)
        pos = self._array(np.arange(n, dtype=np.int32), keys)
        eligible = pos[self.sink_skip : n - 32] <= pos[first:, None] - 32
        count = self._float(eligible.sum(-1, True))
        k = keys[:, self.sink_skip : n - 32].swapaxes(1, 2)
        scores, rows = 0, 0
        for i in layers:
            query = self._cat(self._pending_queries[i], 1)[:, first:]
            q = self._float(query).reshape(h, -1, n - first, d)
            logits = (q.reshape(h, -1, d) @ k).reshape(*q.shape[:-1], -1)
            logits = self._where(eligible, logits, 0)
            centered = self._where(eligible, logits - logits.sum(-1, True) / count, 0)
            sd = self._sqrt(centered.square().sum(-1, True) / count)
            z = centered / self._clip(sd, 1e-12, math.inf)
            lp = self._log_softmax(self._where(eligible, 2 * z, -math.inf))
            kl = (lp.exp() * (self._where(eligible, lp, 0) + count.log())).sum(-1)
            scores = scores + self._clip(kl, 0, math.inf).sum((1, 2))
            rows += q.shape[1] * q.shape[2]
            self._realize(scores)
        return scores / rows

    def _select_heads(self, keys):
        self._head_counts = {o: len(x) for o, x in keys.items()}
        pairs = [(o, i) for o, h in self._head_counts.items() for i in range(h)]
        self.total_kv_heads = len(pairs)
        n = self._buffered
        if n >= max(64, self.sink_skip + 34) and all(
            sum(q.shape[1] for q in self._pending_queries.get(i, ())) == n
            for layers in self.groups.values()
            for i in layers
        ):
            scores = self._cat([self._specificity(keys[o], layers) for o, layers in self.groups.items()])
            self.head_scores = dict(zip(pairs, scores.tolist(), strict=True))
            count = max(self.cfg.qk_min_active_heads, math.ceil(len(pairs) * self.cfg.qk_keep_head_fraction))
            pairs = sorted(pairs, key=self.head_scores.__getitem__, reverse=True)[:count]
        # Keep head slices in the same order as the owners used for routing.
        for o in self.all_groups:
            heads = tuple(sorted(i for owner, i in pairs if owner == o))
            if heads:
                self.active_heads[o] = heads
                start = self.active_kv_heads
                self.active_kv_heads += len(heads)
                self._slices[o] = slice(start, self.active_kv_heads)
        self.groups = {o: self.all_groups[o] for o in self.active_heads}

    def _selected_keys(self, keys, part):
        return self._float(
            self._stack([_heads(keys, o)[i, part] for o, heads in self.active_heads.items() for i in heads])
        )

    def finalize_calibration(self):
        if not self._buffered:
            return
        keys = {o: self._float(self._cat(parts, 1)) for o, parts in self._pending.items()}
        self._select_heads(keys)
        self._pending_queries.clear()
        self._pending.clear()
        x = self._selected_keys(keys, slice(None))
        d = x.shape[-1]
        m = min(self.pq_subspaces, d)
        if self.rank is None:
            self.rank = math.ceil(min(64, max(32, d // 4)) / m) * m
        self.rank = min(d, self.rank)
        self.pq_subspaces = max(i for i in range(1, min(m, self.rank) + 1) if self.rank % i == 0)
        valid = x[:, self.sink_skip :] if self.sink_skip < self._buffered else x[:, :1] * 0
        self._mean = valid.mean(1, True)
        self._basis = self._svd_basis(valid - self._mean, self.rank)
        for o, s in self._slices.items():
            self.means[o], self.rotations[o] = self._mean[s], self._basis[s]
        low = self._rotate(x - self._mean, self._basis)
        training = low[:, self.sink_skip :] if self.sink_skip < self._buffered else low[:, :1] * 0
        self.codebooks = self._fit_books(training, self.pq_subspaces, self.cfg.qk_pq_centroids)
        # Limit the temporary matrix of distances to all centroids.
        self._chunk_size = max(1, self._chunk_limit(x) * 4 // (len(x) * self.pq_subspaces * self.cfg.qk_pq_centroids))
        self._ensure_capacity(self._buffered)
        self._store(low)
        self._buffered = 0

    def _ensure_capacity(self, end):
        if end > self._capacity:
            size = max(end, self._reserved, 2 * self._capacity)
            self._allocate(size)
            pages = math.ceil(size / self.page_tokens)
            supers = math.ceil(pages / self.super_page_factor)

            def grow(old, used, capacity):
                bounds = self._empty((self.active_kv_heads, capacity, self.rank), self._float16)
                if used:
                    bounds[:, :used] = old[:, :used]
                return bounds

            self.k_min = grow(self.k_min, self.n_pages, pages)
            self.k_max = grow(self.k_max, self.n_pages, pages)
            self.super_k_min = grow(self.super_k_min, self.n_super, supers)
            self.super_k_max = grow(self.super_k_max, self.n_super, supers)
            self._capacity = size

    def _update_supers(self, first):
        # A joined page already encloses its previous keys. Only its siblings
        # preceding the append need the old super-page endpoint.
        factor = self.super_page_factor
        group, offset = divmod(first, factor)
        for pages, target, reduce, merge, fill in (
            (self.k_min, self.super_k_min, self._min, self._minimum, math.inf),
            (self.k_max, self.super_k_max, self._max, self._maximum, -math.inf),
        ):
            touched = pages[:, first : self.n_pages]
            if group + 1 == self.n_super:
                values = reduce(touched, 1)[:, None, :]
            else:
                block = self._pad(touched.swapaxes(1, 2), offset, -self.n_pages % factor, fill)
                values = reduce(block.reshape(len(pages), self.rank, -1, factor), -1).swapaxes(1, 2)
            if offset:
                values[:, 0] = merge(values[:, 0], target[:, group])
            target[:, group : self.n_super] = values

    def _store(self, low):
        start, length = self.n_tokens, low.shape[1]
        end = start + length
        self._write_codes(low, start, end)
        p = self.page_tokens
        page, offset = divmod(start, p)
        skip = min(length, max(0, self.sink_skip - start))
        valid = low[:, skip:].swapaxes(1, 2)
        for upper, target in ((False, self.k_min), (True, self.k_max)):
            padded = self._pad(valid, offset + skip, -end % p, -math.inf if upper else math.inf)
            values = (self._max if upper else self._min)(padded.reshape(len(low), self.rank, -1, p), -1)
            values = self._outward(values.swapaxes(1, 2), upper)
            if offset:
                merge = self._maximum if upper else self._minimum
                values[:, 0] = merge(values[:, 0], target[:, page])
            target[:, page : page + values.shape[1]] = values
        self.n_tokens = end
        self._update_supers(page)
        self._realize(self.codes, self.scales, self.k_min, self.k_max, self.super_k_min, self.super_k_max)

    def memory_breakdown(self):
        """Allocated payload bytes, with logical placement on unified memory or CPU."""
        router = pq = books = parameters = 0
        if self.means:
            router = sum(x.nbytes for x in (self.k_min, self.k_max, self.super_k_min, self.super_k_max))
            pq = self.codes.nbytes + self.scales.nbytes
            books = self.codebooks.nbytes
            parameters = self._basis.nbytes + self._mean.nbytes
        host = pq if self.storage_tier == "host" else 0
        hbm = router + pq - host
        n = max(1, self.n_tokens)
        return {
            "hbm_router_bytes": router,
            "host_pq_bytes": host,
            "hbm_pq_bytes": pq - host,
            "fixed_codebook_bytes": books,
            "fixed_projection_bytes": parameters,
            "fixed_bytes": books + parameters,
            "hbm_bytes_per_tok": hbm / n,
            "host_bytes_per_tok": host / n,
            "total_bytes_per_tok": (hbm + host) / n,
            "active_kv_heads": self.active_kv_heads,
            "total_kv_heads": self.total_kv_heads,
            "rank": self.rank,
            "pq_subspaces": self.pq_subspaces,
            "n_tokens": self.n_tokens,
            "capacity_tokens": self._capacity,
        }

    def memory_bytes(self):
        memory = self.memory_breakdown()
        hbm = memory["hbm_router_bytes"] + memory["hbm_pq_bytes"]
        host, fixed = memory["host_pq_bytes"], memory["fixed_bytes"]
        return {
            "qk_index_bytes": hbm + host + fixed,
            "qk_hbm_bytes": hbm,
            "qk_host_bytes": host,
            "qk_fixed_bytes": fixed,
        }

    def _project_queries(self, heads):
        projected = {}
        for o, selected in self.active_heads.items():
            h = self._head_counts[o]
            parts = [_heads(heads, i).reshape(h, -1, self._basis.shape[1]) for i in self.all_groups[o]]
            grouped = parts[0] if len(parts) == 1 else self._cat(parts, 1)
            q = self._stack([grouped[i] for i in selected])
            projected[o] = self._rotate(self._float(q), self.rotations[o])
        return projected

    def _bounds(self, q_low, lower, upper):
        q = self._float(q_low)
        bounds = self._bound_product(self._clip(q, 0, math.inf), self._float(upper).swapaxes(1, 2))
        return bounds + self._bound_product(self._clip(q, -math.inf, 0), self._float(lower).swapaxes(1, 2))

    def page_upper_bounds(self, q_low, owner=None):
        """Maximize each query over the FP16 box enclosing each page's projected keys."""
        s = slice(None) if owner is None else self._slices[owner]
        first = self.n_pages if self.n_tokens <= self.sink_skip else self.sink_skip // self.page_tokens
        bounds = self._bounds(q_low, self.k_min[s, first : self.n_pages], self.k_max[s, first : self.n_pages])
        return self._pad(bounds, first, 0, -math.inf) if first else bounds

    def _vote(self, projected, lower, upper, count):
        """Rank boxes by the same KL-weighted votes at both levels."""
        size = lower.shape[1]
        if count >= size:
            return self._arange(size)
        votes = 0
        batches = projected.items()
        lengths = {q.shape[1] for q in projected.values()}
        hierarchical = self.n_pages > self.max_routed_pages
        if (
            not hierarchical
            and len(lengths) == 1
            and next(iter(lengths)) * self.active_kv_heads * self.n_pages <= 1 << 22
        ):
            batches = [(None, self._cat(list(projected.values())))]
        for owner, query in batches:
            s = slice(None) if owner is None else self._slices[owner]
            step = max(1, (1 << 21) // (size * len(query))) if hierarchical else query.shape[1]
            for start in range(0, query.shape[1], step):
                bounds = self._bounds(query[:, start : start + step], lower[s], upper[s])
                centered = bounds - bounds.mean(-1, True)
                sd = self._sqrt(centered.square().mean(-1, True))
                logp = self._log_softmax(2 * centered / self._clip(sd, 1e-8, math.inf))
                p = logp.exp()
                kl = (p * (logp + math.log(size))).sum(-1, True)
                votes = votes + (self._clip(kl, 0, math.inf) * p).sum((0, 1))
                self._realize(votes)
        return self._top_indices(votes, count)

    def _route(self, projected):
        n = self.n_pages
        count = min(n, self.max_routed_pages, max(self.cfg.qk_min_pages, math.ceil(n * self.cfg.qk_top_page_fraction)))
        first = self.sink_skip // self.page_tokens
        if count == n or self.n_tokens <= self.sink_skip:
            return self._arange(count)
        if n <= self.max_routed_pages:
            return self._vote(projected, self.k_min[:, first:n], self.k_max[:, first:n], count) + first

        factor = self.super_page_factor
        start = first // factor
        k = min(self.n_super, max(16, min(128, math.ceil(self.n_super * 0.25))))
        if k >= self.n_super - start:
            # Every eligible parent survived, so its children are already contiguous.
            return self._vote(projected, self.k_min[:, first:n], self.k_max[:, first:n], count) + first
        lower = self.super_k_min[:, start : self.n_super]
        upper = self.super_k_max[:, start : self.n_super]
        parents = self._vote(projected, lower, upper, k) + start
        children = (parents[:, None] * factor + self._arange(factor)).reshape(-1)
        if first % factor or n % factor:
            # Both backends return sorted indices. Only the outer groups can
            # include whole sink pages or padding past the end of the archive.
            lo, hi = self._stack([parents[0], parents[-1]]).tolist()
            children = children[max(0, first - lo * factor) : len(children) - max(0, (hi + 1) * factor - n)]
        if count >= len(children):
            return children
        pick = self._vote(projected, self.k_min[:, children], self.k_max[:, children], count)
        return children[pick]

    def _score_pages(self, owner, q, pages, payload):
        s = self._slices[owner]
        codes, scales = (x[s] for x in payload)
        p, w = self.page_tokens, self.span_size
        spans = math.ceil(self.n_tokens / w)
        if self.n_tokens <= self.sink_skip:
            return self._array(np.zeros((len(q) * q.shape[1], spans), np.float32), q)
        positions = (pages[:, None] * p + self._arange(p)).reshape(-1)
        invalid = (positions < self.sink_skip) | (positions >= self.n_tokens)
        selected = self._lut_maxima(q, self.codebooks[s], codes, scales, invalid, p, w)
        if len(pages) == self.n_pages and self.sink_skip < w:
            return selected[:, :spans]

        # A flat background erases the median absolute deviation used by robust votes.
        # Exclude empty sink pages before adding their infinite box endpoints.
        first = self.sink_skip // p
        per_page = p // w
        cols = (pages[:, None] * per_page + self._arange(per_page)).reshape(-1)
        if self.n_pages > 512:
            # Broadcast into the output a chunk at a time. A full repeat would
            # otherwise need a second dense query-by-span matrix.
            result = self._empty((len(selected), self.n_pages, per_page), self._float32)
            for lo in range(first, self.n_pages, 1024):
                hi = min(self.n_pages, lo + 1024)
                mid = (self._float(self.k_min[s, lo:hi]) + self._float(self.k_max[s, lo:hi])) * 0.5
                result[:, lo:hi] = (q @ mid.swapaxes(1, 2)).reshape(len(selected), -1, 1)
                self._realize(result)
            result = result.reshape(len(selected), -1)
            result[:, cols] = selected
            result = result[:, :spans]
            if self.sink_skip >= w:
                skip = self.sink_skip // w
                result[:, :skip] = self._min(result[:, skip:], -1)[:, None]
            return result
        mid = 0.5 * (
            self._float(self.k_min[s, first : self.n_pages]) + self._float(self.k_max[s, first : self.n_pages])
        )
        coarse = (q @ mid.swapaxes(1, 2)).reshape(len(selected), -1)
        result = self._repeat_pages(self._pad(coarse, first, 0, 0) if first else coarse, per_page)
        if self.n_tokens % p or self.sink_skip >= w:
            valid = (cols < spans) & ((cols + 1) * w > self.sink_skip)
            floor = self._minimum(self._min(coarse, -1), self._min(self._where(valid, selected, math.inf), -1))
            selected = self._where(valid, selected, floor[:, None])
            if self.sink_skip >= w:
                result[:, : self.sink_skip // w] = floor[:, None]
        result[:, cols] = selected
        return result[:, :spans]

    def _pool_view(self, width):
        self.finalize_calibration()
        if width <= 0:
            raise ValueError("Expected a positive scan width")
        return super()._pool_view(width)

    def _maxima_batches(self, heads, *, stream=True):
        # Each scan routes once and shares the fetched payload across all owners.
        self.finalize_calibration()
        projected = self._project_queries(heads)
        pages = self._route(projected)
        payload = self._fetch(pages)
        width = math.gcd(self.span_size, self.page_tokens)
        view = self if width == self.span_size else self._pool_view(width)
        for owner in self.groups:
            q = projected[owner]
            # Only vote reductions can consume row chunks out of head order.
            step = q.shape[1]
            if stream:
                step = max(1, 4 * self._chunk_limit(q) // (len(q) * math.ceil(self.n_tokens / width)))
            for start in range(0, q.shape[1], step):
                maxima = view._score_pages(owner, q[:, start : start + step], pages, payload)
                yield self.pool_maxima(maxima, width, self.span_size)

    def _span_maxima(self, heads):
        rows = list(self._maxima_batches(heads, stream=False))
        return rows[0] if len(rows) == 1 else self._cat(rows)


class ReverseAnchorIndex(_SpanIndex):
    """Reduce document queries against fixed opening keys during the original prefill."""

    def __init__(self, cfg, owners=(0,), *, scales=None):
        self.cfg = cfg
        self._span_size = cfg.micro_span if cfg.adaptive_recall else cfg.span_size
        self.groups = depth_layer_groups(owners, cfg.qk_depth)
        self.scales = scales if scales is not None else [1.0] * len(owners)
        self.anchors = {}
        self._pages = []
        self._partial = None
        self.length = 0

    def set_anchors(self, keys, *, query_prefix_skip=0):
        skip = max(self.cfg.sink_skip, query_prefix_skip)
        for i in self.groups:
            k = _heads(keys, i)
            if k.shape[1] > skip and k.shape[-1]:
                self.anchors[i] = self._buffer(k[:, skip:])

    def append(self, query_nope_heads):
        if not self.anchors:
            return
        size = self._span_size
        offset = self.length % size
        rows = []
        for owner, k in self.anchors.items():
            g, _, d = k.shape
            for i in self.groups[owner]:
                q = _heads(query_nope_heads, i)
                h, t, _ = q.shape
                dots = self._half(q).reshape(g, -1, d) @ k.swapaxes(-1, -2)
                maxima = self._pool(dots.reshape(h, t, -1).swapaxes(-1, -2), size, offset=offset)
                rows.append(self._half(self._float(maxima) * self.scales[i]))
        page = self._cat(rows)
        if self._partial is not None:
            merged = self._maximum(self._partial, page[:, :1])
            page = self._cat([merged, page[:, 1:]], 1)
        self._schedule(page)
        self.length += t
        # Never recopy completed spans when the next chunk starts mid-span.
        self._partial = page[:, -1:] if self.length % size else None
        full = (offset + t) // size
        if full:
            self._pages.append(page[:, :full])

    def _maxima(self):
        return self._pages if self._partial is None else [*self._pages, self._partial]

    def robust_votes(self, active):
        if self.length:
            return self._reduce_maxima(
                [self._cat(self._maxima(), 1)], self._span_size, [(active, self._span_size, False)]
            )[0]
        return None

    def score_spans(self, eligible):
        if self.length:
            return self._scores(self._cat(self._maxima(), 1), eligible)
        return None

    def memory_bytes(self):
        return {"reverse_anchor_bytes": sum(x.nbytes for x in (*self.anchors.values(), *self._maxima()))}


class _Observation:
    """Map physical layer indices to global query slots and distinct key slots."""

    def __init__(self, layout, groups, concatenate, *, queries, keys):
        self._queries, self._keys = {}, {}
        self._cat = concatenate
        self.select = {}
        needed = set(groups) if keys else set()
        for i, (layer, owner, select, _) in enumerate(layout):
            take_query = queries and i in groups.get(owner, ())
            # The first occurrence owns the keys even when only a later layer queries them.
            if take_query or owner in needed:
                self.select[layer] = (i if take_query else None, owner if owner in needed else None, select)
                needed.discard(owner)

    def __call__(self, layer, q, k=None):
        if layer in self.select:
            i, owner, select = self.select[layer]
            if i is not None:
                self._queries.setdefault(i, []).append(select(q[0]))
            if owner is not None:
                self._keys.setdefault(owner, []).append(select(k[0]))

    def _join(self, parts):
        # A native cache can split a prefill chunk at internal flush boundaries.
        return {i: xs[0] if len(xs) == 1 else self._cat(xs, 1) for i, xs in parts.items()}

    @property
    def q(self):
        return self._join(self._queries)

    @property
    def k(self):
        return self._join(self._keys)


class RecallSession:
    """Archive only the reusable body. Replay and generation belong to a private branch."""

    def reset(self, *, opening=(), query_prefix_skip=0):
        self._ngram_index = self._turn_index = self._structure_index = None
        self.cache = self._fresh_cache()
        self.archived_ids = []
        self.opening = list(opening)
        self.query_prefix_skip = query_prefix_skip
        self._opening_query = None
        self.index = self._binary_class(
            self.cfg,
            self.projections,
            taps=self.taps,
            document_start=len(opening),
            storage_tier=self.cfg.residual_storage_tier,
        )
        self.qk_index = self.reverse_index = None
        if self.cfg.qk_bits or opening:
            self.layout = self._layout()
            owners = [owner for _, owner, _, _ in self.layout]
            if owners and self.cfg.qk_bits:
                key_class = self._compact_key_class if self.cfg.qk_pq else self._key_class
                self.qk_index = key_class(self.cfg, owners, document_start=len(opening))
            if owners and len(opening) > max(self.cfg.sink_skip, query_prefix_skip):
                self.reverse_index = self._reverse_class(
                    self.cfg, owners, scales=[scale for _, _, _, scale in self.layout]
                )

    def can_reuse_prefix(self, body_ids):
        return self.archived_ids == body_ids[: len(self.archived_ids)]

    def _field(self, cache):
        return next(iter(self._fields(cache)))

    def _chunks(self, ids, size, position=0, field=None):
        # Never rotate the end of a trained prefix in the extrapolation frame.
        size = size if size and size > 0 else self.cfg.prefill_chunk
        start = 0
        while start < len(ids):
            count = min(len(ids) - start, size)
            if position < self.trained:
                count = min(count, self.trained - position)
            if field is not None and field.merge:
                count = min(count, max(0, self.cfg.anchor - position) + field.capacity - field.n)
            yield ids[start : start + count]
            start += count
            position += count

    def _observe(self, *, queries, keys):
        index = self.qk_index or self.reverse_index
        if index is not None and (queries or keys):
            # Query graph slots must stay identical when a new document retains different heads.
            groups = getattr(index, "all_groups", index.groups)
            return _Observation(self.layout, groups, self.index._cat, queries=queries, keys=keys)

    def _query(self, ids):
        obs = self._observe(queries=self.qk_index is not None, keys=False)
        hidden = self._query_hidden(ids, obs)
        if obs is None:
            return hidden, None
        skip = int(self._bos is not None)
        return hidden, {i: q[:, skip:] for i, q in obs.q.items()}

    def _archive_step(self, part, observe):
        return self._capture_chunk(self.cache, part, observe)

    def _readout_branch(self, prompt_length, *, exact=False, max_tokens=0):
        if exact:
            # Allocate the final layout once. A cached search still forks the
            # original summaries and uses the original attention policy.
            return self._fork(exact=True, prompt_length=prompt_length, max_tokens=max_tokens)
        branch = self._fork()
        room = max(0, self.cfg.readout_window - prompt_length)
        for field in self._fields(branch):
            # A fork stores its ring in chronological order. Retain the newest prefix
            # tokens that fit, without moving the absolute position of the query.
            if field.n > room:
                if room:
                    for x in field.tail:
                        x[..., :room, :] = field._clone(x[..., field.n - room : field.n, :])
                field.n = room
        return branch

    def _query_with_cache(self, ids):
        """Capture a continuation on a private branch, without inserting a second BOS."""
        if not len(ids):
            raise ValueError("A cache-conditioned query cannot be empty")
        branch = self._readout_branch(len(ids), exact=False)
        position = len(self.archived_ids)
        for field in self._fields(branch):
            field.decode_limit = position + len(ids)
        obs = self._observe(queries=self.qk_index is not None, keys=False)
        chunks = [
            self._capture_chunk(branch, part, obs)
            for part in self._chunks(ids, self.cfg.prefill_chunk, position, self._field(branch))
        ]
        hidden = tuple(self.index._cat(list(xs)) for xs in zip(*chunks, strict=True))
        return hidden, obs.q if obs is not None else None

    def _prefill_opening(self, chunk_size):
        hidden, queries, keys = [], {}, {}
        for part in self._archive_chunks(self.opening, chunk_size):
            obs = self._observe(queries=self.qk_index is not None, keys=self.reverse_index is not None)
            hidden.append(self._archive_step(part, obs))
            if obs is not None:
                for target, values in ((queries, obs.q), (keys, obs.k)):
                    for i, x in values.items():
                        target.setdefault(i, []).append(x)
            self.archived_ids.extend(part)
        cat = self.index._cat
        skip = self.query_prefix_skip
        if self.reverse_index is not None:
            self.reverse_index.set_anchors({i: cat(xs, 1) for i, xs in keys.items()}, query_prefix_skip=skip)
        self._opening_query = (
            tuple(cat(list(xs))[skip:] for xs in zip(*hidden, strict=True)),
            {i: cat(xs, 1)[:, skip:] for i, xs in queries.items()},
        )

    def _archive_chunks(self, ids, size):
        return self._chunks(ids, size, len(self.archived_ids), self._field(self.cache))

    def archive(self, token_ids, chunk_size=512):
        compact = self.cfg.qk_pq and self.qk_index is not None
        if len(token_ids):
            self._ngram_index = self._turn_index = self._structure_index = None
            if compact:
                self.qk_index.reserve(len(self.archived_ids) - len(self.opening) + len(token_ids))
        for part in self._archive_chunks(token_ids, chunk_size):
            calibrating = compact and not self.qk_index.means
            obs = self._observe(queries=calibrating or self.reverse_index is not None, keys=self.qk_index is not None)
            residuals = self._archive_step(part, obs)
            self.index.append(part, residuals)
            queries = obs.q if calibrating or self.reverse_index is not None else None
            if calibrating:
                self.qk_index.append(obs.k, queries)
            elif self.qk_index is not None:
                self.qk_index.append(obs.k)
            if self.reverse_index is not None:
                self.reverse_index.append(queries)
            self.archived_ids.extend(part)

    def _finalize(self):
        self.index.finalize_calibration()
        if self.qk_index is not None:
            self.qk_index.finalize_calibration()
        if self.cfg.structured_repair:
            # Build once at the end of prefill, before timing any query.
            headers = self._turn_headers()
            self._turns(headers.separator, headers.controls)
            self._ngrams()
            self._structure()

    def memory_breakdown(self):
        """Separate growing archive storage from fixed calibration and workspace bytes."""
        residual = self.index.memory_breakdown()
        keys = self.qk_index.memory_bytes() if self.qk_index is not None else {"qk_index_bytes": 0}
        reverse = self.reverse_index.memory_bytes()["reverse_anchor_bytes"] if self.reverse_index is not None else 0
        structure = self._structure_index.nbytes if self._structure_index is not None else 0
        ngrams = self._ngram_index.nbytes if self.cfg.structured_repair and self._ngram_index is not None else 0
        turns = self._turn_index.nbytes if self.cfg.structured_repair and self._turn_index is not None else 0
        auxiliary = structure + ngrams + turns
        hbm = residual["hbm_binary_bytes"] + keys.get("qk_hbm_bytes", keys["qk_index_bytes"]) + reverse
        host = (
            residual["host_binary_bytes"]
            + residual["cold_token_bytes"]
            + residual["diverse_centroid_bytes"]
            + keys.get("qk_host_bytes", 0)
            + auxiliary
        )
        fixed = residual["fixed_bytes"] + keys.get("qk_fixed_bytes", 0)
        n = max(1, residual["n_tokens"])
        return {
            **keys,
            "hbm_binary_bytes": residual["hbm_binary_bytes"],
            "host_binary_bytes": residual["host_binary_bytes"],
            "reverse_anchor_bytes": reverse,
            "structure_index_bytes": structure,
            "ngram_index_bytes": ngrams,
            "turn_index_bytes": turns,
            "cold_token_bytes": residual["cold_token_bytes"],
            "diverse_centroid_bytes": residual["diverse_centroid_bytes"],
            "index_bytes": residual["binary_index_bytes"]
            + keys["qk_index_bytes"]
            + reverse
            + auxiliary
            + residual["diverse_centroid_bytes"],
            "hbm_bytes_per_tok": hbm / n,
            "host_bytes_per_tok": host / n,
            "total_bytes_per_tok": (hbm + host) / n,
            "fixed_bytes": fixed,
            "archive_bytes": hbm + host + fixed,
        }

    def _retrieve(self, dense, heads):
        recent = self._field(self.cache).n
        if not self.cfg.diverse_blocks and self.qk_index is None and self.reverse_index is None:
            return self.index.retrieve(dense, exact_recent_len=recent)

        def order(scores, mask, count):
            values = self.index._numpy(scores)
            return np.argsort(np.where(mask, -values, np.inf), kind="stable")[:count]

        def rank(queries, eligible, count):
            rankings = []
            if self.reverse_index is not None:
                rankings.append(order(self.reverse_index.score_spans(eligible), eligible, count))
            if self.cfg.diverse_blocks:
                demand, scores, query = self.index.demand(queries, eligible)
                rankings.append(
                    select_diverse_spans(
                        scores,
                        *demand,
                        self.index.centers,
                        query,
                        span_size=self.cfg.span_size,
                        block_size=self.cfg.block_size,
                        count=count,
                        eligible=eligible,
                    )
                )
            else:
                rankings.append(self.index._rank(queries, eligible, count))
            if self.qk_index is not None:
                if self.cfg.diverse_blocks:
                    qk_demand, qk_scores = self.qk_index.demand(heads, eligible)
                    rankings.append(
                        select_diverse_spans(
                            qk_scores,
                            *qk_demand,
                            self.index.centers,
                            query,
                            span_size=self.cfg.span_size,
                            block_size=self.cfg.block_size,
                            count=count,
                            eligible=eligible,
                        )
                    )
                else:
                    rankings.append(order(self.qk_index.score_spans(heads, eligible), eligible, count))
            return interleave_rankings(*rankings, limit=count)

        hops = self.index.chain(dense, exact_recent_len=recent, rank=rank)
        return sorted(i for hop in hops for i in hop)

    def _turn_headers(self):
        cached = getattr(self, "_role_cache", None)
        if cached is None or cached[0] is not self.tokenizer:
            self._role_cache = self.tokenizer, TurnHeaders.probe(self.tokenizer)
        return self._role_cache[1]

    def _role_replacements(self):
        return self._turn_headers().legacy

    def _ngrams(self):
        if self._ngram_index is None or self._ngram_index.length != len(self.index.cold_ids):
            self._ngram_index = FastNgramIndex(self.index.cold_ids, self.cfg.micro_span)
        return self._ngram_index

    def _structure(self):
        if self._structure_index is None:
            self._structure_index = StructureIndex(self.index._ids, self.cfg.micro_span)
        return self._structure_index

    def _turns(self, newline, special_ids):
        headers = self._turn_headers()
        if tuple(newline) != headers.separator or not headers.controls.issuperset(special_ids):
            headers = replace(headers, separator=tuple(newline), controls=headers.controls.union(special_ids))
        cold = getattr(self.index, "_ids", self.index.cold_ids)
        index = self._turn_index
        if index is None or index.length != len(cold) or index.headers != headers:
            self._turn_index = TurnRoleIndex(headers, cold)
        return self._turn_index

    def _project_query(self, ids, *, conditioned=False):
        hidden, heads = self._query_with_cache(ids) if conditioned else self._query(ids)
        return self.index.project(hidden), heads

    def _project_followup(self, snippet, question):
        """Rank only the snippet by squared distance in the fitted whitening space."""
        ids = snippet + question
        budget = self.cfg.query_novelty_tokens
        if not budget or len(snippet) <= budget or not question:
            return self._project_query(ids)
        hidden, heads = self._query(ids)
        # The query pass may have already removed a leading start token.
        split = len(hidden[0]) - len(question)
        if split > budget:
            self.index.finalize_calibration()
            scores = sum(
                p.whiten(self.index._float(x[:split])).square().sum(-1)
                for p, x in zip(self.index.projections, hidden, strict=True)
            )
            keep = self.index._top_indices(scores, budget)

            def select(x):
                return self.index._cat([x[..., keep, :], x[..., split:, :]], -2)

            hidden = tuple(map(select, hidden))
            if heads is not None:
                heads = {i: select(q) for i, q in heads.items()}
        return self.index.project(hidden), heads

    def _score_adaptive_hop(self, dense, heads, width, *specs, include_reverse=False):
        """Score all requested masks, widths and vote modes in one pass over each archive."""
        columns = {}
        for mask, _, _ in specs:
            if id(mask) not in columns:
                columns[id(mask)] = np.flatnonzero(mask)
        requests = [(columns[id(mask)], target, soft) for mask, target, soft in specs]
        votes = [self.index.scan_votes(dense, width, requests)]
        if self.qk_index is not None:
            votes.append(self.qk_index.scan_votes(heads, width, requests))
        outputs = []
        for i, (mask, target, soft) in enumerate(specs):
            scores = np.zeros(len(mask), np.float32)
            active = columns[id(mask)]
            if len(active) > 1:
                signals = [trimmed_z_np(channel[i]) for channel in votes]
                if (
                    include_reverse
                    and not soft
                    and target == self.cfg.micro_span
                    and self.reverse_index is not None
                    and self.reverse_index.length
                ):
                    signals.append(trimmed_z_np(self.reverse_index.robust_votes(active)))
                scores[active] = np.mean(signals, axis=0) + 0.5 * np.max(signals, axis=0)
            outputs.append(scores)
        return tuple(outputs)

    def _retrieve_adaptive(
        self, dense, heads, query, newline, special_ids, budget_tokens, *, repair_limit=None, suffix_length=0
    ):
        micro = self.cfg.micro_span
        ctx = _Replay(
            self._turns(newline, special_ids),
            query,
            self.cfg,
            self._ngrams,
            self._structure if self.cfg.structured_repair else None,
            suffix_length,
        )
        n = ctx.turns.length
        if repair_limit is None:
            repair_limit = budget_tokens

        def finish(intervals, count, hops):
            width = self.cfg.span_size
            spans = sorted({s for lo, hi in intervals for s in range(lo // width, (hi - 1) // width + 1)})
            meta = {"recall_intervals": intervals, "recall_peaks": count, "recall_hops": hops}
            if self.cfg.structured_repair:
                meta["structure_ms"] = ctx.structure_ms
            return intervals, spans, meta

        starts = np.arange(0, n, micro)
        eligible = starts < n - self._field(self.cache).n
        if not eligible.any():
            eligible[:] = True
        eligible &= np.minimum(starts + micro, n) > self.index.sink_skip
        if not eligible.any() or budget_tokens <= 0:
            return finish([], 0, 0)
        if n < 16 or (
            n <= repair_limit
            and (not self.cfg.structured_repair or ctx.turns.rendered_length([(0, n)]) <= repair_limit)
        ):
            return finish([(0, min(n, repair_limit))], 0, 0)

        # Pooled spans must not cross a stored page boundary, even with custom page sizes.
        peaks = _fast_peaks if self.cfg.structured_repair else _peaks
        group = math.gcd(4, *(getattr(i, "page_size", 4 * micro) // micro for i in (self.index, self.qk_index)))
        hops, snippets = [], []
        for hop in range(3):
            broad = np.logical_or.reduceat(eligible, np.arange(0, len(eligible), group))
            narrow_spec = (eligible, micro, False)
            wide_spec = (broad, micro * group, False)
            if hop == 0:
                # Reduce both vote modes while the short query's rows are resident.
                # Only the small score vectors survive the first pair of scans.
                parts = 2 if micro % 2 == 0 else 1
                fine_width = micro // parts
                starts = np.arange(0, n, fine_width)
                fine_mask = np.repeat(eligible, parts)[: len(starts)]
                fine_mask &= np.minimum(starts + fine_width, n) > self.index.sink_skip
                soft_spec = (eligible, micro, True)
                raw, soft, fine = self._score_adaptive_hop(
                    dense,
                    heads,
                    fine_width,
                    narrow_spec,
                    soft_spec,
                    (fine_mask, fine_width, True),
                    include_reverse=self.reverse_index is not None,
                )
                wide, cached = self._score_adaptive_hop(
                    *self._project_query(query, conditioned=True), micro, wide_spec, soft_spec
                )
            else:
                state = self._project_followup(snippets[:budget_tokens], query)
                raw, wide = self._score_adaptive_hop(*state, micro, narrow_spec, wide_spec)
            scores = np.where(eligible, 0.75 * raw + 0.25 * np.repeat(wide, group)[: len(raw)], 0)
            if hop == 0:
                high = peaks(scores, eligible, 80, max(4.5, 0.25 * scores.max()))
                if max(scores.max(), raw.max()) < 5 or len(high) > 28:
                    windows, count, evidence, graph = diversified(
                        self, ctx, raw, scores, eligible, budget_tokens, fine_mask, fine, soft, cached
                    )
                    windows = repair(ctx, windows, evidence, repair_limit, graph)
                    return finish(windows, count, len(evidence))
                reference = raw
            else:
                scores = 0.8 * bridge_gain(reference, raw, eligible) + 0.2 * scores
            hops.append((scores, eligible))
            if hop == 0:
                seeds = first_seeds(scores, eligible, 8)
                fresh = centers = seeds
            elif hop == 1:
                fresh = peaks(scores, eligible, 3, 4.5, separation=6)
                centers = seeds + fresh
            else:
                break
            eligible = exclude_seeds(eligible, fresh, 8)
            if not fresh or not eligible.any():
                break
            snippets = []
            for c in centers:
                snippet = ctx.turns.format_intervals([(max(0, c * micro - 40), min(n, c * micro + 88))])
                if snippet:
                    snippets.extend(snippet)
                    snippets.extend(newline)

        values = collect_peaks(hops, seeds)
        ranked = sorted(values, key=values.get, reverse=True)
        concentrated = bool(
            ranked and values[ranked[0]] >= 5 and (len(ranked) == 1 or values[ranked[0]] > 2 * values[ranked[1]])
        )
        if concentrated:
            windows = dominant(
                hops,
                ranked,
                n,
                budget_tokens,
                len(newline),
                micro_span=micro,
                measure=ctx.turns.rendered_length,
                scale=ctx.scale,
            )
            count = sum(any(lo <= c * micro < hi for lo, hi in windows) for c in ranked)
        else:
            windows, count = ctx.allocate(values, budget_tokens)
        return finish(repair(ctx, windows, hops, repair_limit, concentrated=concentrated), count, len(hops))

    def _feedback(self, ids, summary, previous):
        prefix = int(ids[0] == self._bos)
        h = self._query_hidden(ids[:prefix] + summary + ids[prefix:])
        raw, dense = [], []
        for x, old, p in zip(h, previous, self.index.projections, strict=True):
            x = self.index._float(x[-len(old) :])
            direction = self.index._normalize((x - self.index._float(old)) @ p.matrix)
            raw.append(x)
            dense.append(self.index._cat([p(x), direction]))
        return raw, dense

    def retrieve_blocks(self, query_ids, *, count=4, feedback=False) -> list[tuple[int, int]]:
        """Return ranked half-open intervals relative to the archived document."""
        ids = list(query_ids)
        if not ids or ids == [self._bos] or not self.index.spans or count <= 0:
            return []
        self._finalize()
        size, span = self.cfg.block_size, self.cfg.span_size
        n = len(self.index.cold_ids)
        nblocks = math.ceil(n / size)
        count = min(count, nblocks)
        previous, heads = self._query(ids)
        dense = self.index.project(previous)
        centers = self.index.centers
        eligible = np.ones(self.index.spans, bool)
        demand, scores, query = self.index.demand(dense, eligible)
        qk_order = []
        if self.qk_index is not None:
            other = self.qk_index.score_spans(heads, np.ones(nblocks, bool), block_size=size)
            qk_order = np.argsort(-self.index._numpy(other), kind="stable").tolist()
        if not feedback:
            order = select_diverse_blocks(*demand, centers, query, count=count)
            chosen = interleave_rankings(order, qk_order, limit=count)
        else:
            mask = gate_pool(demand[2], minimum=count + 1)
            chosen, summary = [], []
            for step in range(count):
                if step:
                    previous, dense = self._feedback(ids, summary, previous)
                    demand, scores, query = self.index.demand(dense, eligible)
                if step % 2 and qk_order:
                    b = next(i for i in qk_order if i not in chosen)
                else:
                    space = Complements(centers, query)
                    for i in chosen:
                        space.add(i)
                    gain = _coverage(*demand, chosen) * space.novelty()
                    b = _best(gain, demand[2], mask)
                chosen.append(b)
                mask[b] = False
                start = b * (size // span)
                best = start + int(scores[start : start + size // span].argmax())
                summary.extend(self.index.cold_ids[best * span : (best + 1) * span].tolist())
        return [(b * size, min(n, (b + 1) * size)) for b in chosen]

    def _memory_exact(self, branch):
        return self._memory(branch)

    def _prepare(
        self,
        ids,
        stats,
        explicit_query_start: int | None = None,
        prefill_chunk=None,
        max_tokens=0,
        explicit_query_end: int | None = None,
        query_prefix_skip=0,
    ):
        start = time.perf_counter()
        cfg = self.cfg
        if explicit_query_start is not None and explicit_query_end is not None:
            raise ValueError("Specify only one of explicit_query_start and explicit_query_end")
        stats.update(
            global_kv_mode=cfg.mode,
            bounded_base=cfg.base,
            exact_fit=False,
            recall_triggered=False,
            recall_spans=[],
            recall_tokens=0,
            search_ms=0.0,
            scan_ms=0.0,
            zca_fit_ms=0.0,
            replay_ms=0.0,
            index_bytes=0,
            structure_index_bytes=0,
            ngram_index_bytes=0,
            turn_index_bytes=0,
            qk_index_bytes=0,
            reverse_anchor_bytes=0,
            diverse_centroid_bytes=0,
            cold_token_bytes=0,
            hbm_binary_bytes=0,
            host_binary_bytes=0,
            hbm_bytes_per_tok=0,
            host_bytes_per_tok=0,
            total_bytes_per_tok=0,
            fixed_bytes=0,
            archive_bytes=0,
            prompt_cached_tokens=0,
        )
        if cfg.qk_pq:
            stats.update(qk_hbm_bytes=0, qk_host_bytes=0, qk_fixed_bytes=0)
        if cfg.adaptive_recall:
            stats.update(recall_intervals=[], recall_peaks=0, recall_hops=0)
        if cfg.structured_repair:
            stats["structure_ms"] = 0.0
        context = min(cfg.readout_window, self.trained)
        if cfg.exact_fit and len(ids) + max_tokens <= context:
            branch = self._fresh_exact_cache()
            # Even changing prefill chunk boundaries can change recurrent reductions.
            logits = self._step_exact(branch, ids, last=True)
            self._sync(logits)
            stats.update(exact_fit=True, prompt_s=time.perf_counter() - start, kv_bytes=self._memory_exact(branch))
            return branch, logits

        opening = []
        if explicit_query_end is not None:
            if not cfg.enable_recall:
                raise ValueError("An opening question requires a recall mode")
            opening, body, suffix = split_prompt_for_top_query(ids, self.tokenizer, anchor_end=explicit_query_end)
            query_prefix_skip = max(query_prefix_skip, int(opening[0] == self._bos))
            query = opening[query_prefix_skip:]
        elif cfg.enable_recall:
            body, query, suffix = split_prompt_for_recall(
                ids, self.tokenizer, explicit_query_start=explicit_query_start, tail_tokens=cfg.query_tail_tokens
            )
            if cfg.exact_readout and explicit_query_start is None:
                # On short-context models even the default query tail may not fit.
                room = max(1, context - max(1, max_tokens) - len(suffix))
                if len(query) > room:
                    body.extend(query[:-room])
                    query = query[-room:]
        if (
            not cfg.enable_recall
            or (not cfg.exact_readout and len(body) <= cfg.exact_recall_threshold)
            or not query
            or query == [self._bos]
        ):
            branch = self._fresh_cache()
            prompt = ids
            position = 0
        else:
            prefix = opening + body if opening else body
            if cfg.exact_readout:
                available = context - max(1, max_tokens) - len(query) - len(suffix)
                if opening:
                    available -= len(self._turn_headers().separator)
                if available < 0:
                    raise ValueError("The question and requested reply exceed the exact readout window")
                replay_room = max(0, available - min(cfg.anchor, len(prefix)))
            if (
                opening != self.opening
                or query_prefix_skip != self.query_prefix_skip
                or not self.can_reuse_prefix(prefix)
            ):
                self.reset(opening=opening, query_prefix_skip=query_prefix_skip)
            reused = len(self.archived_ids)
            fitted = self.index.zca_fit_ms
            try:
                if opening and not reused:
                    self._prefill_opening(prefill_chunk)
                self.archive(prefix[len(self.archived_ids) :], chunk_size=prefill_chunk)
                self._finalize()
            except Exception:
                # A failed layer can leave only part of the prefix advanced.
                self.reset()
                raise
            self._sync()
            search = time.perf_counter()
            if cfg.adaptive_recall:
                limit = max(0, cfg.readout_window - len(query) - max(32, len(suffix)))
                if cfg.exact_readout:
                    limit = min(limit, replay_room)
                if cfg.structured_repair:
                    repair_limit = limit if cfg.replay_budget == XL_REPLAY else min(limit, cfg.replay_budget)
                    budget = min(cfg.replay_budget, round(0.76 * repair_limit), repair_limit)
                else:
                    budget = min(cfg.replay_budget, limit)
                    normal = LARGE_REPLAY if cfg.readout_window >= LARGE_READOUT else BoundedKVConfig.replay_budget
                    repair_limit = limit if cfg.replay_budget == normal else budget
            dense = heads = None
            if not cfg.adaptive_recall or (
                budget and len(body) >= 16 and (len(body) > repair_limit or cfg.structured_repair)
            ):
                hidden, heads = self._opening_query if opening else self._query(query)
                dense = self.index.project(hidden)
                self._sync(*dense)
            scan = time.perf_counter()
            if cfg.adaptive_recall:
                headers = self._turn_headers()
                newline, special_ids = headers.separator, headers.controls
                intervals, spans, meta = self._retrieve_adaptive(
                    dense,
                    heads,
                    query,
                    newline,
                    special_ids,
                    budget,
                    repair_limit=repair_limit,
                    suffix_length=len(suffix),
                )
                end = time.perf_counter()
                stats.update(meta)
                replay = self._turn_index.format_intervals(intervals, max_tokens=repair_limit)
                # Exceptionally dense turn histories use query-local workspace.
                # Keep less than one KiB of boundary data between requests.
                if not cfg.structured_repair and self._turn_index.nbytes >= 1024:
                    self._turn_index = None
            else:
                spans = self._retrieve(dense, heads)
                end = time.perf_counter()
                newline = self.tokenizer.encode("\n", add_special_tokens=False)
                replay = format_replay_tokens(self.index.cold_ids, cfg.span_size, spans, newline)
                if cfg.exact_readout:
                    replay = replay[:replay_room]
            prompt = (list(newline) if opening else []) + replay + query + suffix
            stats.update(self.memory_breakdown())
            stats.update(
                recall_triggered=True,
                recall_spans=spans,
                recall_tokens=len(replay),
                search_ms=1000 * (end - search),
                scan_ms=1000 * (end - scan),
                zca_fit_ms=self.index.zca_fit_ms - fitted,
                prompt_cached_tokens=reused,
            )
            if cfg.adaptive_recall or cfg.exact_readout:
                branch = self._readout_branch(len(prompt), exact=cfg.exact_readout, max_tokens=max_tokens)
            else:
                branch = self._fork()
            position = len(prefix)
            if cfg.exact_readout:
                position = self._field(branch).offset
            else:
                for field in self._fields(branch):
                    field.decode_limit = position + len(prompt) + max(64, max_tokens)
        before = time.perf_counter()
        remaining = len(prompt)
        for part in self._chunks(prompt, prefill_chunk, position, self._field(branch)):
            remaining -= len(part)
            logits = self._step(branch, part, last=remaining == 0)
        self._sync(logits)
        now = time.perf_counter()
        if stats["recall_triggered"]:
            stats["replay_ms"] = 1000 * (now - before)
        stats.update(prompt_s=now - start, kv_bytes=self._memory(branch))
        return branch, logits


@dataclass
class Centroids:
    k: object
    v: object
    mass: object
    pos: object
    stale: object = None

    @property
    def n(self):
        return self.k.shape[-2]


@dataclass
class DecodeTape:
    k_rot: object
    v: object
    bias: object
    length: int
    cursor: int


class BoundedField:
    """One owning layer. Raw storage survives tape invalidation and readout forks."""

    def __init__(self, cfg, trained, rope):
        self.cfg = cfg
        self.trained = trained
        self.rope = rope
        self.merge = cfg.base == "emeans"
        self.local_readout = False
        self.window = cfg.recent_window
        self.decode_limit = None
        self.length = self.n = self.first = 0
        self.anchor = self.tail = self.gist = self.tape = None

    @property
    def capacity(self):
        return self.window + (self.cfg.bridge if self.merge else 0)

    @property
    def offset(self):
        if self.local_readout:
            if self.tape is not None:
                return self.tape.cursor
            return min(self.length, self.cfg.anchor) + self.n
        if self.length < self.trained or self.length < self.cfg.anchor:
            return self.length
        if self.merge:
            return self.cfg.anchor + self.cfg.span + self.n
        return self.cfg.anchor + min(self.n, self.window - 1)

    @property
    def state(self):
        tensors = list(self.anchor or ()) + list(self.tail or ())
        if self.gist is not None:
            tensors.extend(t for t in vars(self.gist).values() if t is not None)
        if self.tape is not None:
            tensors.extend((self.tape.k_rot, self.tape.v, self.tape.bias))
        return tensors

    def memory_bytes(self):
        return sum(t.nbytes for t in self.state)

    def _ordered(self, x):
        if not self.first:
            return x[..., : self.n, :]
        return self._join([x[..., self.first :, :], x[..., : self.first, :]])

    def _copy_into(self, branch, window, *, exact=False, prompt_length=0, max_tokens=0):
        branch.length, branch.n = self.length, self.n
        branch.local_readout = self.local_readout
        if self.local_readout:
            branch.decode_limit = self.decode_limit
        branch.merge = self.merge and not exact
        if exact:
            branch.window = min(window, max(1, self.trained - max(0, max_tokens)))
            # Preserve absolute positions whenever the entire answer fits there.
            # Otherwise pack the raw anchor and newest tail before the replay.
            reserve = max(1, max_tokens)
            branch.local_readout |= self.length + prompt_length + reserve > self.trained
            room = max(0, min(window, self.trained) - reserve - prompt_length)
            anchor = min(self.length, self.cfg.anchor)
            if room < anchor:
                branch.cfg = replace(self.cfg, anchor=room)
            branch.n = min(self.n, max(0, room - anchor))
            branch.decode_limit = min(self.trained - 1, branch.offset + prompt_length + reserve)
        else:
            branch.window = max(window, self.n)
        if self.anchor is not None:
            branch.anchor = tuple(self._clone(x[..., : branch.cfg.anchor, :]) for x in self.anchor)
            branch.tail = tuple(self._alloc(x, branch.capacity) for x in self.tail)
            for x, out in zip(self.tail, branch.tail, strict=True):
                out[..., : branch.n, :] = self._ordered(x)[..., self.n - branch.n :, :]
            if self.gist is not None and not exact:
                branch.gist = Centroids(*(self._clone(x) if x is not None else None for x in vars(self.gist).values()))
        return branch

    def _prefix(self, bounded):
        keys, values = [], []
        a = min(self.length, self.cfg.anchor)
        if a:
            keys.append(self._rotate(self.anchor[0][..., :a, :], 0))
            values.append(self.anchor[1][..., :a, :])
        if self.gist is not None:
            pos = self._gist_positions() if bounded else self.gist.pos
            keys.append(self._rotate(self.gist.k, pos))
            values.append(self.gist.v)
        start = self.length - self.n
        if self.local_readout or (bounded and self.length >= self.cfg.anchor):
            start = a + (self.cfg.span if self.merge else 0)
        if self.n:
            keys.append(self._rotate(self._ordered(self.tail[0]), start))
            values.append(self._ordered(self.tail[1]))
        return keys, values, start + self.n

    def _needs_anchor_correction(self, offset, count):
        return (
            not self.local_readout
            and not self.merge
            and self.cfg.anchor > 0
            and self.length > self.trained
            and offset + count > self.cfg.anchor + self.window
        )

    def _store(self, k, v):
        count = k.shape[-2]
        pair = (k, v)
        if self.anchor is None:
            self.anchor = tuple(self._alloc(x, self.cfg.anchor) for x in pair)
            self.tail = tuple(self._alloc(x, self.capacity) for x in pair)
        take = min(count, max(0, self.cfg.anchor - self.length))
        if take:
            for x, buf in zip(pair, self.anchor, strict=True):
                buf[..., self.length : self.length + take, :] = x[..., :take, :]
        if count > take:
            if not self.merge and count == 1:
                slot = (self.first + self.n) % self.window
                for x, buf in zip(pair, self.tail, strict=True):
                    buf[..., slot : slot + 1, :] = x
                if self.n == self.window:
                    self.first = (self.first + 1) % self.window
                else:
                    self.n += 1
            elif self.n + count - take < self.capacity or (
                not self.merge and self.n + count - take == self.capacity and not self.first
            ):
                for x, buf in zip(pair, self.tail, strict=True):
                    buf[..., self.n : self.n + count - take, :] = x[..., take:, :]
                self.n += count - take
            else:
                remaining = [
                    self._join([self._ordered(buf), x[..., take:, :]]) for buf, x in zip(self.tail, pair, strict=True)
                ]
                self.n += count - take
                if self.merge:
                    while self.n >= self.capacity:
                        self._flush(*[x[..., : self.cfg.bridge, :] for x in remaining], self.length + count - self.n)
                        remaining = [x[..., self.cfg.bridge :, :] for x in remaining]
                        self.n -= self.cfg.bridge
                    self.tape = None
                else:
                    self.n = self.window
                self.first = 0
                for x, buf in zip(remaining, self.tail, strict=True):
                    buf[..., : self.n, :] = x[..., -self.n :, :]
        self.length += count
        if not self.local_readout and self.length == self.trained:
            self.tape = None

    def _prepare_tape(self, k, v):
        if self.first:
            self.tail = tuple(self._ordered(x) for x in self.tail)
            self.first = 0
        keys, values, cursor = self._prefix(self.length >= self.trained)
        size = self.cfg.anchor + self.capacity + (self.cfg.gist if self.merge else 0)
        if self.local_readout and self.decode_limit is not None:
            # The raw prefill ring excludes the reserved reply. Its rotated
            # decode tape must also retain every generated key through the end.
            size = self.decode_limit
        elif self.decode_limit is not None:
            size = min(size, sum(key.shape[-2] for key in keys) + (self.decode_limit - self.length))
        kr, vs = self._alloc(k, size), self._alloc(v, size)
        n = 0
        for key, value in zip(keys, values, strict=True):
            end = n + key.shape[-2]
            kr[..., n:end, :], vs[..., n:end, :] = key, value
            n = end
        self.tape = DecodeTape(kr, vs, self._bias(k, size), n, cursor)

    def update(self, k, v, *, rotated=None):
        """Return rotated keys, values, mask and the query offset for this chunk."""
        t = k.shape[-2]
        if t == 1:
            if self.tape is None:
                self._prepare_tape(k, v)
            tape = self.tape
            cursor = tape.cursor
            slot = tape.length
            if not self.local_readout and not self.merge and self.n == self.window:
                slot = self.cfg.anchor + self.first
            else:
                tape.length += 1
            if rotated is None or self.offset != cursor:
                rotated = self._rotate(k, cursor)
            tape.k_rot[..., slot : slot + 1, :] = rotated
            tape.v[..., slot : slot + 1, :] = v
            tape.cursor += 1
            read = (
                tape.k_rot[..., : tape.length, :],
                tape.v[..., : tape.length, :],
                tape.bias[..., : tape.length] if self.gist is not None else None,
            )
            self._store(k, v)
            # Rebase a translated stream periodically to keep angles small.
            if (
                not self.local_readout
                and not self.merge
                and self.length > self.trained
                and not self.first
                and self.n == self.window
            ):
                self.tape = None
        else:
            self.tape = None
            keys, values, cursor = self._prefix(self.length + t > self.trained)
            keys.append(self._rotate(k, cursor) if rotated is None else rotated)
            values.append(v)
            read = (self._join(keys), self._join(values), self.make_mask(t))
            self._store(k, v)
        return (*read, cursor)
