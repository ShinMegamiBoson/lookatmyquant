"""Shared archive layout, retrieval policy and session lifecycle."""

from __future__ import annotations

import copy
import math
import time
from array import array
from collections import deque
from dataclasses import dataclass

import numpy as np

from .bounded_kv_config import (
    BoundedKVConfig,
    control_ids,
    depth_layer_groups,
    derive_role_replacements,
    format_replay_intervals,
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


def robust_votes_np(centered, mad, *, soft=False):
    """Use the same float32 reduction order for pooled rows on both devices."""
    rms = np.sqrt(np.square(centered).mean(axis=1, keepdims=True))
    scale = np.maximum(np.maximum(1.4826 * mad, 0.25 * rms), 1e-6)
    z = centered / scale
    logp = np.clip(z, -10.0, 20.0) * 2.0
    logp -= logp.max(axis=1, keepdims=True)
    logp -= np.log(np.exp(logp).sum(axis=1, keepdims=True))
    kl = np.maximum((np.exp(logp) * (logp + math.log(z.shape[1]))).sum(axis=1), 0)
    kl[np.ptp(centered, axis=1) <= 1e-6] = 0
    weight, cutoff, cap = (np.sqrt(kl), 1.35, 5.0) if soft else (np.square(kl), 2.5, 8.0)
    excess = np.tanh(np.maximum(z - cutoff, 0.0) / cap)
    return ((weight[:, None] * cap) * excess).sum(axis=0)


def trimmed_z_np(s):
    """Estimate the background without the strongest five percent of votes."""
    if len(s) <= 1:
        return np.zeros_like(s)
    # The scoring tensors use a float32 quantile and a double-precision rank.
    # Rounding the rank first can admit an extra background sample at a boundary.
    bg = s[s <= np.quantile(s, float(np.float32(0.95)))]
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


@dataclass(frozen=True)
class _Replay:
    """A query and a view of the existing document. No token state survives the search."""

    cold_ids: np.ndarray
    query_ids: list[int]
    separator_ids: list[int]
    special_ids: set[int]
    role_replacements: dict[int, list[int]]
    micro_span: int = BoundedKVConfig.micro_span

    def render(self, windows):
        return format_replay_intervals(
            self.cold_ids,
            windows,
            self.separator_ids,
            special_ids=self.special_ids,
            role_replacements=self.role_replacements,
        )

    def measure(self, windows):
        if len(self.separator_ids) == 1 and all(len(ids) == 1 for ids in self.role_replacements.values()):
            return _raw_cost(windows, 1)
        return len(self.render(windows))

    def allocate(self, values, budget, *, points=None):
        return allocate_windows(
            values,
            len(self.cold_ids),
            micro_span=self.micro_span,
            budget_tokens=budget,
            separator_tokens=len(self.separator_ids),
            measure=self.measure,
            distributed=points is not None,
            points=points,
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


def _fingerprints(x, width):
    # Vector arithmetic wraps modulo 2**64, including four-token sequences.
    x = np.asarray(x, dtype=np.uint64)
    h = x[: max(0, len(x) - width + 1)].copy()
    for j in range(1, width):
        h = h * np.uint64(1_000_003) + x[j : j + len(h)]
    return h.view(np.int64)


def numerical_links(ctx, mask, initial):
    """Score rare query matches and link distant spans sharing short token sequences."""
    ids = np.asarray(ctx.cold_ids, dtype=np.uint64)
    q = np.asarray(ctx.query_ids, dtype=np.uint64)
    m, micro = len(mask), ctx.micro_span
    direct = np.zeros(m)
    edges = {}
    links = [[] for _ in range(m)]
    if len(ids) < 16 or not m:
        return direct, links
    source = _spread(initial)
    for width, factor in ((1, 0.32), (2, 1.0), (3, 0.85), (4, 0.5)):
        h = _fingerprints(ids, width)
        keys, inv, cnt = np.unique(h, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        freq = cnt[inv]
        cap = 12 if width == 1 else 64
        if len(q) >= width:
            match = np.isin(keys, _fingerprints(q, width))[inv] & (freq <= cap)
            pos = np.flatnonzero(match)
            np.add.at(direct, pos // micro, factor / np.sqrt(freq[pos]))
        cap = 5 if width == 1 else 10
        pos = np.flatnonzero((freq >= 2) & (freq <= cap))
        if not len(pos):
            continue
        order = pos[np.argsort(inv[pos], kind="stable")]
        for offset in range(1, cap):
            a, b = order[:-offset], order[offset:]
            keep = (inv[a] == inv[b]) & (np.abs(a - b) >= 96)
            a, b = a[keep], b[keep]
            if not len(a):
                continue
            u, v = a // micro, b // micro
            useful = (source[u] > 0.045) | (source[v] > 0.045)
            u, v, a = u[useful], v[useful], a[useful]
            weights = factor / np.sqrt(freq[a] - 1)
            for x, y, w in zip(u.tolist(), v.tolist(), weights.tolist(), strict=True):
                key = (min(x, y), max(x, y))
                edges[key] = edges.get(key, 0.0) + w
    for (a, b), w in edges.items():
        w = min(3.2, math.sqrt(w))
        links[a].append((b, w))
        links[b].append((a, w))
    return np.minimum(direct, 4.0) * mask, links


def propagate(source, links, mask):
    result = np.zeros(len(mask))
    for c, row in enumerate(links):
        if row and mask[c]:
            vals = sorted((source[j] * w for j, w in row), reverse=True)
            result[c] = vals[0] + 0.4 * sum(vals[1:5])
    return result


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
):
    """Place compact windows for diffuse matches or grow context around strong peaks."""
    sep, budget = separator_tokens, budget_tokens

    def cost(windows):
        raw = _raw_cost(windows, sep)
        return raw if measure is None else max(raw, measure(windows))

    centers = list(values)
    if distributed:
        centers.sort(key=lambda c: (-values[c], c))

    def interval(c, width):
        p = points[c] if points is not None else c * micro_span + min(20, micro_span - 1)
        return max(0, p - width // 2), min(n, p + (width + 1) // 2)

    gap = 5 if distributed else 32
    width = 96
    if distributed:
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
        if distributed and width > 36:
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
    for _ in range(160):
        if used >= budget:
            break
        best = None
        current = _raw_cost(windows, sep)
        step = min(16 if distributed else 64, budget - used)
        i = 0
        for c in centers:
            if distributed:
                w = widths[c]
                if w >= 256:
                    continue
                trial = merge_intervals(windows + [interval(c, w + step)], gap)
                delta = _raw_cost(trial, sep) - current
                if delta <= 0:
                    widths[c] += step
                    continue
                if delta > budget - used:
                    continue
                priority = math.sqrt(max(0.001, values[c])) * step / ((w + 8) * delta)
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
                best = key, c, trial
        if best is None:
            break
        _, c, trial = best
        length = cost(trial)
        if length > budget:
            break
        windows, used = trial, length
        steps[c] += 1
        widths[c] += step
    return windows, len(retained)


def dominant(hops, ranked, n, budget, sep, *, micro_span=BoundedKVConfig.micro_span):
    """Optimize a tapered core and the marginal benefit of separate supporting windows."""
    if not ranked or not n or budget <= 0:
        return []
    center = ranked[0] * micro_span
    width = min(budget, 2400, n)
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
    extra_max = min(spare, 768)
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


def repair(ctx, windows, hops, budget, graph=None):
    """Spend remaining space on uncovered evidence reachable in one or two links."""
    n, sep, micro = len(ctx.cold_ids), len(ctx.separator_ids), ctx.micro_span
    used = max(_raw_cost(windows, sep), ctx.measure(windows))
    if not windows or budget - used < 40 or n < 256:
        return windows
    scores, mask = hops[0]
    strength = np.minimum(_normalize_evidence(scores, mask), 2.5)
    for curve, valid in hops[1:]:
        strength = np.maximum(strength, 0.72 * np.minimum(_normalize_evidence(curve, valid), 2.5))
    loc = np.arange(len(mask)) * micro + micro // 2
    covered = np.zeros(len(mask), dtype=bool)
    for a, b in windows:
        covered |= (loc >= a) & (loc < b)
    direct, links = graph if graph is not None else numerical_links(ctx, mask, strength)
    source = _spread(strength) * (0.2 + 0.8 * covered) + 0.9 * direct
    linked = propagate(source, links, mask)
    evidence = 1.8 * direct + 0.24 * strength + linked
    evidence += 0.31 * propagate(np.minimum(linked, 2.5), links, mask)
    candidates = _peaks(evidence, mask & ~covered, 112, 0.35, 2)
    plan = windows
    for _ in range(32):
        current = _raw_cost(plan, sep)
        best = None
        for c in candidates:
            if covered[c]:
                continue
            a, b = max(0, micro * c - 24), min(n, micro * c + 64)
            trial = merge_intervals(plan + [(a, b)], 6)
            delta = _raw_cost(trial, sep) - current
            if delta <= 0 or used + delta > budget:
                continue
            gain = evidence[c] + 0.42 * sum(min(2.0, w) for j, w in links[c] if covered[j])
            key = gain / (delta + 24), gain, -c
            if best is None or key > best[0]:
                best = key, c, trial, a, b
        if best is None:
            break
        _, c, trial, a, b = best
        length = max(_raw_cost(trial, sep), ctx.measure(trial))
        covered[c] = True
        if length <= budget:
            plan, used = trial, length
            covered |= (loc >= a) & (loc < b)
    return plan


def diversified(session, ctx, dense, heads, conditioned, raw, mixed, mask, budget):
    """Localize diffuse or crowded evidence with softer votes and independent follow-ups."""
    n, micro = len(ctx.cold_ids), ctx.micro_span
    parts = 2 if micro % 2 == 0 else 1
    fine_width = micro // parts
    starts = np.arange(0, n, fine_width)
    fine_mask = np.repeat(mask, parts)[: len(starts)]
    fine_mask &= np.minimum(starts + fine_width, n) > session.index.sink_skip
    score_hop = session._score_adaptive_hop
    fine = score_hop(dense, heads, fine_mask, span_size=fine_width, soft=True)

    def paired(x):
        return np.pad(x, (0, parts * len(mask) - len(x))).reshape(-1, parts).max(1)

    soft = score_hop(dense, heads, mask, soft=True)
    cached = score_hop(*conditioned, mask, soft=True)
    curves = [_normalize_evidence(x, mask) for x in (raw, mixed, soft, cached, paired(fine))]
    combined = np.mean(curves, axis=0) + 0.25 * np.max(curves, axis=0)
    padded = np.pad(combined, 2)
    score = combined + 0.09 * sum(padded[i : i + len(mask)] for i in range(5))
    graph = numerical_links(ctx, mask, score)
    direct, links = graph
    score += 0.52 * np.minimum(direct, 2.5)
    anchors = _peaks(score, mask, 6, separation=5)
    bridge, support = np.zeros_like(score), np.zeros_like(score)
    fine_bridge, linked = np.zeros_like(fine), []
    for i, c in enumerate(anchors[:5]):
        snippet = ctx.render([(max(0, c * micro - 56), min(n, c * micro + 104))])
        valid = exclude_seeds(mask, [c], 4)
        if not snippet or valid.sum() < 2:
            continue
        state = session._project_query(snippet[: min(192, budget)] + ctx.query_ids)
        gain = bridge_gain(soft, score_hop(*state, valid, soft=True), valid)
        contrast = _normalize_evidence(gain, valid)
        weight = 1.0 if i < 2 else 0.75
        bridge = np.maximum(bridge, weight * contrast)
        support += np.minimum(contrast, 2) * weight
        linked.extend(_peaks(gain, valid, 6, separation=2, avoid=linked, distance=2))
        if i < 2:
            valid_fine = np.repeat(valid, parts)[: len(fine)] & fine_mask
            detail = score_hop(*state, valid_fine, span_size=fine_width, soft=True)
            fine_bridge = np.maximum(
                fine_bridge, _normalize_evidence(bridge_gain(fine, detail, valid_fine), valid_fine)
            )
    detail = _normalize_evidence(fine, fine_mask) + 0.65 * fine_bridge
    score += 0.78 * bridge + 0.14 * support + 0.20 * paired(detail)
    source = _spread(_normalize_evidence(score, mask)) + direct
    anchor_mass = np.zeros_like(score)
    anchor_mass[anchors] = 1
    source += 1.3 * _spread(anchor_mass, (0.55, 0.9, 1, 0.9, 0.55))
    relational = propagate(source, links, mask)
    score += 0.82 * _normalize_evidence(relational, mask)
    chosen = _peaks(score, mask, 48, separation=2)
    for curve in curves + [relational, direct]:
        chosen.extend(_peaks(curve, mask, 5, separation=2, avoid=chosen, distance=2))
    chosen = list(dict.fromkeys(chosen + anchors[:5] + linked))
    chosen.extend(_peaks(score, mask, 24, separation=1, avoid=chosen, distance=1))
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

    def _vote_rows(self, maxima, active, *, soft=False):
        # Each query row has its own background. Only its final votes are additive.
        self._realize(maxima)
        step = max(1, _VOTE_ELEMENTS // max(1, len(active)))
        if len(maxima) <= step:
            return self._robust_votes(maxima, active, soft=soft)
        votes = np.zeros(len(active), np.float32)
        for start in range(0, len(maxima), step):
            votes += self._robust_votes(maxima[start : start + step], active, soft=soft)
        return votes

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

    def __init__(self, cfg=None, projections=None, *, taps=(0, 1), document_start=0):
        self.cfg = cfg or BoundedKVConfig()
        self.projections = projections
        self.taps = taps if projections is None else tuple(p.layer for p in projections)
        self.span_size = self.cfg.span_size
        self.page_size = max(1, BLOCK // self.span_size) * self.span_size
        self._ids = array("i")
        self._pages = []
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

    def memory_bytes(self):
        centers = 0
        if self.cfg.diverse_blocks:
            centers = sum(x.nbytes for x in self._centers)
            if self._partial_centers is not None:
                centers += self._partial_centers.nbytes
        return {
            "binary_index_bytes": sum(x.nbytes for page in self._pages for x in page),
            "diverse_centroid_bytes": centers,
            "cold_token_bytes": self.cold_ids.nbytes,
            "projection_bytes": sum(p.mean.nbytes + p.matrix.nbytes for p in self.projections or ()),
        }

    def _encode(self, residuals):
        if self.cfg.diverse_blocks:
            dense = self._stack([p(h) for p, h in zip(self.projections, residuals, strict=True)])
            codes = tuple(self._pack_signs(x) for x in dense)
            self._append_centers(dense)
        else:
            codes = tuple(self._pack(p, h) for p, h in zip(self.projections, residuals, strict=True))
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
        maxima = self._cat([self._maxima(q, i, self.sink_skip) for i, q in enumerate(queries)])
        scores = self._scores(maxima, eligible)
        self._realize(maxima, scores)
        block = _block_demand(
            self._numpy(self._float(maxima)), eligible, self.cfg.block_size // self.span_size, self.cfg.tau
        )
        query = tuple(self._numpy(self._dense(q)) for q in queries)
        return block, self._numpy(scores), query

    def robust_votes(self, queries, active, *, span_size, soft=False):
        view = self._pool_view(span_size)
        step = max(1, _VOTE_ELEMENTS // max(view.spans, view.page_size))
        if sum(map(len, queries)) <= step:
            maxima = self._cat([view._maxima(q, i, self.sink_skip) for i, q in enumerate(queries)])
            return self._vote_rows(maxima, active, soft=soft)
        votes = np.zeros(len(active), np.float32)
        for i, q in enumerate(queries):
            for start in range(0, len(q), step):
                votes += self._vote_rows(view._maxima(q[start : start + step], i, self.sink_skip), active, soft=soft)
        return votes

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

    def robust_votes(self, query_nope_heads, active, *, span_size, soft=False):
        self.finalize_calibration()
        view = self._pool_view(span_size)
        votes = np.zeros(len(active), np.float32)
        for owner, pages in self._pages.items():
            # A shared owner can have many query layers. Limit pooled half-precision
            # rows to 4 MiB, then reduce them in smaller float32 batches.
            columns = sum(math.ceil(page[0].shape[1] / span_size) for page in pages)
            heads = self.rotations[owner].shape[0]
            step = max(1, 4 * _VOTE_ELEMENTS // (heads * max(columns, self.page_size)))
            for q in self._owner_queries(query_nope_heads, owner, step):
                votes += self._vote_rows(view._owner_maxima(owner, q), active, soft=soft)
        return votes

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
            return self._vote_rows(self._cat(self._maxima(), 1), active)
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
        self.cache = self._fresh_cache()
        self.archived_ids = []
        self.opening = list(opening)
        self.query_prefix_skip = query_prefix_skip
        self._opening_query = None
        self.index = self._binary_class(self.cfg, self.projections, taps=self.taps, document_start=len(opening))
        self.qk_index = self.reverse_index = None
        if self.cfg.qk_bits or opening:
            self.layout = self._layout()
            owners = [owner for _, owner, _, _ in self.layout]
            if owners and self.cfg.qk_bits:
                self.qk_index = self._key_class(self.cfg, owners, document_start=len(opening))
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
            return _Observation(self.layout, index.groups, self.index._cat, queries=queries, keys=keys)

    def _query(self, ids):
        obs = self._observe(queries=self.qk_index is not None, keys=False)
        hidden = self._query_hidden(ids, obs)
        if obs is None:
            return hidden, None
        skip = int(self._bos is not None)
        return hidden, {i: q[:, skip:] for i, q in obs.q.items()}

    def _archive_step(self, part, observe):
        return self._capture_chunk(self.cache, part, observe)

    def _query_with_cache(self, ids):
        """Capture a continuation on a private branch, without inserting a second BOS."""
        if not len(ids):
            raise ValueError("A cache-conditioned query cannot be empty")
        branch = self._fork()
        position = len(self.archived_ids)
        room = max(0, self.cfg.readout_window - len(ids))
        for field in self._fields(branch):
            # A fork stores its ring in chronological order. Retain the newest prefix
            # tokens that fit, without moving the absolute position of the query.
            if field.n > room:
                if room:
                    for x in field.tail:
                        x[..., :room, :] = field._clone(x[..., field.n - room : field.n, :])
                field.n = room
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
        for part in self._archive_chunks(token_ids, chunk_size):
            obs = self._observe(queries=self.reverse_index is not None, keys=self.qk_index is not None)
            residuals = self._archive_step(part, obs)
            self.index.append(part, residuals)
            if self.qk_index is not None:
                self.qk_index.append(obs.k)
            if self.reverse_index is not None:
                self.reverse_index.append(obs.q)
            self.archived_ids.extend(part)

    def _finalize(self):
        self.index.finalize_calibration()
        if self.qk_index is not None:
            self.qk_index.finalize_calibration()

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

    def _role_replacements(self):
        cached = getattr(self, "_role_cache", None)
        if cached is None or cached[0] is not self.tokenizer:
            self._role_cache = self.tokenizer, derive_role_replacements(self.tokenizer)
        return self._role_cache[1]

    def _project_query(self, ids, *, conditioned=False):
        hidden, heads = self._query_with_cache(ids) if conditioned else self._query(ids)
        return self.index.project(hidden), heads

    def _score_adaptive_hop(self, dense, heads, eligible, *, span_size=None, soft=False, include_reverse=False):
        active = np.flatnonzero(eligible)
        scores = np.zeros(len(eligible), np.float32)
        if len(active) > 1:
            width = self.cfg.micro_span if span_size is None else span_size
            signals = [trimmed_z_np(self.index.robust_votes(dense, active, span_size=width, soft=soft))]
            if self.qk_index is not None:
                signals.append(trimmed_z_np(self.qk_index.robust_votes(heads, active, span_size=width, soft=soft)))
            if include_reverse and self.reverse_index is not None and self.reverse_index.length:
                signals.append(trimmed_z_np(self.reverse_index.robust_votes(active)))
            scores[active] = np.mean(signals, axis=0) + 0.5 * np.max(signals, axis=0)
        return scores

    def _retrieve_adaptive(self, dense, heads, query, newline, special_ids, budget_tokens, *, repair_limit=None):
        micro = self.cfg.micro_span
        ctx = _Replay(self.index.cold_ids, query, newline, special_ids, self._role_replacements(), micro)
        n = len(ctx.cold_ids)
        if repair_limit is None:
            repair_limit = budget_tokens

        def finish(intervals, count, hops):
            width = self.cfg.span_size
            spans = sorted({s for lo, hi in intervals for s in range(lo // width, (hi - 1) // width + 1)})
            meta = {"recall_intervals": intervals, "recall_peaks": count, "recall_hops": hops}
            return intervals, spans, meta

        starts = np.arange(0, n, micro)
        eligible = starts < n - self._field(self.cache).n
        if not eligible.any():
            eligible[:] = True
        eligible &= np.minimum(starts + micro, n) > self.index.sink_skip
        if not eligible.any() or budget_tokens <= 0:
            return finish([], 0, 0)
        if n <= repair_limit or n < 16:
            return finish([(0, min(n, repair_limit))], 0, 0)

        # Pooled spans must not cross a stored page boundary, even with custom page sizes.
        group = math.gcd(4, *(getattr(i, "page_size", 4 * micro) // micro for i in (self.index, self.qk_index)))
        hops, tokens = [], query
        for hop in range(3):
            if hop:
                dense, heads = self._project_query(tokens)
            raw = self._score_adaptive_hop(
                dense, heads, eligible, include_reverse=hop == 0 and self.reverse_index is not None
            )
            conditioned = self._project_query(tokens, conditioned=True)
            broad = np.logical_or.reduceat(eligible, np.arange(0, len(eligible), group))
            wide = self._score_adaptive_hop(*conditioned, broad, span_size=micro * group)
            scores = np.where(eligible, 0.75 * raw + 0.25 * np.repeat(wide, group)[: len(raw)], 0)
            if hop == 0:
                high = _peaks(scores, eligible, 80, max(4.5, 0.25 * scores.max()))
                if max(scores.max(), raw.max()) < 5 or len(high) > 28:
                    windows, count, evidence, graph = diversified(
                        self, ctx, dense, heads, conditioned, raw, scores, eligible, budget_tokens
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
                fresh = _peaks(scores, eligible, 3, 4.5, separation=6)
                centers = seeds + fresh
            else:
                break
            eligible = exclude_seeds(eligible, fresh, 8)
            if not fresh or not eligible.any():
                break
            snippets = []
            for c in centers:
                snippet = ctx.render([(max(0, c * micro - 40), min(n, c * micro + 88))])
                if snippet:
                    snippets.extend(snippet)
                    snippets.extend(newline)
            tokens = snippets[:budget_tokens] + query

        values = collect_peaks(hops, seeds)
        ranked = sorted(values, key=values.get, reverse=True)
        if ranked and values[ranked[0]] >= 5 and (len(ranked) == 1 or values[ranked[0]] > 2 * values[ranked[1]]):
            windows = dominant(hops, ranked, n, budget_tokens, len(newline), micro_span=micro)
            count = sum(any(lo <= c * micro < hi for lo, hi in windows) for c in ranked)
        else:
            windows, count = ctx.allocate(values, budget_tokens)
        return finish(repair(ctx, windows, hops, repair_limit), count, len(hops))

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
            recall_triggered=False,
            recall_spans=[],
            recall_tokens=0,
            search_ms=0.0,
            scan_ms=0.0,
            zca_fit_ms=0.0,
            replay_ms=0.0,
            index_bytes=0,
            qk_index_bytes=0,
            reverse_anchor_bytes=0,
            diverse_centroid_bytes=0,
            cold_token_bytes=0,
            prompt_cached_tokens=0,
        )
        if cfg.adaptive_recall:
            stats.update(recall_intervals=[], recall_peaks=0, recall_hops=0)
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
        if not cfg.enable_recall or len(body) <= cfg.exact_recall_threshold or not query or query == [self._bos]:
            branch = self._fresh_cache()
            prompt = ids
            position = 0
        else:
            prefix = opening + body if opening else body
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
                limit = max(0, cfg.readout_window - len(query) - len(suffix) - 32)
                budget = min(cfg.replay_budget, limit)
                repair_limit = limit if cfg.replay_budget == BoundedKVConfig.replay_budget else budget
            dense = heads = None
            if not cfg.adaptive_recall or (budget and len(body) > repair_limit and len(body) >= 16):
                hidden, heads = self._opening_query if opening else self._query(query)
                dense = self.index.project(hidden)
                self._sync(*dense)
            scan = time.perf_counter()
            if cfg.adaptive_recall:
                newline = list(self.tokenizer.encode("\n", add_special_tokens=False))
                special_ids = control_ids(self.tokenizer)
                intervals, spans, meta = self._retrieve_adaptive(
                    dense, heads, query, newline, special_ids, budget, repair_limit=repair_limit
                )
                end = time.perf_counter()
                stats.update(meta)
                replay = format_replay_intervals(
                    self.index.cold_ids,
                    intervals,
                    newline,
                    special_ids=special_ids,
                    role_replacements=self._role_replacements(),
                )[:repair_limit]
            else:
                spans = self._retrieve(dense, heads)
                end = time.perf_counter()
                newline = self.tokenizer.encode("\n", add_special_tokens=False)
                replay = format_replay_tokens(self.index.cold_ids, cfg.span_size, spans, newline)
            prompt = (list(newline) if opening else []) + replay + query + suffix
            memory = self.index.memory_bytes()
            for index in (self.qk_index, self.reverse_index):
                if index is not None:
                    stats.update(index.memory_bytes())
            stats["diverse_centroid_bytes"] = memory["diverse_centroid_bytes"]
            stats.update(
                recall_triggered=True,
                recall_spans=spans,
                recall_tokens=len(replay),
                search_ms=1000 * (end - search),
                scan_ms=1000 * (end - scan),
                zca_fit_ms=self.index.zca_fit_ms - fitted,
                prompt_cached_tokens=reused,
                index_bytes=memory["binary_index_bytes"]
                + stats["qk_index_bytes"]
                + stats["reverse_anchor_bytes"]
                + stats["diverse_centroid_bytes"],
                cold_token_bytes=memory["cold_token_bytes"],
            )
            branch = self._fork()
            position = len(prefix)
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
        self.window = cfg.recent_window
        self.decode_limit = None
        self.length = self.n = self.first = 0
        self.anchor = self.tail = self.gist = self.tape = None

    @property
    def capacity(self):
        return self.window + (self.cfg.bridge if self.merge else 0)

    @property
    def offset(self):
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

    def _copy_into(self, branch, window):
        branch.window = max(window, self.n)
        branch.length, branch.n = self.length, self.n
        if self.anchor is not None:
            branch.anchor = tuple(self._clone(x) for x in self.anchor)
            branch.tail = tuple(self._alloc(x, branch.capacity) for x in self.tail)
            for x, out in zip(self.tail, branch.tail, strict=True):
                out[..., : self.n, :] = self._ordered(x)
            if self.gist is not None:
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
        if bounded and self.length >= self.cfg.anchor:
            start = a + (self.cfg.span if self.merge else 0)
        if self.n:
            keys.append(self._rotate(self._ordered(self.tail[0]), start))
            values.append(self._ordered(self.tail[1]))
        return keys, values, start + self.n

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
        if self.length == self.trained:
            self.tape = None

    def _prepare_tape(self, k, v):
        if self.first:
            self.tail = tuple(self._ordered(x) for x in self.tail)
            self.first = 0
        keys, values, cursor = self._prefix(self.length >= self.trained)
        size = self.cfg.anchor + self.capacity + (self.cfg.gist if self.merge else 0)
        if self.decode_limit is not None:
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
            if not self.merge and self.n == self.window:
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
            if not self.merge and self.length > self.trained and not self.first and self.n == self.window:
                self.tape = None
        else:
            self.tape = None
            keys, values, cursor = self._prefix(self.length + t > self.trained)
            keys.append(self._rotate(k, cursor) if rotated is None else rotated)
            values.append(v)
            read = (self._join(keys), self._join(values), self.make_mask(t))
            self._store(k, v)
        return (*read, cursor)
