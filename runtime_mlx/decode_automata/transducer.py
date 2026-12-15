"""One causal decoding controller per row. An action always governs the *next* draw."""

from __future__ import annotations

import math
import re
import weakref
from array import array
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import Enum

from .adaptive_sampler import (
    AdaptiveDryTracker,
    SamplingDirective,
    compute_drift_stagnation,
)
from .alphabet import PIVOT, CompiledAlphabet, compile_alphabet  # noqa: F401 - public re-export
from .belief_monitor import BeliefMonitor
from .detectors import Detectors, extend_hash
from .profiles import (
    CYCLE_CONTRASTIVE_STRENGTH,
    THINK_CUE_BOUNDARY_WINDOW,
    ModelAutomatonProfile,
    get_profile,
)
from .state_graph import CycleHit, ReasoningStateGraph
from .wisdom import wisdom_cue_key, wisdom_mode


class CacheOpKind(str, Enum):
    NONE = "NONE"
    PUSH = "PUSH"
    POP_AND_INJECT = "POP_AND_INJECT"
    INJECT = "INJECT"
    FORCE_EXIT = "FORCE_EXIT"


@dataclass(frozen=True)
class CacheOp:
    kind: CacheOpKind = CacheOpKind.NONE
    frame_id: int | None = None
    inject_ids: tuple[int, ...] = ()
    reason: str = ""
    target_gen_len: int | None = None
    ban_token_id: int | None = None
    force_exit: bool = False  # The injected tokens switch from reasoning to the final channel.
    contrastive_ids: tuple[int, ...] = ()
    contrastive_strength: float = 0.0

    @property
    def ends_generation(self):
        return self.kind == CacheOpKind.FORCE_EXIT and self.reason in (
            "post_think_spillover",
            "post_think_loop",
        )

    def stops_after_injection(self, ids, stop_ids, room):
        if self.ends_generation:
            return room > 0
        if self.kind == CacheOpKind.POP_AND_INJECT and self.force_exit:
            return False  # A terminal rewind starts the visible answer.
        return bool(ids and ids[-1] in stop_ids)


def clamp_injection(op, remaining, alphabet, profile=None, *, stop_ids=()):
    """Retain a complete model-native closing marker when a breadcrumb reaches the row budget."""
    ids = tuple(op.inject_ids)
    if remaining <= 0:
        return ()
    if getattr(op, "ends_generation", False) and stop_ids and (not ids or ids[-1] not in stop_ids):
        return (min(stop_ids),)
    if len(ids) <= remaining:
        return ids
    # On a short budget, retain the native close marker even if it is split
    # across tokenizer pieces or follows an explanatory lead-in.
    pieces = [alphabet.tok_text[t] for t in ids]
    text = "".join(pieces)
    marker = (
        profile.think_close
        if profile is not None
        else (alphabet.tok_text[alphabet.think_close_id] if alphabet.think_close_id is not None else "")
    )
    at = text.find(marker) if marker else -1
    if at < 0:
        return () if op.kind == CacheOpKind.FORCE_EXIT else ids[:remaining]
    offset = 0
    for first, piece in enumerate(pieces):
        offset += len(piece)
        if offset > at:
            break
    last = first + 1
    while offset < at + len(marker):
        offset += len(pieces[last])
        last += 1
    if op.kind != CacheOpKind.FORCE_EXIT and not getattr(op, "force_exit", False):
        return ids[:first] if first < remaining < last else ids[:remaining]
    if last - first > remaining:
        return ids[: min(remaining, first)]
    # Inkling switches roles with additional special tokens. Keep the whole
    # switch when possible, or stop at the fully closed thinking message.
    return ids[first:] if len(ids) - first <= remaining else ids[first:last]


_NONE = CacheOp()


@dataclass(frozen=True)
class AutomatonAction:
    logit_patches: tuple[tuple[int, float], ...] = ()
    presence_penalty_override: float | None = None
    temp_delta: float = 0.0
    cache_op: CacheOp = _NONE
    sampling: SamplingDirective | None = None


_NO_ACTION = AutomatonAction()
_PIVOTS = ("Wait", "Hold on", "Actually", "Hmm", "Oops")
_SOFT_LOOPS = frozenset(("windowed_ngram", "macro_cycle", "parametric_spiral"))
_THINK_BOUNDARIES = (".", "\n", "?", "!")


def _fences(text, backticks):
    """Count Markdown fence crossings, including a fence split across tokens."""
    crossings = 0
    for char in text:
        if char != "`":
            backticks = 0
        elif backticks < 3:
            backticks += 1
            crossings += backticks == 3
    return crossings, backticks


def _select_contrastive_tokens(erased, prefix, alphabet, top_k):
    """Keep opening content and tokens disproportionately common on the erased branch."""
    if top_k <= 0:
        return ()
    special = alphabet.turn_starts | {alphabet.think_open_id, alphabet.think_close_id, alphabet.eos_id}
    branch_counts = Counter(erased)
    prefix_counts = Counter(prefix)
    eligible = set()
    scored = []
    for tid, count in branch_counts.items():
        if tid in special or tid in alphabet.whitespace_ids or not 0 <= tid < len(alphabet.tok_text):
            continue
        piece = alphabet.tok_text[tid].strip()
        if len(piece) < 2 or not any(c.isalnum() for c in piece):
            continue
        eligible.add(tid)
        if count >= 2:
            branch_rate = (count + 0.5) / (len(erased) + 1.0)
            prefix_rate = (prefix_counts[tid] + 1.0) / (len(prefix) + 1.0)
            ratio = branch_rate / prefix_rate
            if ratio > 1.5:
                scored.append((tid, ratio * math.log1p(count)))
    opening = list(dict.fromkeys(tid for tid in erased[:32] if tid in eligible))[:4]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    combined = dict.fromkeys(opening + [tid for tid, score in scored])
    return tuple(combined)[:top_k]


@dataclass
class _Phase:
    turn_start: int = 0
    turn_event_start: int = 0
    in_think: bool = False
    after_think: bool = False
    think_toks: int = 0
    final_toks: int = 0
    in_code_block: bool = False
    backticks: int = 0
    at_bol: bool = True
    indent: int = 0
    line_prefix: str | None = ""
    line_parts: list = field(default_factory=list)
    line_start: int = 0
    line_had_code: bool = False
    tag_prefix: str = ""
    pivots: deque = field(default_factory=deque)
    cooldown_until: int = 0
    temp_left: int = 0
    ban_next: tuple = ()
    solution_seen: bool = False
    box_tail: str = ""
    box_depth: int = 0
    nudge_left: int = 0
    nudge_used_in_burst: bool = False
    clean_progress_toks: int = 0
    burst_strikes: int = 0
    post_think_recoveries: int = 0
    post_think_boost: bool = False
    contrastive_ids: tuple[int, ...] = ()
    contrastive_left: int = 0
    timed_wait: int = 0
    final_text_started: bool = False
    prefilled_runway_fence: tuple[bool, int] | None = None
    belief_cue_pending: bool = False

    def snapshot(self, *, copy_line):
        return replace(
            self,
            pivots=self.pivots.copy(),
            line_parts=self.line_parts.copy() if copy_line else self.line_parts,
        )


@dataclass(frozen=True)
class _FrameMeta:
    frame_id: int
    gen_len: int
    phase: _Phase
    total_rewinds: int
    branch_start: int
    aborted_first_tokens: tuple[int, ...] = ()
    failures: int = 0
    dry_snapshot: tuple[int, ...] | None = None

    @property
    def in_code_block(self):
        return self.phase.in_code_block

    @property
    def in_think(self):
        return self.phase.in_think

    @property
    def indent(self):
        return self.phase.indent

    @property
    def at_bol(self):
        return self.phase.at_bol


@dataclass(eq=False)
class _Cursor:
    journal_offset: int
    serial: int
    gen_len: int
    history: list
    hashes: array
    content: array
    phase: _Phase
    line_len: int
    detectors: Detectors
    detector_state: tuple
    frames: list
    rewinds_used: int
    max_clean_gen_len: int
    last_rewind_frontier: int
    zero_progress_rewinds: int
    last_fork_score: float | None
    pending: CacheOp
    exit_sent: bool
    post_exit_sent: bool
    counts: Counter
    triggers: Counter
    events: list
    graph: ReasoningStateGraph | None
    graph_cursor: tuple | None
    belief: BeliefMonitor | None
    belief_cursor: tuple | None
    tree_fork: tuple[CycleHit, tuple[int, ...]] | None
    tree_branch: bool
    cycle_burst: _CycleBurst | None
    dry_snapshot: tuple[int, ...] | None
    wisdom_snapshot: tuple[Counter, Counter] | None


@dataclass(frozen=True)
class _CycleBurst:
    sampled_at: int
    contrastive_ids: tuple[int, ...]
    contrastive_strength: float
    temp_delta: float


class RowAutomaton:
    def __init__(
        self,
        profile: ModelAutomatonProfile | str,
        alphabet: CompiledAlphabet | None,
        max_new_tokens: int,
        base_presence_penalty: float,
        prompt_ids=(),
        *,
        stop_ids=(),
    ):
        self.profile = get_profile(profile) if isinstance(profile, str) else profile
        self.alphabet = alphabet
        self.max_new_tokens = max_new_tokens
        timed = self.profile.timed_budget
        self._exit_margin = (
            timed.hard_margin_toks if timed.enabled else self.profile.soft_exit_margin_toks
        )
        if not timed.enabled and self.profile.model_family == "qwen35" and max_new_tokens >= 64:
            self._exit_margin = min(self._exit_margin, max_new_tokens // 4)
        self.base_presence_penalty = base_presence_penalty
        self.history = []
        self._hashes = array("Q", [0])
        self._content = array("I", [0])
        self._phase = _Phase()
        self._final_config = self.profile.final_loop_detector
        self.frames: list[_FrameMeta] = []
        self.rewinds_used = 0
        self.max_clean_gen_len = self.last_rewind_frontier = self.zero_progress_rewinds = 0
        self.last_fork_score = None
        self._pending = _NONE
        self._exit_sent = self._post_exit_sent = False
        self._counts = Counter()
        self._triggers = Counter()
        if self.profile.wisdom.enabled:
            self._wisdom_strikes = Counter()
            self._wisdom_modes = Counter()
        self._events = []
        self._undo = []
        self._undo_base = 0
        self._cursors = weakref.WeakSet()
        self._serial = 0
        self._graph = (
            ReasoningStateGraph(self.profile.state_graph, alphabet)
            if self.profile.state_graph.enabled else None
        )
        self._belief = (
            BeliefMonitor(self.profile.belief_monitor) if self.profile.belief_monitor.enabled else None
        )
        self.tree_fork: tuple[CycleHit, tuple[int, ...]] | None = None
        self._tree_branch = False
        self._cycle_burst: _CycleBurst | None = None
        cfg = self.profile.adaptive_sampling
        self._stock = self.profile.name == "stock" and not cfg.enabled
        if alphabet is None and not self._stock:
            raise ValueError("A guarded automaton needs a compiled alphabet")
        self._dry = None
        if cfg.enabled:
            exempt = frozenset(stop_ids) | alphabet.special_ids | {
                tid for tid in (alphabet.eos_id, alphabet.think_close_id) if tid is not None
            }
            self._dry = AdaptiveDryTracker(window=cfg.dry_window, exempt_ids=exempt)
            self._dry_guard_patches = ()
            self._dry_guard_ids = frozenset()
            self._next_dry_count = 0
            self._next_stagnation = 0.0
        self._tag_prefixes = frozenset(alphabet._tag_masks) if alphabet is not None else frozenset()
        if alphabet is None:
            # A passive stock observer only consumes recurrent-state telemetry.
            self._reset_detectors()
            return
        if self._exit_margin > 0 and self.profile.model_family == "inkling2":
            self._exit_margin = max(self._exit_margin, len(alphabet.forced_think_exit_ids))
        self._think_open_ids = alphabet.think_open_ids or frozenset((alphabet.think_open_id,))
        self._final_entry = alphabet.think_close_id
        self._runway_entry = (
            alphabet.final_channel_id if alphabet.final_channel_id is not None else self._final_entry
        )
        if (
            (timed.enabled and not timed.checkpoint_at_think_close)
            and alphabet.final_channel_id is not None
        ):
            self._final_entry = alphabet.final_channel_id
        self._channel_markers = self._think_open_ids | {alphabet.think_close_id, self._final_entry}
        # A previous message can contain both control tags. Only the most recent
        # channel marker in the current turn determines the generation phase.
        for i in range(len(prompt_ids) - 1, -1, -1):
            tid = int(prompt_ids[i])
            if tid in self._channel_markers:
                self._phase.in_think = tid in self._think_open_ids
                self._phase.after_think = tid == self._final_entry
                self._phase.final_text_started |= tid == self._runway_entry
                self._phase.prefilled_runway_fence = None
                for token in prompt_ids[i + 1 :]:
                    self._text(self._piece(int(token)), 0, observe=False)
                break
            if timed.enabled and tid == self._runway_entry and not self._phase.final_text_started:
                # v5 ignores prefilled visible text after a new role header.
                # Only the runway needs to know if that prefix opened a fence.
                self._phase.final_text_started = True
                suffix = "".join(self._piece(int(t)) for t in prompt_ids[i + 1:])
                crossings, tail = _fences(suffix, 0)
                if crossings % 2 or tail:
                    self._phase.prefilled_runway_fence = (bool(crossings % 2), tail)
            if tid in alphabet.turn_starts:
                break
        self._reset_detectors()
        self._counts.clear()
        if self._phase.after_think and self.profile.post_think_max_recoveries > 0:
            self._pending = self._push(channel_entry=True)

    @property
    def in_think(self):
        return self._phase.in_think

    @property
    def in_code_block(self):
        return self._phase.in_code_block

    @property
    def indent(self):
        return self._phase.indent

    @property
    def at_bol(self):
        return self._phase.at_bol

    @property
    def think_toks(self):
        return self._phase.think_toks

    @property
    def burst_strikes(self):
        return self._phase.burst_strikes

    @property
    def last_turn_start(self):
        return self._phase.turn_start

    def _piece(self, token):
        # Model heads can have padding rows without tokenizer entries.
        return self.alphabet.tok_text[token] if 0 <= token < len(self.alphabet.tok_text) else ""

    def _append(self, token):
        self.history.append(token)
        self._hashes.append(extend_hash(self._hashes[-1], token))
        self._content.append(self._content[-1] + (token not in self.alphabet.whitespace_ids))
        if self._graph is not None and self.in_think and token not in self._channel_markers:
            hit = self._graph.observe_token(token, len(self.history))
            if hit is None or self.profile.state_graph_observe_only:
                return None
            if not self.profile.tree_search_enabled and not self._tree_branch:
                return hit
            if not self._tree_branch and self.tree_fork is None:
                self.tree_fork = hit, tuple(self.history[:hit.cycle_entry_pos])
        return None

    def _fence(self, text):
        st = self._phase
        if "`" not in text:
            if text:
                st.backticks = 0
            return
        crossings, st.backticks = _fences(text, st.backticks)
        if crossings:
            st.in_code_block ^= bool(crossings % 2)
            st.line_had_code = True

    def _boxed_solution(self, text):
        st = self._phase
        if st.solution_seen or not (st.box_depth or st.box_tail or "\\" in text):
            return
        marker = r"\boxed{"
        for c in text:
            if st.box_depth:
                st.box_depth += (c == "{") - (c == "}")
                if not st.box_depth:
                    st.solution_seen = True
                    return
            else:
                tail = st.box_tail + c
                if tail == marker:
                    st.box_depth, st.box_tail = 1, ""
                else:
                    st.box_tail = tail if marker.startswith(tail) else ("\\" if c == "\\" else "")

    def _pivot(self, n):
        st, guard = self._phase, self.profile.pivot_guard
        while st.pivots and st.pivots[0] <= n - guard.window_tokens:
            st.pivots.popleft()
        st.pivots.append(n)
        self._counts["pivots"] += 1
        if st.in_think and guard.enabled:
            if self.profile.exit_on_post_solution_pivot and st.solution_seen:
                return "post_solution_doubt", st.line_start
            if guard.cooldown_trigger_hits and len(st.pivots) >= guard.cooldown_trigger_hits:
                if n >= st.cooldown_until:
                    self._counts["pivot_cooldowns"] += 1
                st.cooldown_until = n + guard.cooldown_steps
            if (
                guard.storm_trigger_hits
                and len(st.pivots) >= guard.storm_trigger_hits
                and st.think_toks >= guard.storm_min_think_toks
            ):
                return "pivot_storm", st.pivots[0] - 1
        return None

    def _text(self, text, n, *, observe):
        st = self._phase
        param = self.profile.loop_detector
        collect = observe and st.in_think and param.param_line_hits and param.param_line_window
        watch_pivots = (
            st.in_think
            and self.profile.pivot_guard.enabled
            or st.after_think
            and self.profile.post_think_guard
        )
        hit = None
        for j, part in enumerate(text.split("\n")):
            if j:
                if collect:
                    found = self._det.line(
                        "".join(st.line_parts),
                        st.line_start,
                        n,
                        not st.line_had_code and st.think_toks >= param.param_min_think_toks,
                    )
                    hit = hit or found
                st.line_parts = []
                st.line_start = n if not part else max(0, n - 1)
                st.indent, st.at_bol, st.line_prefix = 0, True, ""
                st.line_had_code, st.backticks = st.in_code_block, 0
            if not part:
                continue
            if st.at_bol:
                plain = part.lstrip(" ")
                st.indent += len(part) - len(plain)
                st.at_bol = not plain
                self._counts["max_indent"] = max(self._counts["max_indent"], st.indent)
            self._fence(part)
            if collect:
                st.line_parts.append(part)
            if (
                watch_pivots
                and st.line_prefix is not None
                and not st.line_had_code
                and not st.in_code_block
            ):
                prefix = (
                    st.line_prefix + part.lstrip(" \t\r")
                    if not st.line_prefix
                    else st.line_prefix + part
                )[:16]
                if PIVOT.match(prefix):
                    if observe:
                        found = self._pivot(n)
                        hit = hit or found
                    st.line_prefix = None
                else:
                    st.line_prefix = prefix if any(p.startswith(prefix) for p in _PIVOTS) else None
            if self.profile.exit_on_post_solution_pivot and st.in_think and not st.line_had_code:
                self._boxed_solution(part)
        if self._tag_prefixes and st.in_think and ("<" in text or st.tag_prefix):
            tail = (st.tag_prefix + text).rsplit("<", 1)
            prefix = "<" + tail[-1] if len(tail) == 2 else ""
            st.tag_prefix = prefix if prefix in self._tag_prefixes else ""
        return hit

    def _reset_detectors(self, *, new_turn=False):
        config = self._final_config if self._phase.after_think else self.profile.loop_detector
        fresh = Detectors(config, len(self.history))
        if hasattr(self, "_det"):
            fresh.copy_drift_from(self._det)
            if new_turn:
                fresh.gdn.last_drift = fresh.router.last_drift = None
        self._det = fresh
        if self._dry is not None:
            self._dry.reset()
        self.last_fork_score = None

    def _advance(self, token, *, observe):
        st = self._phase
        n = len(self.history)
        if token in self._channel_markers:
            opening = token in self._think_open_ids
            self._phase = _Phase(
                turn_start=st.turn_start,
                turn_event_start=st.turn_event_start,
                in_think=opening,
                after_think=token == self._final_entry,
                final_text_started=token == self._runway_entry,
                line_start=n,
                burst_strikes=st.burst_strikes,
                post_think_recoveries=st.post_think_recoveries,
                post_think_boost=st.post_think_boost if not opening else False,
            )
            self._reset_detectors()
            self.frames.clear()
            if opening:
                self._exit_sent = self._post_exit_sent = False
                if self._graph is not None:
                    self._graph = ReasoningStateGraph(self.profile.state_graph, self.alphabet)
                if self._belief is not None:
                    self._belief = BeliefMonitor(self.profile.belief_monitor)
            return None
        if token == self._runway_entry:
            st.final_text_started = True
        if st.in_think:
            st.think_toks += 1
        elif st.after_think:
            st.final_toks += 1
        piece = self._piece(token)
        if st.prefilled_runway_fence is not None:
            opened, tail = st.prefilled_runway_fence
            crossings, tail = _fences(piece, tail)
            st.prefilled_runway_fence = (opened ^ bool(crossings % 2), tail)
        return self._text(piece, n, observe=observe)

    def _active_indent_cap(self):
        st = self._phase
        return self.profile.indent_cap_spaces if st.in_think and not st.in_code_block else None

    def _observe_adaptive_draw(self, token):
        # Count a directive only when its draw is consumed. Checkpoint reads,
        # injected tokens and the unused last action never inflate these totals.
        if self._next_dry_count:
            self._counts["dry_steps"] += 1
            self._counts["dry_tokens_penalized"] += self._next_dry_count
        if self._next_stagnation:
            self._counts["drift_escape_steps"] += 1
            self._counts["max_drift_stagnation"] = max(
                self._counts["max_drift_stagnation"], self._next_stagnation
            )
        self._next_dry_count = 0
        self._next_stagnation = 0.0
        cfg = self.profile.adaptive_sampling
        if (
            cfg.dry_multiplier and (self.in_think or not cfg.dry_think_only)
            and token not in self._channel_markers
        ):
            self._dry.push(token)

    def _adaptive_policy(self, patches, delta):
        cfg = self.profile.adaptive_sampling
        mature = self.think_toks >= 256 if self.in_think else (
            not cfg.drift_think_only and len(self.history) - self.last_turn_start >= 256
        )
        stagnation = 0.0
        if cfg.drift_warn_threshold > 0 and mature:
            stagnation = compute_drift_stagnation(
                self._det.latest_cycle_drift(), cfg.drift_warn_threshold, cfg.drift_hard_threshold
            )
        dry = ()
        if cfg.dry_multiplier and (self.in_think or not cfg.dry_think_only):
            # Alphabet guards are immutable and reused on most draws. Exclude
            # masked continuations before selecting the strongest DRY patches.
            if patches is not self._dry_guard_patches:
                self._dry_guard_patches = patches
                self._dry_guard_ids = frozenset(tid for tid, bias in patches if bias == -math.inf)
            dry = self._dry.penalties(
                cfg.dry_multiplier * (1.0 + cfg.drift_dry_boost * stagnation),
                cfg.dry_base, cfg.dry_allowed_length, cfg.dry_max_penalty, cfg.dry_max_tokens,
                exempt_ids=self._dry_guard_ids,
            )
            if dry and patches:
                merged = {}
                for tid, bias in patches + dry:
                    merged[tid] = -math.inf if tid in self._dry_guard_ids else merged.get(tid, 0.0) + bias
                patches = tuple(merged.items())
            elif dry:
                patches = dry
        self._next_dry_count = len(dry)
        self._next_stagnation = stagnation
        directive = SamplingDirective(
            temp_scale=cfg.answer_temp_scale if self._phase.after_think else 1.0,
            temp_add=delta + cfg.drift_temp_gain * stagnation,
            edt_enabled=cfg.edt_enabled, edt_t_min=cfg.edt_t_min,
            edt_h_low=cfg.edt_h_low, edt_h_high=cfg.edt_h_high, edt_gamma=cfg.edt_gamma,
            min_p=cfg.min_p if self.in_think or cfg.min_p_answer is None else cfg.min_p_answer,
        )
        return patches, directive

    def _action(self, op=_NONE):
        if self._stock:
            return _NO_ACTION
        a, st, p = self.alphabet, self._phase, self.profile
        cap = self._active_indent_cap()
        room = max(-1, cap - st.indent) if st.at_bol and cap is not None else None
        cooldown = st.in_think and len(self.history) < st.cooldown_until
        bias = 0.0
        if not st.in_code_block:
            if cooldown:
                bias = p.pivot_guard.cooldown_bias
            elif p.post_think_guard and st.after_think:
                bias = p.post_think_pivot_bias
        patches = a.patches(
            room, p.tag_lockdown and st.in_think, st.tag_prefix, bias, indent_active=cap is not None
        )
        if (
            p.prose_repeat_bias
            and not self.base_presence_penalty
            and st.in_think
            and not st.in_code_block
            and self._det.near_until > len(self.history)
            and self.history
        ):
            patches += ((self.history[-1], p.prose_repeat_bias),)
        if st.ban_next:
            patches += tuple((tid, -math.inf) for tid in st.ban_next)
        burst = self._cycle_burst
        active_sketch = ()
        if burst is not None:
            elapsed = self._counts["sampled_tokens"] - burst.sampled_at
            if elapsed < p.stack.contrastive_bias_steps:
                active_sketch = burst.contrastive_ids
            elif elapsed >= p.stack.post_rewind_temp_steps:
                self._cycle_burst = burst = None
        if st.contrastive_left > 0 and st.contrastive_ids:
            strength = (
                p.stack.contrastive_bias_strength * st.contrastive_left / p.stack.contrastive_bias_steps
            )
            patches += tuple(
                (tid, strength) for tid in st.contrastive_ids
                if tid not in active_sketch
            )
        delta = (
            p.stack.post_rewind_temp_delta * st.temp_left / p.stack.post_rewind_temp_steps
            if st.temp_left
            else 0.0
        )
        penalty = None
        if st.nudge_left > 0:
            delta += p.soft_nudge_temp_delta * st.nudge_left / p.soft_nudge_steps
            if not st.in_code_block:
                penalty = self.base_presence_penalty + p.soft_nudge_penalty_delta
        if burst is not None:
            patches += tuple((tid, burst.contrastive_strength) for tid in active_sketch)
            if elapsed < p.stack.post_rewind_temp_steps:
                delta = burst.temp_delta
        if p.phase_scoped_code_penalty and st.in_code_block:
            penalty = 0.0
        elif st.after_think and not st.in_code_block and st.post_think_boost:
            penalty = max(self.base_presence_penalty, p.post_think_recovery_penalty)
        elif (
            self._exit_sent
            and st.after_think
            and not st.in_code_block
            and self.base_presence_penalty == 0
        ):
            penalty = 0.8
        sampling = None
        if self._dry is not None:
            patches, sampling = self._adaptive_policy(patches, delta)
        return AutomatonAction(patches, penalty, delta, op, sampling=sampling)

    def _record_event(self, kind, reason, drift, **extra):
        if drift is not None:
            extra.update(drift_64=drift[0], min_cycle_drift=drift[1])
        if reason == "router_state_stall" and self._det.router.last_drift is not None:
            jsd, cycle = self._det.router.last_drift
            extra.update(jsd_64=jsd, min_cycle_jsd=cycle)
        self._events.append(dict(kind=kind, reason=reason, gen_len=len(self.history), **extra))

    def _event(self, op, *, drift=None, **extra):
        self._pending = op
        self._triggers[op.reason] += 1
        if op.force_exit:
            extra["force_exit"] = True
        self._record_event(op.kind.value, op.reason, drift or self._det.last_drift, **extra)
        return op

    def _force(self, reason, *, frame=None, onset=None):
        """Close reasoning, optionally removing the terminal loop before feeding the closing cue."""
        target = len(self.history) if frame is None else frame.gen_len
        room = self.max_new_tokens - target
        if room <= 0:
            return _NONE
        op = CacheOp(
            CacheOpKind.FORCE_EXIT,
            inject_ids=self.alphabet.forced_think_exit_ids,
            reason=reason,
            force_exit=True,
        )
        if reason == "soft_budget_cap" and self.profile.timed_budget.enabled:
            timed_exit = self.alphabet.inject_ids["timed_budget_exit"]
            if len(timed_exit) <= room:
                op = replace(op, inject_ids=timed_exit)
        if room < len(op.inject_ids):
            op = replace(op, inject_ids=clamp_injection(op, room, self.alphabet, self.profile))
        if not op.inject_ids or room < len(op.inject_ids):
            raise ValueError(
                f"{room} remaining tokens cannot hold the {self.profile.name} channel transition"
            )
        self._exit_sent = True
        self._counts["force_exits"] += 1
        if frame is not None:
            return self._rewind(frame, op, onset)
        return self._event(op)

    def _budget_due(self):
        remaining = self.max_new_tokens - len(self.history)
        return self.in_think and not self._exit_sent and 0 < remaining <= self._exit_margin

    def _budget(self):
        if not self._budget_due():
            return _NONE
        frame = None
        n = len(self.history)
        if (
            self.profile.soft_budget_rewind_on_repeat
            and self.profile.stack.enabled
            and (
                self._det.near_until > n
                or self._det.partial_cycle(self.history, self._hashes, self._content, budget_exit=True)
            )
        ):
            frame = self._clean_frame(max(0, n - 64), force_exit=True)
        return self._force("soft_budget_cap", frame=frame)

    def _cue_boundary(self, tok_id, waited, window, boundaries):
        return waited >= window or self._piece(tok_id).endswith(boundaries)

    def _wisdom_ids(self, reason):
        if not self.profile.wisdom.enabled:
            return None
        mode = wisdom_mode(reason)
        if mode is None:
            return None
        index = self._wisdom_strikes[mode]
        self._wisdom_strikes[mode] += 1
        ids = self.alphabet.inject_ids.get(wisdom_cue_key(mode, index))
        if not ids:
            return None
        self._wisdom_modes[mode] += 1
        self._counts["wisdom_injections"] += 1
        if index >= 1 and mode != "timed_warn":
            self._counts["wisdom_strike2_injections"] += 1
        return ids

    def _inject_cue(self, reason):
        ids = self._wisdom_ids(reason) or self.alphabet.inject_ids[reason]
        self._counts["injections"] += 1
        return self._event(CacheOp(CacheOpKind.INJECT, inject_ids=ids, reason=reason))

    def _belief_action(self, tok_id, signal):
        st = self._phase
        if signal == "force_close":
            st.belief_cue_pending = False
            return self._force("belief_force_close")
        if signal == "consolidate":
            st.belief_cue_pending = True
        if st.belief_cue_pending and not self._budget_due():
            waited = st.think_toks - self._belief.consolidate_at + 1
            if self._cue_boundary(tok_id, waited, THINK_CUE_BOUNDARY_WINDOW, _THINK_BOUNDARIES):
                st.belief_cue_pending = False
                return self._inject_cue("belief_consolidate")
        return _NONE

    def _timed_cue(self, tok_id):
        st, timed = self._phase, self.profile.timed_budget
        remaining = self.max_new_tokens - len(self.history)
        if st.in_think:
            reason = "timed_budget_warn"
            margin, window = timed.warn_margin_toks, timed.warn_boundary_window
            boundaries = _THINK_BOUNDARIES
        elif st.final_text_started:
            in_code = st.prefilled_runway_fence[0] if st.prefilled_runway_fence else st.in_code_block
            if in_code:
                st.timed_wait = 0
                return _NONE
            reason = "final_runway"
            margin, window = timed.final_runway_margin_toks, timed.final_boundary_window
            boundaries = (".", "\n")
        else:
            st.timed_wait = 0
            return _NONE
        if not 0 < remaining <= margin:
            return _NONE
        if self._triggers[reason] and (
            not st.turn_event_start
            or any(e["reason"] == reason for e in self._events[st.turn_event_start:])
        ):
            return _NONE
        st.timed_wait += 1
        if self._cue_boundary(tok_id, st.timed_wait, window, boundaries):
            return self._inject_cue(reason)
        return _NONE

    def initial_action(self) -> AutomatonAction:
        """Return the guards and budget action for the first draw."""
        if self._stock:
            return _NO_ACTION
        return self._action(self._pending if self._pending is not _NONE else self._budget())

    def prime_tree_branch(
        self, prefix_ids: Sequence[int], cue_ids: Sequence[int], repel_token_ids: Sequence[int]
    ) -> AutomatonAction:
        """Account for prefix and cue already prefilled after the original prompt, before any draw."""
        if self.history or self._tree_branch:
            raise ValueError("A tree branch must be primed on a fresh row")
        if len(prefix_ids) + len(cue_ids) > self.max_new_tokens:
            raise ValueError("Prefilled branch exceeds the generated-token budget")
        self._tree_branch = True
        self.frames.clear()
        self._pending = _NONE
        self._counts["pushes"] = 0
        for retained in (prefix_ids, cue_ids):
            for token in retained:
                token = int(token)
                self._append(token)
                self._advance(token, observe=False)
        self._counts["injected_tokens"] += len(cue_ids)
        self._reset_detectors()
        self._cycle_burst = _CycleBurst(
            self._counts["sampled_tokens"], tuple(repel_token_ids), CYCLE_CONTRASTIVE_STRENGTH, 0.20,
        )
        return self.initial_action()

    def _frame_meta(self, frame_id):
        n = len(self.history)
        return _FrameMeta(
            frame_id, n, self._phase.snapshot(copy_line=True), self.rewinds_used, n,
            dry_snapshot=self._dry.snapshot() if self._dry is not None else None,
        )

    def _save_frame(self):
        cfg = self.profile.stack
        n = len(self.history)
        depth = min(2, cfg.max_depth) if self._phase.after_think else cfg.max_depth
        if len(self.frames) == depth:
            idx = 0
            if (
                cfg.multiscale_retention
                and depth >= 3
                and n - self.frames[0].gen_len <= cfg.deep_rewind_max_span_toks
            ):
                idx = min(
                    range(1, depth - 1),
                    key=lambda i: self.frames[i + 1].gen_len - self.frames[i - 1].gen_len,
                )
            frame_id = self.frames.pop(idx).frame_id
        else:
            used = {f.frame_id for f in self.frames}
            frame_id = next(i for i in range(cfg.max_depth) if i not in used)
        self.frames.append(self._frame_meta(frame_id))
        self._counts["pushes"] += 1
        return CacheOp(CacheOpKind.PUSH, frame_id=frame_id)

    def _push(self, *, channel_entry=False):
        cfg = self.profile.stack
        if not cfg.enabled or cfg.max_depth < 1:
            return _NONE
        st, n = self._phase, len(self.history)
        prev = self.frames[-1].gen_len if self.frames else 0
        if st.after_think and self.profile.post_think_max_recoveries > 0:
            if channel_entry and not st.in_code_block:
                return self._save_frame()
            interval = self.profile.post_think_checkpoint_interval_toks
            distance = n - prev if self.frames else st.final_toks
        elif st.in_think:
            interval = cfg.checkpoint_interval_toks if prev else cfg.first_checkpoint_toks
            distance = n - (prev or self.last_turn_start)
        else:
            return _NONE
        if (
            (not st.at_bol and not (cfg.fork_checkpointing and st.in_think and prev))
            or st.indent
            or st.in_code_block
            or n < st.cooldown_until
            or n <= self._det.near_until
        ):
            return _NONE
        early = distance < interval
        if early:
            if not (
                cfg.fork_checkpointing
                and st.in_think
                and prev
                and distance >= cfg.min_fork_interval_toks
            ):
                return _NONE
            score = self.last_fork_score
            external = (
                cfg.fork_score_threshold is not None
                and score is not None
                and score >= cfg.fork_score_threshold
            )
            h16, ema = self._det.recent_entropy_16(), self._det.entropy_ema
            spike = (
                h16 is not None
                and ema is not None
                and h16 >= max(cfg.fork_entropy_min_abs, cfg.fork_entropy_ratio * ema)
            )
            if not (external or spike):
                return _NONE
        if self._det.partial_cycle(self.history, self._hashes, self._content):
            return _NONE
        if early:
            self._counts["fork_pushes"] += 1
        return self._save_frame()

    def _clean_frame(self, onset, *, force_exit, cycle_entry=False):
        cfg = self.profile.stack
        n = len(self.history)
        span = cfg.max_exit_rewind_span_toks if force_exit else cfg.max_rewind_span_toks
        if cycle_entry and not force_exit:
            # Entry is a prefix length. A checkpoint there precedes the first cycle token.
            earliest = n - span
            latest = min(onset, n - cfg.min_rewind_backtrack_toks)
            for frame in reversed(self.frames):
                if earliest <= frame.gen_len <= latest and (
                    not cfg.staircase_backoff or frame.failures < cfg.max_frame_retries
                ):
                    return frame
        if cfg.staircase_backoff and not force_exit:
            span = min(cfg.deep_rewind_max_span_toks, span * (1 << min(self.burst_strikes, 4)))
        earliest = max(n - span, cfg.min_exit_frame_toks if force_exit else 1)
        latest = n - cfg.min_rewind_backtrack_toks
        eligible = [f for f in reversed(self.frames) if earliest <= f.gen_len <= latest]
        if cfg.staircase_backoff and not force_exit:
            eligible = [f for f in eligible if f.failures < cfg.max_frame_retries] or eligible
        if eligible:
            return next((f for f in eligible if f.gen_len < onset), eligible[0])
        return None

    def _restore_text(self, frame):
        target = frame.gen_len
        if self._cursors:  # a speculative cursor still owns the original branch
            self.history = self.history[:target]
            self._hashes = self._hashes[: target + 1]
            self._content = self._content[: target + 1]
        else:
            del self.history[target:]
            del self._hashes[target + 1 :]
            del self._content[target + 1 :]
        self._phase = frame.phase.snapshot(copy_line=True)
        if self._dry is not None:
            self._dry.restore(frame.dry_snapshot)
        if self._graph is not None:
            self._graph.restore(target)
        if self._belief is not None and self.in_think:
            self._belief.restore(self.think_toks)

    def _failure_breadcrumb(self, target, fallback):
        a = self.alphabet
        special = a.special_ids | a.turn_starts | {a.think_open_id, a.think_close_id, a.eos_id}
        limit = self.profile.stack.failure_breadcrumb_max_tokens
        parts = []
        for i in range(target, len(self.history)):
            if len(parts) >= limit:
                break
            tid = self.history[i]
            piece = self._piece(tid)
            if tid in special or not piece or (not parts and not piece.strip()):
                continue
            if not parts:
                piece = piece.lstrip()
            end = re.search(r"[.!?\n]", piece) if len(parts) >= 3 else None
            parts.append(piece if end is None else piece[: end.end()])
            if end is not None:
                break
        # A token limit can bisect a marker. Drop the unfinished marker as well.
        text = re.sub(r"<[^>]*(?:>|$)|>", " ", "".join(parts))
        clause = " ".join(text.split())[:80].rstrip()
        while len(clause) >= 8:
            cue = f"\n\n[Discarded stalled branch starting with: {clause} — trying a different approach.]\n"
            try:
                ids = a.encode_text(cue)
            except (KeyError, TypeError, ValueError):
                break
            if not ids or any(t in special for t in ids):
                break
            if len(ids) <= 48:
                return ids if a.decode_text(ids) == cue else fallback
            clause = clause[: -max(1, len(ids) - 48)].rstrip()
        return fallback

    def _rewind(self, frame, op, onset, *, cycle=None, **details):
        cfg = self.profile.stack
        target, n = frame.gen_len, len(self.history)
        live = self._phase
        drift = self._det.last_drift
        think_retry = live.in_think and not op.force_exit
        selected = ()
        if think_retry and cycle is None and cfg.contrastive_bias_enabled:
            selected = _select_contrastive_tokens(
                self.history[target:],
                self.history[max(0, target - 2048) : target],
                self.alphabet,
                cfg.contrastive_bias_top_k,
            )
        ban = (
            self.history[frame.branch_start]
            if live.in_think and cfg.ban_aborted_first_token and frame.branch_start < n
            else None
        )
        aborted = frame.aborted_first_tokens
        if ban is not None and ban not in aborted:
            aborted += (ban,)
        self.frames = [f for f in self.frames if f.gen_len < target]
        self.frames.append(
            replace(
                frame, aborted_first_tokens=aborted, branch_start=target, failures=frame.failures + 1
            )
        )
        self._restore_text(frame)
        st = self._phase
        # A POP restores the retained text's parse. Decisions already spent on the erased
        # branch stay spent. Speculative rollback, in contrast, restores the entire cursor.
        st.burst_strikes = live.burst_strikes
        st.nudge_used_in_burst = live.nudge_used_in_burst
        st.post_think_recoveries = live.post_think_recoveries
        st.post_think_boost = live.post_think_boost
        st.clean_progress_toks = st.nudge_left = st.contrastive_left = 0
        st.contrastive_ids = ()
        self._reset_detectors()
        if op.force_exit:
            self._counts["exit_rewinds"] += 1
        elif think_retry:
            st.ban_next = aborted
            st.temp_left = cfg.post_rewind_temp_steps if cycle is None else 0
            self.rewinds_used += 1
            st.burst_strikes += 1
            if cycle is None and cfg.contrastive_bias_enabled:
                st.contrastive_ids = selected
                st.contrastive_left = cfg.contrastive_bias_steps
            if cycle is not None or cfg.contrastive_bias_enabled:
                self._counts["contrastive_rewinds"] += 1
        self._counts["rewinds"] += 1
        self._counts["tokens_erased"] += n - target
        self._counts["injections"] += bool(op.inject_ids)
        op = replace(
            op,
            kind=CacheOpKind.POP_AND_INJECT,
            frame_id=frame.frame_id,
            target_gen_len=target,
            ban_token_id=ban,
        )
        detected_at = n if cycle is None else cycle.detected_at
        return self._event(op, drift=drift, onset=onset, detected_at=detected_at, ban_token_id=ban, **details)

    def _recover(self, reason, onset, *, cycle=None, cue_reason=None):
        p, st = self.profile, self._phase
        cfg = p.stack
        st.clean_progress_toks = 0
        if (
            reason in _SOFT_LOOPS
            and p.soft_nudge_first_when_penalized
            and self.base_presence_penalty >= 1.0
            and not st.nudge_used_in_burst
            and not self._budget_due()
        ):
            st.nudge_left = p.soft_nudge_steps
            st.nudge_used_in_burst = True
            self._counts["soft_nudges"] += 1
            self._record_event("SOFT_NUDGE", reason, self._det.last_drift, onset=onset)
            self._reset_detectors()
            return _NONE
        st.nudge_left = 0
        if cfg.progress_gated_rewinds:
            n = len(self.history)
            if n - self.last_rewind_frontier >= cfg.min_forward_progress_toks:
                self.zero_progress_rewinds = 0
            else:
                self.zero_progress_rewinds += 1
            self.last_rewind_frontier = max(self.last_rewind_frontier, n)
        strikes = (
            self.burst_strikes
            if cfg.progress_gated_rewinds or cfg.strike_decay_clean_toks > 0
            else self.rewinds_used
        )
        total_exhausted = cfg.max_total_rewinds > 0 and self.rewinds_used >= cfg.max_total_rewinds
        force_exit = (
            reason == "post_solution_doubt"
            or self._budget_due()
            or strikes >= cfg.max_rewinds
            or total_exhausted
            or cfg.progress_gated_rewinds
            and self.zero_progress_rewinds >= cfg.max_zero_progress_rewinds
        )
        frame = (
            self._clean_frame(onset, force_exit=force_exit, cycle_entry=cycle is not None)
            if cfg.enabled else None
        )
        if force_exit or not (cfg.enabled or cfg.append_only_fallback):
            return self._force(reason, frame=frame, onset=onset)
        cue_reason = reason if cue_reason is None else cue_reason
        ids = self._wisdom_ids(cue_reason)
        if not ids:
            ids = self.alphabet.inject_ids[cue_reason]
            if frame is not None and st.in_think and cycle is None and cfg.compressed_failure_breadcrumb:
                ids = self._failure_breadcrumb(frame.gen_len, ids)
        op = CacheOp(CacheOpKind.INJECT, inject_ids=ids, reason=reason)
        if cycle is not None:
            op = replace(op, contrastive_ids=cycle.repel_token_ids,
                         contrastive_strength=cfg.contrastive_bias_strength)
            self._cycle_burst = _CycleBurst(
                self._counts["sampled_tokens"], op.contrastive_ids,
                op.contrastive_strength, cfg.post_rewind_temp_delta,
            )
        if frame is not None:
            return self._rewind(frame, op, onset, cycle=cycle)
        self.rewinds_used += 1
        st.burst_strikes += 1
        self._counts["append_only_injections"] += 1
        self._counts["injections"] += 1
        return self._event(op, onset=onset)

    def _answer_loop(self, detector, onset):
        st = self._phase
        if st.post_think_recoveries >= self.profile.post_think_max_recoveries:
            return self._end_answer("post_think_loop", detector=detector, onset=onset)
        st.post_think_recoveries += 1
        st.post_think_boost = True
        self._counts["post_think_recoveries"] += 1
        op = CacheOp(
            CacheOpKind.INJECT,
            inject_ids=self.alphabet.inject_ids["post_think_recovery"],
            reason="post_think_recovery",
        )
        n = len(self.history)
        eligible = [
            f for f in reversed(self.frames) if f.phase.after_think and 32 <= n - f.gen_len <= 1024
        ]
        if eligible:
            frame = next((f for f in eligible if f.gen_len < onset), eligible[0])
            return self._rewind(frame, op, onset, detector=detector)
        self._counts["injections"] += 1
        return self._event(op, detector=detector, onset=onset)

    def _end_answer(self, reason, **details):
        self._post_exit_sent = True
        self._counts["force_exits"] += 1
        eos = self.alphabet.eos_id
        return self._event(
            CacheOp(CacheOpKind.FORCE_EXIT, inject_ids=() if eos is None else (eos,), reason=reason),
            **details,
        )

    def _observe_drift(self, state_drift):
        self._det.current_len = len(self.history)
        return self._det.observe_state_drift(
            *state_drift, in_think=self.in_think, think_toks=self.think_toks
        )

    def _observe_router(self, router_drift):
        self._det.current_len = len(self.history)
        return self._det.observe_router_drift(
            *router_drift, in_think=self.in_think, think_toks=self.think_toks
        )

    def notify_terminal(self, tok_id: int, *, state_drift=None, router_drift=None) -> AutomatonAction:
        """Record a sampled stop without interpreting its contents."""
        if self.alphabet is None:
            return self.step(tok_id, state_drift=state_drift, router_drift=router_drift)
        if self._dry is not None:
            self._observe_adaptive_draw(tok_id)
        self._counts["sampled_tokens"] += 1
        self._pending = _NONE
        self._append(tok_id)
        self._advance(tok_id, observe=False)
        if state_drift is not None:
            self._observe_drift(state_drift)
        if router_drift is not None:
            self._observe_router(router_drift)
        return _NO_ACTION

    def step(
        self,
        tok_id: int,
        *,
        entropy: float | None = None,
        margin: float | None = None,
        state_drift: tuple[float, float] | None = None,
        router_drift: tuple[float, float] | None = None,
        fork_score: float | None = None,
    ) -> AutomatonAction:
        if self._stock:
            self.history.append(tok_id)
            if self.alphabet is not None:
                self._advance(tok_id, observe=False)
            else:
                self._counts["sampled_tokens"] += 1
            if state_drift is not None:
                self._observe_drift(state_drift)
            if router_drift is not None:
                self._observe_router(router_drift)
            return _NO_ACTION
        # Count actual sampled decisions constrained by indentation, including token zero.
        st, cap = self._phase, self._active_indent_cap()
        channel_marker = tok_id in self._channel_markers
        if self._dry is not None:
            self._observe_adaptive_draw(tok_id)
        if cap is not None and (st.at_bol or self.alphabet._internal_overflow):
            self._counts["indent_masks"] += 1
        self._counts["sampled_tokens"] += 1
        self._pending = _NONE
        st.ban_next = ()
        if st.temp_left:
            st.temp_left -= 1
        nudged = st.nudge_left > 0
        if nudged:
            st.nudge_left -= 1
        if st.contrastive_left > 0:
            st.contrastive_left -= 1
        cycle = self._append(tok_id)
        if self._belief is not None and entropy is not None and not math.isfinite(entropy):
            entropy = None
        self._det.observe_entropy(entropy)
        self.last_fork_score = fork_score
        was_code = st.in_code_block
        hit = self._advance(tok_id, observe=True)
        st = self._phase
        guard_final = st.after_think and self.profile.post_think_guard and not self._post_exit_sent
        op = _NONE
        other = None
        if (st.in_think or guard_final) and not channel_marker:
            other = self._det.token(
                self.history,
                self._hashes,
                self._content,
                not (was_code or st.in_code_block or st.line_had_code),
                self._undo if self._cursors else None,
            )
            hit = other if other and other[0] == "exact_periodic" else hit or other
        if state_drift is not None:
            gdn_hit = self._observe_drift(state_drift)
            if st.in_think:
                hit = hit or gdn_hit
        if router_drift is not None:
            router_hit = self._observe_router(router_drift)
            if st.in_think:
                hit = hit or router_hit
        if self._belief is not None and st.in_think and not channel_marker and not self._exit_sent:
            revisits = self._graph.total_revisits if self._graph is not None else 0
            signal = self._belief.observe(entropy, margin, st.think_toks, revisits)
            cue = self._belief_action(tok_id, signal)
            if cue is not _NONE:
                return self._action(cue)
        if self.profile.timed_budget.enabled:
            if self._budget_due():
                return self._action(self._budget())
            if not channel_marker and tok_id != self.alphabet.final_channel_id:
                cue = self._timed_cue(tok_id)
                if cue is not _NONE:
                    return self._action(cue)
        if guard_final and other:
            return self._action(self._answer_loop(*other))
        if st.in_think:
            if cycle is not None:
                return self._action(
                    self._recover("state_graph_cycle", cycle.cycle_entry_pos, cycle=cycle)
                )
            if hit:
                return self._action(self._recover(*hit))
            if self.profile.stack.progress_gated_rewinds and st.nudge_left == 0 and not channel_marker:
                self.max_clean_gen_len = max(self.max_clean_gen_len, len(self.history))
            decay = self.profile.stack.strike_decay_clean_toks
            if decay > 0 and not nudged and not channel_marker:
                st.clean_progress_toks += 1
                if st.clean_progress_toks >= decay:
                    st.clean_progress_toks = 0
                    st.nudge_used_in_burst = False
                    st.burst_strikes = max(0, st.burst_strikes - 1)
            op = self._budget()
            if op is _NONE:
                # The initial anchor still needs a clean line boundary. Later
                # forks can occur in the middle of a substantive reasoning step.
                cfg = self.profile.stack
                if tok_id in self.alphabet.has_newline or (
                    cfg.fork_checkpointing and self.frames and not channel_marker
                    and len(self.history) - self.frames[-1].gen_len >= min(
                        cfg.min_fork_interval_toks, cfg.checkpoint_interval_toks
                    )
                ):
                    op = self._push()
        elif (st.after_think and self.profile.post_think_max_recoveries > 0
              and (channel_marker or tok_id in self.alphabet.has_newline)):
            op = self._push(channel_entry=channel_marker)
        soft_cap = self.profile.post_think_soft_cap
        if (
            guard_final
            and soft_cap is not None
            and not st.in_code_block
            and not st.line_had_code
            and st.final_toks > soft_cap
            and len(st.pivots) >= 3
            and st.pivots[-1] == len(self.history)
            and st.pivots[-3] > len(self.history) - self.profile.pivot_guard.window_tokens
        ):
            op = self._end_answer("post_think_spillover")
        return self._action(op)

    def notify_injected(self, inject_ids: Sequence[int]) -> AutomatonAction:
        op = self._pending
        self._pending = _NONE
        cycle = None
        for token in inject_ids:
            hit = self._append(token)
            if cycle is None:
                cycle = hit
            elif token in self._channel_markers:
                cycle = None
            self._advance(token, observe=False)
        self._counts["injected_tokens"] += len(inject_ids)
        # Recovery starts a new evidence window, even for an empty breadcrumb on
        # a pure POP. The retained text still supplies the DFA phase and indent.
        if len(inject_ids) or op.kind in (
            CacheOpKind.POP_AND_INJECT,
            CacheOpKind.INJECT,
        ):
            self._reset_detectors()
            self._phase.pivots.clear()
            self._phase.cooldown_until = 0
            self._phase.line_parts = []
            self._phase.line_start = len(self.history)
        if op.kind == CacheOpKind.POP_AND_INJECT and not op.force_exit and self.frames:
            self.frames[-1] = replace(self.frames[-1], branch_start=len(self.history))
        if (
            self._phase.after_think
            and self.profile.post_think_max_recoveries > 0
            and self.alphabet.think_close_id in inject_ids
        ):
            return self._action(self._push(channel_entry=True))
        if cycle is not None and self.in_think and not self._budget_due():
            return self._action(self._recover("state_graph_cycle", cycle.cycle_entry_pos, cycle=cycle))
        if self._belief is not None and self.in_think and not self._exit_sent and len(inject_ids):
            cue = self._belief_action(inject_ids[-1], self._belief.check_deadline(self.think_toks))
            if cue is not _NONE:
                return self._action(cue)
        return self._action(self._budget())

    def save_cursor(self):
        # The large occurrence indices use an undo journal only during speculative
        # bursts. Saving a cursor never copies the generated prefix or those tables.
        oldest = min(
            (c.journal_offset for c in self._cursors), default=self._undo_base + len(self._undo)
        )
        del self._undo[: oldest - self._undo_base]
        self._undo_base = oldest
        self._serial += 1
        st = self._phase.snapshot(copy_line=False)
        cur = _Cursor(
            self._undo_base + len(self._undo),
            self._serial,
            len(self.history),
            self.history,
            self._hashes,
            self._content,
            st,
            len(st.line_parts),
            self._det,
            self._det.small_snapshot(),
            self.frames.copy(),
            self.rewinds_used,
            self.max_clean_gen_len,
            self.last_rewind_frontier,
            self.zero_progress_rewinds,
            self.last_fork_score,
            self._pending,
            self._exit_sent,
            self._post_exit_sent,
            self._counts.copy(),
            self._triggers.copy(),
            self._events.copy(),
            self._graph,
            self._graph.save_cursor() if self._graph is not None else None,
            self._belief,
            self._belief.save_cursor() if self._belief is not None else None,
            self.tree_fork,
            self._tree_branch,
            self._cycle_burst,
            self._dry.snapshot() if self._dry is not None else None,
            (self._wisdom_strikes.copy(), self._wisdom_modes.copy())
            if self.profile.wisdom.enabled else None,
        )
        self._cursors.add(cur)
        return cur

    def rollback_cursor(self, cursor):
        if cursor not in self._cursors:
            raise ValueError("Cursor belongs to another row or to a discarded branch.")
        offset = cursor.journal_offset - self._undo_base
        for window, evicted in reversed(self._undo[offset:]):
            window.undo_add(evicted)
        del self._undo[offset:]
        for mark in list(self._cursors):
            if mark.serial >= cursor.serial:
                self._cursors.discard(mark)
        n = cursor.gen_len
        self.history, self._hashes, self._content = cursor.history, cursor.hashes, cursor.content
        del self.history[n:]
        del self._hashes[n + 1 :]
        del self._content[n + 1 :]
        self._phase = cursor.phase
        del self._phase.line_parts[cursor.line_len :]
        self._det = cursor.detectors
        self._det.restore_small(cursor.detector_state)
        if self._dry is not None:
            self._dry.restore(cursor.dry_snapshot)
        if cursor.wisdom_snapshot is not None:
            self._wisdom_strikes, self._wisdom_modes = cursor.wisdom_snapshot
        self.frames, self.rewinds_used = cursor.frames, cursor.rewinds_used
        self.max_clean_gen_len = cursor.max_clean_gen_len
        self.last_rewind_frontier = cursor.last_rewind_frontier
        self.zero_progress_rewinds = cursor.zero_progress_rewinds
        self.last_fork_score = cursor.last_fork_score
        self._pending, self._exit_sent = cursor.pending, cursor.exit_sent
        self._post_exit_sent = cursor.post_exit_sent
        self._counts, self._triggers, self._events = cursor.counts, cursor.triggers, cursor.events
        self._graph, self.tree_fork = cursor.graph, cursor.tree_fork
        if self._graph is not None:
            self._graph.rollback_cursor(cursor.graph_cursor)
        self._belief = cursor.belief
        if self._belief is not None:
            self._belief.rollback_cursor(cursor.belief_cursor)
        self._tree_branch, self._cycle_burst = cursor.tree_branch, cursor.cycle_burst
        return self._action(self._pending)

    def _wisdom_stats(self):
        if not self.profile.wisdom.enabled:
            return {}
        return {
            "wisdom_injections": self._counts["wisdom_injections"],
            "wisdom_strike2_injections": self._counts["wisdom_strike2_injections"],
            "wisdom_modes": dict(self._wisdom_modes),
        }

    def stats(self):
        """Row interventions on consumed draws, including the zero baseline."""
        return {
            "dry_steps": self._counts["dry_steps"],
            "dry_tokens_penalized": self._counts["dry_tokens_penalized"],
            "drift_escape_steps": self._counts["drift_escape_steps"],
            "max_drift_stagnation": float(self._counts["max_drift_stagnation"]),
            **self._wisdom_stats(),
        }

    def telemetry(self):
        keys = (
            "sampled_tokens",
            "pushes",
            "rewinds",
            "injections",
            "append_only_injections",
            "injected_tokens",
            "tokens_erased",
            "exit_rewinds",
            "force_exits",
            "indent_masks",
            "max_indent",
            "pivots",
            "pivot_cooldowns",
            "soft_nudges",
            "post_think_recoveries",
            "contrastive_rewinds",
            "fork_pushes",
        )
        triggers = dict(self._triggers)
        return {
            **{k: self._counts[k] for k in keys},
            "profile": self.profile.name,
            "generated_tokens": len(self.history),
            "rewinds_used": self.rewinds_used,
            "gdn_drift": self._det.drift_summary(),
            "router_drift": self._det.router_drift_summary(),
            "triggers": triggers,
            "events": self._events.copy(),
            **(self.stats() if self._dry is not None else self._wisdom_stats()),
            **({"state_graph": self._graph.telemetry()} if self._graph is not None else {}),
            **({"belief_monitor": self._belief.telemetry()} if self._belief is not None else {}),
        }

    summary = telemetry
