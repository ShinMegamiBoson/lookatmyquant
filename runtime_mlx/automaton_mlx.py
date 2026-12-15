"""Transactional, single-row MLX decoding with the shared token automaton."""

from __future__ import annotations

import math
import secrets
import time
from collections import defaultdict, deque
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from .automaton_common import (
    RuntimeRowAutomaton,
    active_profile,
    mlx_router_assignments,
    runtime_alphabet,
    sampling_temperature,
    splitmix64_uniform,
)
from .decode_automata import CacheOpKind
from .decode_automata.router import RouterDriftTap


def _copy_state(value):
    """Take independent handles even for arrays that the model updates via slice assignment."""
    if isinstance(value, mx.array):
        return mx.array(value)
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: _copy_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_state(item) for item in value)
    if hasattr(value, "clone"):
        return value.clone()
    return value


def _fields(cache, names):
    return {key: _copy_state(getattr(cache, key)) for key in names if hasattr(cache, key)}


def _restore_fields(cache, fields):
    for key, value in fields.items():
        setattr(cache, key, _copy_state(value))


def _disk_positions(slot):
    slot.finish_prefetch()
    return _fields(slot, ("disk_len", "lru_pos_np", "lru_tick_np", "pos_to_lru_np", "n_lru_used", "_tick"))


def _restore_disk_positions(slot, fields):
    from .inkling.k2v1_disk import _pread_positions

    slot.cancel_pending()
    _restore_fields(slot, fields)
    resident = np.flatnonzero(slot.lru_pos_np >= 0)
    if resident.size:
        keys, scales = _pread_positions(slot._fd, slot.lru_pos_np[resident])
        slot.lru_kv_np[:, :, resident, :] = keys
        slot.lru_sc_np[:, :, resident, :] = scales
    slot._dirty = True


def _snapshot(cache):
    if isinstance(cache, (list, tuple)):
        return [_snapshot(layer) for layer in cache]
    if hasattr(cache, "clone_state"):
        # The packed model owns the raw index ring and recurrent-state layout.
        return _copy_state(cache.clone_state())
    if hasattr(cache, "conv_states"):
        fields = _fields(cache, (
            "seq_len", "keys", "values", "kv_len", "kv_start", "conv_states", "l18_state",
        ))
        sliding = {i: (_copy_state(cache.kv_f16[i]), cache.kv_cap[i])
                   for i, active in enumerate(getattr(cache, "kv_is_sliding", ())) if active}
        # Disk KV appends past the checkpoint. Rebuild the saved RAM residency from
        # that immutable prefix only on rewind, without copying files on every push.
        disks = {i: _disk_positions(slot) for i, slot in enumerate(getattr(cache, "kv_disk_lru", ()))
                 if slot is not None}
        return fields, sliding, disks
    if hasattr(cache, "caches"):
        return _snapshot(cache.caches)
    if isinstance(getattr(cache, "cache", None), list):
        return _fields(cache, ("cache", "lengths", "left_padding"))
    if hasattr(cache, "offset") and hasattr(cache, "trim"):
        if hasattr(cache, "max_size") or hasattr(cache, "start_position") or type(cache).__name__ == "ConcatenateKVCache":
            return _fields(cache, ("keys", "values", "_idx", "offset", "start_position"))
        return int(cache.offset)
    raise TypeError(f"Unsupported MLX checkpoint cache {type(cache).__name__}")


def _restore(cache, saved):
    if isinstance(cache, (list, tuple)):
        for layer, state in zip(cache, saved, strict=True):
            _restore(layer, state)
    elif hasattr(cache, "restore_state"):
        cache.restore_state(_copy_state(saved))
    elif hasattr(cache, "conv_states"):
        fields, sliding, disks = saved
        _restore_fields(cache, fields)
        for i, (buf, cap) in sliding.items():
            cache.kv_f16[i], cache.kv_cap[i] = _copy_state(buf), cap
        for i, slot in enumerate(getattr(cache, "kv_disk_lru", ())):
            if i in disks:
                _restore_disk_positions(slot, disks[i])
            elif slot is not None:
                slot.close()
                cache.kv_disk_lru[i] = None
    elif hasattr(cache, "caches"):
        _restore(cache.caches, saved)
    elif isinstance(saved, int):
        delta = int(cache.offset) - saved
        if delta < 0:
            raise RuntimeError("Cannot restore an MLX KV checkpoint beyond the current prefix")
        if delta:
            cache.trim(delta)
        if cache.offset != saved:
            raise RuntimeError("MLX KV cache did not trim to its checkpoint")
    else:
        _restore_fields(cache, saved)


@dataclass
class _Frame:
    gen_len: int
    logits: mx.array
    layers: object


class _MLXHybridCheckpointBank:
    """Save prediction and live cache after prompt + generated[:gen_len]."""

    def __init__(self):
        self.frames: dict[int, _Frame] = {}
        self.saves = self.restores = 0

    def save(self, frame_id, cache, gen_len, logits):
        self.frames[frame_id] = _Frame(gen_len, mx.array(logits), _snapshot(cache))
        self.saves += 1

    def restore(self, frame_id, cache):
        frame = self.frames[frame_id]
        _restore(cache, frame.layers)
        self.restores += 1
        return frame

    def keep(self, frame_ids):
        for frame_id in self.frames.keys() - frame_ids:
            del self.frames[frame_id]


class _MLXGDNDriftTap:
    """Compare normalized summaries of the last four recurrent layers at two to eight strides."""

    def __init__(self, stride=32):
        if stride <= 0:
            raise ValueError("A recurrent-state tap needs a positive stride")
        self.stride = stride
        self.ring = deque(maxlen=8)
        self.last_step = None

    def reset(self):
        self.ring.clear()
        self.last_step = None

    def observe(self, cache, step):
        if step <= 0 or step % self.stride or self.last_step == step:
            return None
        recurrent = getattr(cache, "gdn_rec", None)
        if recurrent is not None:
            states = [recurrent[i] for i in sorted(recurrent)]
        else:
            states = [layer.cache[1] for layer in cache
                      if isinstance(getattr(layer, "cache", None), list) and len(layer.cache) >= 2]
        states = [state for state in states if state is not None]
        if not states:
            return None
        if self.last_step is not None and step != self.last_step + self.stride:
            self.reset()
        self.last_step = step
        # MLX stores [batch, head, value, key]. Sample at most 32 keys per head.
        parts = [s[..., ::max(1, (s.shape[-1] + 31) // 32)].astype(mx.float32).mean(axis=-2).reshape(-1)
                 for s in states[-4:]]
        vector = mx.concatenate(parts)
        norm = mx.linalg.norm(vector)
        zero = norm == 0
        unit = vector / mx.where(zero, 1, norm)
        drift = (math.nan, math.nan)
        if len(self.ring) >= 2:
            values = mx.stack([mx.where(zero & prev_zero, 0, mx.clip(1 - mx.sum(unit * prev), 0, 2))
                               for prev, prev_zero in list(self.ring)[:-1]])
            drift = tuple(mx.stack([values[-1], values.min()]).tolist())
        mx.eval(unit, zero)
        self.ring.append((unit, zero))
        return drift


class _MLXRouterDriftTap(RouterDriftTap):
    """Read the expert IDs that the packed router actually dispatched on this token."""

    def feed(self, model, forward, cache, token, phase, step):
        selected = defaultdict(list)
        context = mlx_router_assignments.set(selected)
        try:
            logits = forward(model, cache, [token], phase)
        finally:
            mlx_router_assignments.reset(context)
        if selected:
            # Repeated Inkling visits to the same layer have distinct routing decisions.
            assignments = {
                (layer, visit): mx.array(ids).reshape(-1).astype(mx.int32)
                for layer, visits in selected.items()
                for visit, ids in enumerate(visits)
            }
            mx.eval(*assignments.values())
        else:
            read = getattr(model, "router_assignments", None)
            assignments = read() if read is not None else {}
        return logits, self.observe(step, assignments)


class _Sampler:
    """One row's draws: the CUDA decoder's order of operations and random stream."""

    def __init__(self, temperature, top_p, top_k, presence_penalty, seed):
        if not math.isfinite(temperature) or temperature < 0 or not 0 <= top_p <= 1 or top_k < -1:
            raise ValueError(
                "temperature must be nonnegative, top_p in [0, 1], top_k -1, zero or positive"
            )
        self.temperature, self.top_p, self.top_k = float(temperature), float(top_p), int(top_k)
        self.penalty, self.seed = float(presence_penalty), int(seed)
        self._seen = None  # 1.0 at every generated token, built when a penalty first applies
        self._seen_len = 0  # generated tokens already in it
        self._patch = ((), None, None)

    def forget(self):
        """The generated prefix changed (a rewind): rebuild the seen mask from it on the next penalized draw."""
        self._seen = None

    def _seen_mask(self, history, vocab):
        new = history if self._seen is None else history[self._seen_len :]
        if self._seen is None:
            self._seen = mx.zeros((vocab,), dtype=mx.float32)
        if new:
            self._seen[mx.array(sorted(set(new)), dtype=mx.int32)] = 1.0
        self._seen_len = len(history)
        return self._seen

    def _patch_arrays(self, patches):
        if self._patch[0] is not patches and self._patch[0] != patches:
            total = {}
            for token, delta in patches:  # a token named twice (a pivot bias and a ban) gets the sum
                total[token] = total.get(token, 0.0) + delta
            self._patch = (
                patches,
                mx.array(list(total), dtype=mx.int32),
                mx.array(list(total.values()), dtype=mx.float32),
            )
        return self._patch[1:]

    def draw(self, logits, action, history):
        """(token, entropy) as arrays not yet read. Entropy is the top-k distribution's, before top-p (nats)."""
        scores = logits.astype(mx.float32)
        penalty = (
            self.penalty
            if action.presence_penalty_override is None
            else action.presence_penalty_override
        )
        if penalty:
            scores = scores - self._seen_mask(history, scores.shape[-1]) * penalty
        if action.logit_patches:
            ids, deltas = self._patch_arrays(action.logit_patches)
            scores = mx.array(scores)  # the logits may sit in a checkpoint
            scores[ids] = scores[ids] + deltas
        heated = self.temperature > 0 or action.temp_delta > 0
        if not heated:
            return mx.argmax(scores), mx.zeros((), dtype=mx.float32)
        vocab = scores.shape[-1]
        width = min(vocab, self.top_k) if self.top_k > 0 else vocab
        # Stable descending order makes the lower token ID win an exact logit tie,
        # including a tie straddling the kth position. A bare argpartition can omit it.
        order = mx.argsort(-scores)
        ids = order[:width]
        values = scores[ids]
        directive = action.sampling
        raw_entropy = None
        if directive and directive.edt_enabled:
            raw = mx.softmax(values)
            raw_entropy = -(raw * mx.log(mx.maximum(raw, 1e-12))).sum()
        values = values / sampling_temperature(self.temperature, action, raw_entropy, mx.clip)
        probs = mx.exp(values - values[0])
        probs = probs / probs.sum()
        entropy = -(probs * mx.log(mx.maximum(probs, 1e-12))).sum()
        kept = width
        if self.top_p < 1 or (directive and directive.min_p):
            before = mx.concatenate([mx.zeros((1,), dtype=mx.float32), mx.cumsum(probs)[:-1]])
            keep = before < self.top_p if self.top_p < 1 else probs > 0
            if directive and directive.min_p:
                keep = keep & (probs >= probs[0] * directive.min_p)
            keep[0] = True
            probs, kept = mx.where(keep, probs, 0.0), keep.sum()
        cdf = mx.cumsum(probs)
        choice = mx.minimum(
            (cdf <= cdf[-1] * splitmix64_uniform(self.seed, len(history))).sum(), kept - 1
        )
        return ids[choice], entropy


def _make_cache(model):
    if hasattr(model, "make_cache"):
        return model.make_cache()
    from mlx_lm.models.cache import make_prompt_cache

    return make_prompt_cache(model)


def _feed(model, cache, tokens, in_think=False):
    return model(mx.array(tokens, dtype=mx.int32).reshape(1, -1), cache=cache)[0, -1]


def _prefill(model, cache, ids, chunk=2048, forward=_feed):
    if chunk == -1:
        chunk = 2048
    elif chunk is None or chunk == 0:
        chunk = len(ids)
    if chunk < 1:
        raise ValueError("prefill_chunk must be -1, 0, None, or a positive integer")
    for start in range(0, len(ids), chunk):
        logits = forward(model, cache, ids[start:start + chunk], False)
        mx.eval(logits)
    return logits


def stream_automaton(
    model, tokenizer, prompt_ids, *, profile, model_family, max_tokens=256, temp=0.0, top_p=1.0,
    top_k=0, presence_penalty=0.0, seed=None, eos_ids=(), prefill_chunk=-1, thinking=None,
    max_thinking_tokens=None, tools_enabled=False,
    stats_out=None, cache=None, forward=_feed, prefill=None,
    alphabet=None,
):
    """Yield irrevocable token groups. A terminal stop ID is included for token-level consumers.

    A backend forward(view, cache, ids, in_think) returns a single vocabulary logit vector.
    An optional prefill() returns (cache, logits) and can reuse the backend's prompt cache.
    """
    ids = list(map(int, prompt_ids))
    if not ids or max_tokens < 0:
        raise ValueError("Generation requires a nonempty prompt and a nonnegative max_tokens")
    if max_thinking_tokens is not None and max_thinking_tokens < 0:
        raise ValueError("max_thinking_tokens must be nonnegative")
    profile = active_profile(profile, model_family)
    model_family = model_family or profile.model_family
    if tokenizer is None:
        raise ValueError("An active automaton_profile requires a tokenizer")
    if alphabet is None:
        alphabet = runtime_alphabet(tokenizer, profile, tools_enabled=tools_enabled)
    row = RuntimeRowAutomaton(profile, alphabet, max_tokens, presence_penalty, ids, thinking=thinking,
                              think_cap=max_thinking_tokens)
    stops = set(eos_ids or ())
    tokenizer_stops = getattr(tokenizer, "eos_token_ids", ())
    stops.update([tokenizer_stops] if isinstance(tokenizer_stops, int) else tokenizer_stops or ())
    if alphabet.eos_id is not None:
        stops.add(alphabet.eos_id)
    sampler = _Sampler(temp, top_p, top_k, presence_penalty, secrets.randbits(64) if seed is None else seed)
    bank = _MLXHybridCheckpointBank()
    detector = profile.loop_detector
    gdn = (_MLXGDNDriftTap(detector.gdn_tap_stride)
           if model_family in ("qwen35", "qwen4") and detector.gdn_tap_stride else None)
    router = (_MLXRouterDriftTap(detector.router_tap_stride)
              if model_family in ("qwen4", "inkling", "inkling2") and detector.router_tap_stride else None)
    emitted = 0
    finish = None
    patched = 0
    t1 = None
    t0 = time.perf_counter()
    if stats_out is not None:
        stats_out.pop("stop_token_id", None)
    if max_tokens == 0:
        if stats_out is not None:
            telemetry = dict(row.telemetry(), checkpoint_saves=0, checkpoint_restores=0, patched_draws=0)
            stats_out.update(automaton=telemetry, prompt_tokens=len(ids), prompt_s=0.0, rounds_s=0.0,
                             finish_reason="length", generated_tokens=0, decode_tokens=0, mode="serial")
        return
    try:
        if prefill is not None:
            cache, logits = prefill()
        else:
            cache = _make_cache(model) if cache is None else cache
            logits = _prefill(model, cache, ids, prefill_chunk, forward)
        mx.eval(logits)
        t1 = time.perf_counter()
        action = row.initial_action()

        while finish is None:
            op = action.cache_op
            if op.kind == CacheOpKind.PUSH:
                bank.save(op.frame_id, cache, len(row.history), logits)
            elif op.kind != CacheOpKind.NONE:
                phase = row.in_think
                if op.kind == CacheOpKind.POP_AND_INJECT:
                    frame = bank.restore(op.frame_id, cache)
                    if frame.gen_len != op.target_gen_len or op.target_gen_len != len(row.history):
                        raise RuntimeError("Checkpoint and automaton disagree on the surviving prefix")
                    logits = frame.logits
                    sampler.forget()
                    if gdn:
                        gdn.reset()
                    if router:
                        router.reset()
                inject, terminal = row.injection(op, stops)
                for token in inject:
                    if token in (alphabet.think_open_id, alphabet.think_close_id):
                        phase = token == alphabet.think_open_id
                    logits = forward(model, cache, [token], phase)
                    mx.eval(logits)
                action = row.notify_injected(inject)
                if terminal:
                    finish = "stop"
                    if stats_out is not None and inject and inject[-1] in stops:
                        stats_out["stop_token_id"] = inject[-1]
                else:
                    continue

            row.retain_checkpoints(bank)
            n = len(row.history)
            if n >= max_tokens and finish is None:
                finish = "length"
            safe = row.publishable_length(finish)
            if safe < emitted:
                raise RuntimeError("The automaton attempted to retract a published token")
            if safe > emitted:
                group = row.history[emitted:safe]
                emitted = safe
                yield group
            if finish:
                break

            drawn, entropy = sampler.draw(logits, action, row.history)
            patched += bool(action.logit_patches)
            mx.async_eval(drawn, entropy)
            # Native mlx_lm can consume the device token before the host reads the draw.
            device_forward = forward is _feed and router is None
            if device_forward:
                logits = forward(model, cache, drawn)
                mx.async_eval(logits)
            token = int(drawn)
            step = n + 1
            tap_routes = router is not None and router.due(step)
            phase = row.in_think
            if token in (alphabet.think_open_id, alphabet.think_close_id):
                phase = token == alphabet.think_open_id
            router_drift = None
            if tap_routes:
                logits, router_drift = router.feed(model, forward, cache, token, phase, step)
                mx.async_eval(logits)
            elif not device_forward:
                logits = forward(model, cache, [token], phase)
                mx.async_eval(logits)
            state_drift = gdn.observe(cache, step) if gdn else None
            if token in stops:
                row.notify_terminal(token, state_drift=state_drift, router_drift=router_drift)
                finish = "stop"
                if stats_out is not None:
                    stats_out["stop_token_id"] = token
                group = row.history[emitted:]
                emitted = len(row.history)
                yield group
            else:
                action = row.step(token, entropy=float(entropy), state_drift=state_drift, router_drift=router_drift)
    finally:
        if stats_out is not None and t1 is not None:
            telemetry = row.telemetry()
            telemetry.update(checkpoint_saves=bank.saves, checkpoint_restores=bank.restores, patched_draws=patched)
            stats_out.update(automaton=telemetry, prompt_tokens=len(ids), prompt_s=t1 - t0,
                             rounds_s=time.perf_counter() - t1, generated_tokens=emitted,
                             decode_tokens=max(0, emitted - 1), finish_reason=finish, mode="serial")
            if max_thinking_tokens is not None:
                capped = any(e["reason"] == "max_thinking_tokens" for e in telemetry["events"])
                stats_out.update(thinking_capped=capped, thinking_tokens=row.think_toks)
        if hasattr(cache, "close"):
            cache.close()
