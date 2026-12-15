"""Single-row Torch adapter for the shared decoding automaton (CPU or CUDA)."""

from __future__ import annotations

import copy
import math
import secrets
from collections import OrderedDict, deque
from dataclasses import dataclass

import torch

from runtime_mlx.automaton_common import (
    RuntimeRowAutomaton,
    active_profile,
    runtime_alphabet,
    sampling_temperature,
    splitmix64_uniform,
)
from runtime_mlx.decode_automata import CacheOpKind, RouterDriftTap


def _host_copy(tensor):
    return tensor.detach().to(device="cpu", copy=True)


class _CausalCache:
    """Transactional view of a Transformers Qwen dynamic cache."""

    def __init__(self):
        self.kwargs = {}

    def update(self, output):
        key = "cache" if hasattr(output, "cache") else "past_key_values"
        self.cache = getattr(output, key)
        self.kwargs = {key: self.cache}

    @property
    def gdn_rec(self):
        result = {}
        for i, layer in enumerate(self.cache.layers):
            states = getattr(layer, "recurrent_states", None)
            if isinstance(states, dict):
                states = states.get(0)
            if states is not None:
                result[i] = states
        return result

    def clone_state(self):
        # Dynamic attention appends along the time axis. Only convolution and
        # recurrent states are overwritten, so the prompt KV never needs copying.
        layers = []
        for layer in self.cache.layers:
            if hasattr(layer, "recurrent_states"):
                layers.append((copy.deepcopy(layer.conv_states), copy.deepcopy(layer.recurrent_states)))
            else:
                layers.append(layer.get_seq_length())
        return layers

    def restore_state(self, saved):
        for layer, state in zip(self.cache.layers, saved, strict=True):
            if isinstance(state, int):
                delta = layer.get_seq_length() - state
                if delta < 0:
                    raise RuntimeError("Cannot rewind beyond the current attention prefix")
                if delta:
                    layer.crop(-delta)
            else:
                layer.conv_states, layer.recurrent_states = copy.deepcopy(state)


def _k2v1_snapshot(slot):
    slot.finish_prefetch()
    return (slot.kv_len, slot.n_lru_used, slot._tick,
            slot.lru_pos_np.copy(), slot.lru_tick_np.copy())


def _restore_k2v1(slot, state):
    # The host Q8 prefix is append-only. Recreate the exact resident rows
    # and eviction order from the saved slot-to-position map.
    slot.finish_prefetch()
    length, used, tick, positions, ticks = state
    if not length:
        # A phase-specific shadow pass may have allocated no KV yet.
        slot.reset()
        slot._tick = tick
        return
    torch.cuda.current_stream(slot.device).synchronize()
    slot.kv_len, slot.n_lru_used, slot._tick = length, used, tick
    slot.lru_pos_np[:] = positions
    slot.lru_tick_np[:] = ticks
    slot.pos_to_lru_np.fill(-1)
    occupied = (positions >= 0).nonzero()[0]
    slot.pos_to_lru_np[positions[occupied]] = occupied
    slot.lru_pos_gpu.copy_(torch.from_numpy(positions))
    slot.pos_to_lru_gpu.copy_(torch.from_numpy(slot.pos_to_lru_np))
    cells = torch.from_numpy(occupied).to(slot.device)
    rows = torch.from_numpy(positions[occupied]).long()
    for gpu, host in ((slot.lru_kv, slot.host_q8_kv), (slot.lru_sc, slot.host_q8_sc)):
        gpu.index_copy_(0, cells, host.index_select(0, rows).to(slot.device))


def _inkling_snapshot(cache):
    length = cache.seq_len
    buffers = [(buf, _host_copy(buf)) for slot in cache.conv_state for buf in slot]
    tiered = []
    for i, slot in enumerate(cache.canonical_slot):
        if i != slot:
            continue
        if cache.slot_ring[i]:
            # Sliding slots are fp16. Only physical cells preceding the
            # checkpoint can be overwritten and subsequently read again.
            buf = cache.kv[i]
            live = buf[:, :, :min(length, buf.shape[2])]
            buffers.append((live, _host_copy(live)))
        slot_cache = cache.k2v1_slots[i]
        if slot_cache is not None:
            tiered.append((slot_cache, _k2v1_snapshot(slot_cache)))
    return length, buffers, tiered


@dataclass
class _Frame:
    gen_len: int
    logits: torch.Tensor
    state: object


class _CUDAHybridCheckpointBank:
    """Frames share the live append-only KV prefix. restore returns saved next-token logits."""

    def __init__(self):
        self.frames = {}
        self.saves = self.restores = 0

    def save(self, frame_id, cache, gen_len, logits):
        if hasattr(cache, "clone_state"):
            state = cache.clone_state()
        elif hasattr(cache, "conv_state"):
            state = _inkling_snapshot(cache)
        else:
            # Small alternative caches may expose the public prompt-cache protocol.
            state = copy.deepcopy(cache.snapshot_cpu())
        self.frames[frame_id] = _Frame(gen_len, logits.detach().clone(), state)
        self.saves += 1

    def restore(self, frame_id, cache):
        frame = self.frames[frame_id]
        if hasattr(cache, "clone_state"):
            cache.restore_state(frame.state)
        elif hasattr(cache, "conv_state"):
            length, buffers, tiered = frame.state
            for dest, saved in buffers:
                dest.copy_(saved)
            for slot, state in tiered:
                _restore_k2v1(slot, state)
            cache.seq_len = length
            cache.pos.fill_(length)
        else:
            cache.restore_from_snapshot(frame.state)
        self.restores += 1
        return frame

    def keep(self, ids):
        for key in self.frames.keys() - ids:
            del self.frames[key]


class _CUDAGDNDriftTap:
    """Lag-two and minimum cycle cosine distance across the last four GDN layers."""

    def __init__(self, stride=32):
        self.stride = stride
        self.ring = deque(maxlen=8)
        self.last_step = None

    def reset(self):
        self.ring.clear()
        self.last_step = None

    def observe(self, cache, step):
        if not self.stride or step <= 0 or step % self.stride or step == self.last_step:
            return None
        states = getattr(cache, "gdn_rec", None)
        if not states:
            return None
        if self.last_step is not None and step != self.last_step + self.stride:
            self.reset()
        parts = []
        for key in sorted(states)[-4:]:
            state = states[key]
            sampled = state[..., ::max(1, (state.size(-2) + 31) // 32), :]
            parts.append(sampled.mean(-1, dtype=torch.float32).flatten())
        vector = torch.cat(parts)
        norm = vector.norm()
        zero = norm == 0
        unit = vector / norm.masked_fill(zero, 1)
        drift = (math.nan, math.nan)
        if len(self.ring) >= 2:
            past, zeros = zip(*list(self.ring)[:-1])
            distances = (1 - torch.stack(past).mv(unit)).clamp(0, 2)
            distances.masked_fill_(zero & torch.stack(zeros), 0)
            drift = tuple(torch.stack((distances[-1], distances.min())).tolist())
        self.ring.append((unit, zero))
        self.last_step = step
        return drift


class _CUDARouterDriftTap(RouterDriftTap):
    """Capture dispatched experts on one live cache for the duration of a due forward."""

    def feed(self, cache, token, step, forward):
        if not self.due(step):
            return forward(token), None
        cache.automaton_routes = routes = {}
        try:
            logits = forward(token)
        finally:
            del cache.automaton_routes
        if not routes:
            return logits, None
        # All visits dispatch the same top-k; a single host transfer per tap.
        values = torch.stack([ids.reshape(-1) for ids in routes.values()]).tolist()
        return logits, self.observe(step, dict(zip(routes, values)))


class _CUDAActionSampler:
    def __init__(self, temperature, top_p, top_k, seed, presence_penalty):
        self.temperature, self.top_p, self.top_k = temperature, top_p, top_k
        self.seed = secrets.randbits(64) if seed is None else int(seed)
        self.penalty = presence_penalty
        self.patches = OrderedDict()
        self.last_patch = (None, None)

    def device_patch(self, edits, device):
        # A row's logits stay on the same device throughout the request.
        if self.last_patch[0] is edits:
            return self.last_patch[1]
        patch = self.patches.get(edits)
        if patch is None:
            merged = {}
            for token, delta in edits:
                merged[token] = merged.get(token, 0.) + delta
            patch = (torch.tensor(list(merged), dtype=torch.long, device=device),
                     torch.tensor(list(merged.values()), dtype=torch.float32, device=device))
            self.patches[edits] = patch
            if len(self.patches) > 64:
                self.patches.popitem(last=False)
        else:
            self.patches.move_to_end(edits)
        self.last_patch = edits, patch
        return patch

    def draw(self, logits, action, step, seen, blocked):
        scores = logits.reshape(-1).to(dtype=torch.float32, copy=True)
        if action.logit_patches:
            ids, deltas = self.device_patch(action.logit_patches, scores.device)
            scores.index_add_(0, ids, deltas)
        if blocked is not None:
            scores.index_fill_(0, blocked, -math.inf)
        penalty = action.presence_penalty_override
        if penalty is None:
            penalty = self.penalty
        if penalty:
            scores.add_(seen, alpha=-penalty)
        if self.temperature <= 0 and action.temp_delta <= 0:
            best, token = scores.max(0)
            token = int(token.masked_fill(~best.isfinite(), -1))
            if token < 0:
                raise ValueError("No finite logits remain after applying the decoding controls")
            return token, 0.
        # Stable ties and a counter-based draw reproduce the v5 sampling
        # stream at each surviving history length, including after a rewind.
        values, ids = scores.sort(descending=True, stable=True)
        if self.top_k > 0:
            ids, values = ids[:self.top_k], values[:self.top_k]
        directive = action.sampling
        raw_entropy = None
        if directive and directive.edt_enabled:
            raw = values.softmax(0)
            raw_entropy = -(raw * raw.clamp_min(1e-12).log()).sum()
        probs = (values / sampling_temperature(self.temperature, action, raw_entropy, torch.clamp)).softmax(0)
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum()
        if self.top_p < 1:
            drop = probs.cumsum(0)[:-1] >= self.top_p
            probs[1:].masked_fill_(drop, 0)
        if directive and directive.min_p:
            probs.masked_fill_(probs < probs[0] * directive.min_p, 0)
        cdf = probs.cumsum(0)
        pick = torch.searchsorted(cdf, cdf[-1].double() * splitmix64_uniform(self.seed, step), right=True)
        token = ids[pick.clamp_max(len(ids) - 1)]
        token, entropy = torch.stack((token.double(), entropy.double())).tolist()
        if not math.isfinite(entropy):
            raise ValueError("No valid sampling distribution remains after applying the decoding controls")
        return int(token), entropy


class _CUDAAutomatonController:
    """Drive one causal stream. feed(token) advances cache by one and returns next-token logits."""

    def __init__(self, profile, tokenizer, prompt_ids, max_tokens, *, model_family,
                 temperature=0., top_p=1., top_k=0, seed=None, presence_penalty=0.,
                 alphabet=None, thinking=None, tools_enabled=False):
        profile = active_profile(profile, model_family)
        if alphabet is None:
            alphabet = runtime_alphabet(tokenizer, profile, tools_enabled=tools_enabled)
        self.row = RuntimeRowAutomaton(profile, alphabet, max_tokens, presence_penalty, prompt_ids, thinking=thinking)
        self.bank = _CUDAHybridCheckpointBank()
        self.sampler = _CUDAActionSampler(temperature, top_p, top_k, seed, presence_penalty)
        self.gdn = _CUDAGDNDriftTap(profile.loop_detector.gdn_tap_stride)
        stride = profile.loop_detector.router_tap_stride
        self.router = _CUDARouterDriftTap(stride) if stride else None
        self.published = 0
        self.forward_steps = 0

    def telemetry(self):
        return dict(self.row.telemetry(), checkpoint_saves=self.bank.saves,
                    checkpoint_restores=self.bank.restores, forward_steps=self.forward_steps)

    def stream(self, cache, logits, feed, *, stop_ids=None, blocked=()):
        row = self.row
        stops = set(stop_ids or ())
        if stop_ids is None and row.alphabet.eos_id is not None:
            stops.add(row.alphabet.eos_id)
        blocked = tuple(blocked)
        blocked_ids = torch.tensor(blocked, dtype=torch.long, device=logits.device) if blocked else None
        seen = torch.zeros(logits.numel(), dtype=torch.bool, device=logits.device)
        action = row.initial_action()
        finished = False
        while True:
            op = action.cache_op
            if op.kind == CacheOpKind.POP_AND_INJECT:
                frame = self.bank.restore(op.frame_id, cache)
                if frame.gen_len != op.target_gen_len or op.target_gen_len != len(row.history):
                    raise RuntimeError("Cache and automaton checkpoint lengths disagree")
                logits = frame.logits
                seen.zero_()
                if row.history:
                    seen[torch.tensor(row.history, device=seen.device)] = True
                self.gdn.reset()
                if self.router:
                    self.router.reset()
            room = row.max_new_tokens - len(row.history)
            if op.kind == CacheOpKind.PUSH and room > 0:
                self.bank.save(op.frame_id, cache, len(row.history), logits)
            if op.kind not in (CacheOpKind.NONE, CacheOpKind.PUSH):
                ids, finished = row.injection(op, stops)
            else:
                ids = None
            if ids is not None:
                for token in ids:
                    if token in blocked:
                        raise ValueError("A required automaton injection contains a blocked token")
                    logits = feed(token)
                    self.forward_steps += 1
                    seen[token] = True
                action = row.notify_injected(ids)
                if not finished:
                    continue

            row.retain_checkpoints(self.bank)
            finished = finished or len(row.history) >= row.max_new_tokens
            end = row.publishable_length(finished)
            if end < self.published:
                raise RuntimeError("Automaton attempted to rewind published tokens")
            if end > self.published:
                chunk = row.history[self.published:end]
                self.published = end
                yield chunk
            if finished:
                return

            step = len(row.history) + 1
            token, entropy = self.sampler.draw(logits, action, step - 1, seen, blocked_ids)
            router_drift = None
            if self.router is None:
                logits = feed(token)
            else:
                logits, router_drift = self.router.feed(cache, token, step, feed)
            self.forward_steps += 1
            seen[token] = True
            drift = self.gdn.observe(cache, step)
            if token in stops:
                action = row.notify_terminal(token, state_drift=drift, router_drift=router_drift)
                finished = True
            else:
                action = row.step(token, entropy=entropy, state_drift=drift, router_drift=router_drift)

def stream_causal_automaton(target, ids, controller, *, stops, blocked, prefill_chunk, stats):
    """Use the loaded causal LM and its regular dynamic cache for every forward."""
    cache = _CausalCache()

    def forward(tokens):
        with torch.no_grad():
            inputs = torch.tensor([tokens], dtype=torch.long, device=target.device)
            result = target(input_ids=inputs, use_cache=True, logits_to_keep=1, **cache.kwargs)
            cache.update(result)
            return result.logits[0, -1]

    chunk = prefill_chunk if prefill_chunk and prefill_chunk > 0 else len(ids)
    for start in range(0, len(ids), chunk):
        logits = forward(ids[start:start + chunk])
    groups = controller.stream(cache, logits, lambda token: forward([token]), stop_ids=stops, blocked=blocked)
    try:
        for group in groups:
            yield from group
    finally:
        groups.close()
        stats["automaton"] = controller.telemetry()
