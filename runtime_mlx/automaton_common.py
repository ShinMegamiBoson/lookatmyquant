"""Host-side decoding policy shared by the MLX and Torch token adapters."""

from contextvars import ContextVar
from functools import lru_cache

from .decode_automata import (
    RowAutomaton,
    compile_alphabet,
    compute_edt_temperature,
    resolve_automaton_profile,
)
from .decode_automata.transducer import clamp_injection

# Only the current sampled forward publishes its expert IDs. Independent requests
# can use the same model, including models that own files or compiled functions.
mlx_router_assignments = ContextVar("mlx_router_assignments", default=None)


def active_profile(name, model_family):
    if not model_family:
        raise ValueError("An active automaton profile requires a supported model family")
    profile = resolve_automaton_profile(name, model_family=model_family)
    if profile is None or profile.name == "stock":
        raise ValueError("Transactional generation requires an active automaton profile")
    return profile


def qwen_family(model_type):
    if model_type in ("qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"):
        return "qwen35"
    return model_type


def sampling_temperature(base, action, entropy, clip):
    """Compute on the device, using untempered top-k entropy when requested."""
    d = action.sampling
    if d is None:
        return max(0.05, base + action.temp_delta)
    return compute_edt_temperature(base, entropy, d, clip=clip)


_cached_alphabet = lru_cache(maxsize=4)(compile_alphabet)


def runtime_alphabet(tokenizer, profile, *, tools_enabled=False):
    """Reuse the vocabulary scan across generations with the same tokenizer."""
    if tokenizer is None:
        raise ValueError("An active automaton profile requires a tokenizer")
    try:
        hash(tokenizer)
    except TypeError:
        return compile_alphabet(tokenizer, profile, tools_enabled=tools_enabled)
    return _cached_alphabet(tokenizer, profile, tools_enabled=tools_enabled)


_MASK64 = (1 << 64) - 1


def splitmix64_uniform(seed: int, step: int) -> float:
    """The high 53 bits of SplitMix64(seed + (step + 1) * gamma), in [0, 1): the row's reproducible sampling stream."""
    x = (seed + (step + 1) * 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return ((x ^ (x >> 31)) >> 11) * 2.0**-53


def _prompt_phase(ids, alphabet, thinking, text_id):
    """Use only the last turn. A formatted prompt overrides the caller's fallback."""
    for i in range(len(ids) - 1, -1, -1):
        token = ids[i]
        if token in alphabet.think_open_ids or token == alphabet.think_close_id:
            return ids
        if token == text_id:
            # Inkling names its final content channel explicitly. Preserve text
            # after that marker so the controller also sees its indentation.
            if alphabet.think_close_id is not None:
                return [*ids[:i], alphabet.think_close_id, *ids[i + 1:]]
            return ids
        if token in alphabet.turn_starts:
            break
    marker = alphabet.think_open_id if thinking else alphabet.think_close_id
    return [*ids, marker] if thinking is not None and marker is not None else ids


class RuntimeRowAutomaton(RowAutomaton):
    """Use the core's native channel transitions for explicit thinking limits too."""

    def __init__(self, profile, alphabet, max_tokens, penalty, prompt_ids, *, thinking=None, think_cap=None):
        self.think_cap = think_cap
        prompt = _prompt_phase(prompt_ids, alphabet, thinking, alphabet.final_channel_id)
        super().__init__(profile, alphabet, max_tokens, penalty, prompt)

    def retain_checkpoints(self, bank):
        live = {frame.frame_id for frame in self.frames}
        bank.keep(live)

    def publishable_length(self, finished):
        if finished:
            return len(self.history)
        return self.frames[0].gen_len if self.frames else len(self.history)

    def injection(self, op, stops):
        """Bound a cue by the remaining budget and stop at its first terminal token."""
        room = self.max_new_tokens - len(self.history)
        ids = clamp_injection(op, room, self.alphabet, self.profile, stop_ids=stops)
        for i, token in enumerate(ids):
            if token in stops:
                return ids[:i + 1], True
        return ids, op.stops_after_injection(ids, stops, room)

    def _budget(self):
        if (self.in_think and not self._exit_sent and len(self.history) < self.max_new_tokens
                and self.think_cap is not None and self.think_toks >= self.think_cap):
            return self._force("max_thinking_tokens")
        return super()._budget()
