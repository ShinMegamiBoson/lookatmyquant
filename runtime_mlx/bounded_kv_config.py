"""Framework-independent settings and token boundaries for bounded attention."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class BoundedKVConfig:
    mode: str = "bounded"
    base: str = "auto"
    enable_recall: bool = False
    hops: tuple[int, ...] = (10,)
    seeds: int = 2
    anchor: int = 64
    gist: int = 512
    window: int = 512
    bridge: int = 256
    span: int = 512
    readout_window: int = 4096
    span_size: int = 256
    bits: int = 128
    tau: float = 2.5
    ridge: float = 0.01
    calibration_tokens: int = 1024
    stale_after: int = 8
    prefill_chunk: int = 512
    query_tail_tokens: int = 128

    def __post_init__(self):
        if self.base not in ("auto", "stream", "emeans"):
            raise ValueError("Unknown bounded attention base")
        if self.anchor < 0 or self.gist < 0 or (self.base != "stream" and not self.gist):
            raise ValueError("Invalid anchor or centroid capacity")
        if (
            self.bits % 8
            or not self.hops
            or min(
                self.bits,
                self.span_size,
                self.bridge,
                self.window,
                self.span,
                self.calibration_tokens,
                self.readout_window,
                self.prefill_chunk,
                self.seeds,
                self.query_tail_tokens,
                *self.hops,
            )
            <= 0
        ):
            raise ValueError("Expected positive capacities and a whole number of bytes per code")

    @property
    def recent_window(self) -> int:
        return self.window + (self.gist if self.base == "stream" else 0)

    @property
    def exact_recall_threshold(self) -> int:
        return self.anchor + self.recent_window


_MODES = {
    cfg.mode: cfg
    for cfg in (
        BoundedKVConfig(),
        BoundedKVConfig("bounded_emeans", "emeans"),
        BoundedKVConfig("bounded_stream", "stream"),
        BoundedKVConfig("bounded_recall", enable_recall=True),
        BoundedKVConfig("bounded_recall_multihop", enable_recall=True, hops=(6, 2, 2)),
    )
}
BOUNDED_HELP = "Qwen3.5 and Gemma 4 support " + ", ".join(_MODES) + ". "


def parse_bounded_kv_config(spec: str | None) -> BoundedKVConfig | None:
    key = (spec or "").strip().lower().replace("-", "_")
    if key in ("recall", "recall_multihop"):
        key = "bounded_" + key
    return _MODES.get(key)


def is_bounded_kv_mode(spec: str | None) -> bool:
    return parse_bounded_kv_config(spec) is not None


def resolve_base_kind(cfg: BoundedKVConfig, *, num_kv_heads: int, use_k_eq_v: bool = False) -> str:
    if cfg.base == "auto":
        return "stream" if num_kv_heads <= 1 or use_k_eq_v else "emeans"
    return cfg.base


@lru_cache(maxsize=8)
def double_hadamard_basis_np(d_in: int, d_out: int = 128, seed: int = 42) -> np.ndarray:
    """First columns of two signed, normalized Walsh-Hadamard rotations."""
    width = 1 << (max(d_in, d_out) - 1).bit_length()
    # MT19937 low bits reproduce the seeded CPU integer draws on both backends.
    signs = np.random.RandomState(seed).randint(2, size=(2, width)).astype(np.float32) * 2 - 1
    basis = np.eye(d_out, width, dtype=np.float32)
    for sign in signs[::-1]:
        step = 1
        while step < width:
            pairs = basis.reshape(-1, 2, step)
            left, right = pairs[:, 0].copy(), pairs[:, 1]
            pairs[:, 0] = left + right
            pairs[:, 1] = left - right
            step *= 2
        basis *= sign / np.float32(width**0.5)
    return basis[:, :d_in].T.copy()


def recall_user_end(prompt_ids: list[int], tokenizer) -> int:
    """Index of the trailing turn boundary, or the full length for raw text."""
    tokenizer = getattr(tokenizer, "_tokenizer", tokenizer)
    convert = getattr(tokenizer, "token_to_id", None) or getattr(tokenizer, "convert_tokens_to_ids", None)
    markers = ("<|im_end|>", "<turn|>", "<end_of_turn>")
    decode = getattr(tokenizer, "decode", None)
    ends = set()
    if convert is not None:
        for marker in markers:
            try:
                token = convert(marker)
            except KeyError:
                continue
            if isinstance(token, int) and token >= 0 and token != getattr(tokenizer, "unk_token_id", None):
                ends.add(token)
    end = len(prompt_ids)
    for i in range(end - 1, max(-1, end - 25), -1):
        if prompt_ids[i] in ends or (not ends and decode and decode([prompt_ids[i]]) in markers):
            return i
    return end


def split_prompt_for_recall(
    prompt_ids: list[int], tokenizer, *, explicit_query_start: int | None = None, tail_tokens: int = 128
) -> tuple[list[int], list[int], list[int]]:
    end = recall_user_end(prompt_ids, tokenizer)
    if (
        explicit_query_start is not None
        and 0 < explicit_query_start < end
        and end - explicit_query_start <= max(512, 4 * tail_tokens)
    ):
        return prompt_ids[:explicit_query_start], prompt_ids[explicit_query_start:end], prompt_ids[end:]
    cut = min(end, max(1, end - tail_tokens))
    decode = getattr(getattr(tokenizer, "_tokenizer", tokenizer), "decode", None)
    if decode is not None:
        for i in range(end - 8, max(1, end - 256) - 1, -1):
            text = decode([prompt_ids[i - 1]])
            if "\n\n" in text or (i > 1 and text.startswith("\n") and decode([prompt_ids[i - 2]]).endswith("\n")):
                cut = i
                break
    return prompt_ids[:cut], prompt_ids[cut:end], prompt_ids[end:]


def format_replay_tokens(
    cold_ids: np.ndarray, span_size: int, selected_spans: Sequence[int], newline_ids: Sequence[int], margin: int = 24
) -> list[int]:
    """Keep context across span boundaries and replay each token at most once."""
    if margin < 0:
        raise ValueError("Replay margin must be nonnegative")
    intervals = []
    for span in sorted(selected_spans):
        start = max(0, span * span_size - margin)
        end = min(len(cold_ids), (span + 1) * span_size + margin)
        if intervals and start <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], end)
        elif start < end:
            intervals.append((start, end))
    replay = []
    for start, end in intervals:
        replay.extend(cold_ids[start:end].tolist())
        replay.extend(newline_ids)
    return replay
