"""Framework-independent settings and token boundaries for bounded attention."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

LEVELS_2BIT = (-1.5104, -0.4528, 0.4528, 1.5104)
THRESHOLD_2BIT = (LEVELS_2BIT[2] + LEVELS_2BIT[3]) / 2
RHT_C1 = math.sqrt(2.0 / math.pi)
RHT_C2 = 0.882518
_DEPTHS = {"all": lambda m: 0, "upper_half": lambda m: m // 2, "top_quarter": lambda m: 3 * m // 4}


class _DefaultBlockSize(int):
    """Distinguish an implicit block size when replacing legacy custom span sizes."""


_DEFAULT_BLOCK_SIZE = _DefaultBlockSize(4096)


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
    qk_bits: int = 0
    qk_depth: str = "all"
    diverse_blocks: bool = False
    block_size: int = _DEFAULT_BLOCK_SIZE
    block_centroids: int = 8
    sink_skip: int = 4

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
        if type(self.qk_bits) is not int or self.qk_bits not in (0, 1, 2):
            raise ValueError("qk_bits must be 0, 1 or 2")
        if not isinstance(self.qk_depth, str) or self.qk_depth not in _DEPTHS:
            raise ValueError(f"qk_depth must be one of {tuple(_DEPTHS)}")
        if isinstance(self.block_size, _DefaultBlockSize):
            size = max(1, _DEFAULT_BLOCK_SIZE // self.span_size) * self.span_size
            object.__setattr__(self, "block_size", _DefaultBlockSize(size))
        elif type(self.block_size) is not int or self.block_size <= 0 or self.block_size % self.span_size:
            raise ValueError("block_size must be a positive multiple of span_size")
        if type(self.block_centroids) is not int or self.block_centroids < 1:
            raise ValueError("block_centroids must be a positive integer")
        if type(self.sink_skip) is not int or self.sink_skip < 0:
            raise ValueError("sink_skip must be a nonnegative integer")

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
        BoundedKVConfig("bounded_recall_qk", enable_recall=True, qk_bits=1, diverse_blocks=True),
        BoundedKVConfig("bounded_recall_qk2", enable_recall=True, qk_bits=2, diverse_blocks=True),
        BoundedKVConfig("bounded_recall_diverse", enable_recall=True, diverse_blocks=True),
    )
}
BOUNDED_HELP = "Qwen3.5 and Gemma 4 support " + ", ".join(_MODES) + ". "


def parse_bounded_kv_config(spec: str | None) -> BoundedKVConfig | None:
    key = (spec or "").strip().lower().replace("-", "_")
    if key.startswith("recall"):
        key = "bounded_" + key
    return _MODES.get(key)


def is_bounded_kv_mode(spec: str | None) -> bool:
    return parse_bounded_kv_config(spec) is not None


def resolve_base_kind(cfg: BoundedKVConfig, *, num_kv_heads: int, use_k_eq_v: bool = False) -> str:
    if cfg.base == "auto":
        return "stream" if num_kv_heads <= 1 or use_k_eq_v else "emeans"
    return cfg.base


@lru_cache(maxsize=64)
def orthogonal_rotation_np(d: int, seed: int) -> np.ndarray:
    """Haar rotation with the QR sign ambiguity resolved identically on both devices."""
    q, r = np.linalg.qr(np.random.RandomState(seed).normal(size=(d, d)))
    q *= np.where(np.diag(r) >= 0, 1.0, -1.0)
    return q.astype(np.float32)


def depth_layer_groups(owners: Sequence[int], depth: str) -> dict[int, list[int]]:
    m = len(owners)
    start = _DEPTHS[depth](m)
    groups = {}
    for i in range(start, m):
        groups.setdefault(owners[i], []).append(i)
    return groups


def interleave_rankings(*rankings: Sequence[int], limit: int) -> list[int]:
    """Each ranking contributes its next unseen item on every turn."""
    orders = [iter(items) for items in rankings]
    chosen = {}
    while orders and len(chosen) < limit:
        active = []
        for order in orders:
            for item in order:
                if item not in chosen:
                    chosen[int(item)] = None
                    active.append(order)
                    break
            if len(chosen) == limit:
                break
        orders = active
    return list(chosen)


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


def split_prompt_for_top_query(
    prompt_ids: Sequence[int], tokenizer, *, anchor_end: int
) -> tuple[list[int], list[int], list[int]]:
    ids = list(prompt_ids)
    end = recall_user_end(ids, tokenizer)
    if type(anchor_end) is not int or not 0 < anchor_end < end:
        raise ValueError("anchor_end must leave both an opening question and a document before the turn ends")
    return ids[:anchor_end], ids[anchor_end:end], ids[end:]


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
