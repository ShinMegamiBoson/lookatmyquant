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
    adaptive_recall: bool = False
    micro_span: int = 32
    replay_budget: int = 3072
    qk_pq: bool = False
    qk_keep_head_fraction: float = 0.40
    qk_min_active_heads: int = 8
    qk_rank: int | None = None
    qk_pq_subspaces: int = 8
    qk_pq_centroids: int = 256
    qk_page_tokens: int = 256
    qk_top_page_fraction: float = 0.20
    qk_min_pages: int = 32
    qk_storage_tier: str = "host"
    query_novelty_tokens: int = 0
    qk_super_page_factor: int = 16
    qk_max_routed_pages: int = 512
    residual_storage_tier: str = "gpu"
    exact_fit: bool = False
    exact_readout: bool = False
    structured_repair: bool = False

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
        for name in ("adaptive_recall", "exact_fit", "exact_readout", "structured_repair"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        # Inactive defaults must not constrain legacy custom spans or readout windows.
        if (
            type(self.micro_span) is not int
            or self.micro_span <= 0
            or (
                (self.adaptive_recall or self.micro_span != BoundedKVConfig.micro_span)
                and self.span_size % self.micro_span
            )
        ):
            raise ValueError("micro_span must be a positive integer dividing span_size")
        if (
            type(self.replay_budget) is not int
            or self.replay_budget <= 0
            or (
                (self.adaptive_recall or self.replay_budget != BoundedKVConfig.replay_budget)
                and self.replay_budget > self.readout_window
            )
        ):
            raise ValueError("replay_budget must be a positive integer no larger than readout_window")
        if type(self.qk_pq) is not bool or (self.qk_pq and not self.qk_bits):
            raise ValueError("qk_pq must be a boolean and requires positive qk_bits when enabled")
        for name in ("qk_keep_head_fraction", "qk_top_page_fraction"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        for name in (
            "qk_min_active_heads",
            "qk_rank",
            "qk_pq_subspaces",
            "qk_pq_centroids",
            "qk_page_tokens",
            "qk_super_page_factor",
            "qk_max_routed_pages",
        ):
            value = getattr(self, name)
            if name == "qk_rank" and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.qk_pq_centroids > 256:
            raise ValueError("qk_pq_centroids must fit in a byte (at most 256 centroids)")
        if self.adaptive_recall and self.qk_page_tokens % self.micro_span:
            raise ValueError("qk_page_tokens must be a multiple of micro_span for adaptive recall")
        for name in ("qk_min_pages", "query_novelty_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("qk_storage_tier", "residual_storage_tier"):
            tier = getattr(self, name)
            if not isinstance(tier, str) or tier not in ("host", "gpu"):
                raise ValueError(f"{name} must be 'host' or 'gpu'")

    @property
    def recent_window(self) -> int:
        return self.window + (self.gist if self.base == "stream" else 0)

    @property
    def exact_recall_threshold(self) -> int:
        return self.anchor + self.recent_window


LARGE_READOUT = 8192
LARGE_REPLAY = 6144
XL_READOUT = 16384
XL_REPLAY = 12288


_MODES = {
    cfg.mode: cfg
    for cfg in (
        BoundedKVConfig(),
        BoundedKVConfig("bounded_emeans", "emeans"),
        BoundedKVConfig("bounded_stream", "stream"),
        BoundedKVConfig("bounded_recall", enable_recall=True),
        BoundedKVConfig("bounded_recall_multihop", enable_recall=True, hops=(6, 2, 2)),
        BoundedKVConfig("bounded_recall_qk", enable_recall=True, qk_bits=1, diverse_blocks=True, adaptive_recall=True),
        BoundedKVConfig("bounded_recall_qk2", enable_recall=True, qk_bits=2, diverse_blocks=True, adaptive_recall=True),
        BoundedKVConfig(
            "bounded_recall_qk_8k",
            enable_recall=True,
            qk_bits=1,
            diverse_blocks=True,
            adaptive_recall=True,
            readout_window=LARGE_READOUT,
            replay_budget=LARGE_REPLAY,
        ),
        BoundedKVConfig(
            "bounded_recall_qk2_8k",
            enable_recall=True,
            qk_bits=2,
            diverse_blocks=True,
            adaptive_recall=True,
            readout_window=LARGE_READOUT,
            replay_budget=LARGE_REPLAY,
        ),
        BoundedKVConfig("bounded_recall_diverse", enable_recall=True, diverse_blocks=True),
        BoundedKVConfig(
            "bounded_recall_pq",
            enable_recall=True,
            qk_bits=2,
            qk_pq=True,
            residual_storage_tier="host",
            diverse_blocks=True,
            adaptive_recall=True,
            query_novelty_tokens=96,
        ),
        BoundedKVConfig(
            "bounded_recall_pq_8k",
            enable_recall=True,
            qk_bits=2,
            qk_pq=True,
            residual_storage_tier="host",
            diverse_blocks=True,
            adaptive_recall=True,
            readout_window=LARGE_READOUT,
            replay_budget=LARGE_REPLAY,
            query_novelty_tokens=96,
        ),
        BoundedKVConfig(
            "bounded_recall_pq_16k",
            enable_recall=True,
            qk_bits=2,
            qk_pq=True,
            residual_storage_tier="host",
            diverse_blocks=True,
            adaptive_recall=True,
            readout_window=XL_READOUT,
            replay_budget=XL_REPLAY,
            query_novelty_tokens=96,
            exact_fit=True,
            exact_readout=True,
            structured_repair=True,
        ),
    )
}
BOUNDED_HELP = (
    "Qwen3.5 and Gemma 4 support " + ", ".join(_MODES) + ". "
    "The _pq and _pq_8k modes use a compact product-quantized archive. "
    "All _8k modes double the adaptive readout window to 8,192 tokens. "
    "bounded_recall_pq_16k (adaptive_bf16 or adaptive_bf16_16k) uses the native cache when the prompt and "
    "reply fit in 16,384 tokens. Longer turns stream matches from a product-quantized archive in host memory "
    "into an unpruned 16,384-token key and value cache. "
)


def parse_bounded_kv_config(spec: str | None) -> BoundedKVConfig | None:
    key = (spec or "").strip().lower().replace("-", "_")
    if key.startswith("recall"):
        key = "bounded_" + key
    if key in ("adaptive_bf16", "adaptive_bf16_16k"):
        key = "bounded_recall_pq_16k"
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


def merge_intervals(intervals, gap=0):
    merged = []
    for lo, hi in sorted(intervals):
        if lo >= hi:
            continue
        if merged and lo <= merged[-1][1] + gap:
            start, end = merged[-1]
            merged[-1] = start, max(end, hi)
        else:
            merged.append((lo, hi))
    return merged


def control_ids(tokenizer):
    """Include registered controls even when a wrapper omits them from all_special_ids."""
    ids = set()
    for tok in (tokenizer, getattr(tokenizer, "_tokenizer", None)):
        ids.update(getattr(tok, "all_special_ids", ()) or ())
        added = getattr(tok, "added_tokens_decoder", {}) or {}
        ids.update(i for i, token in added.items() if getattr(token, "special", False))
    return ids


@dataclass(frozen=True)
class TurnHeaders:
    """Token sequences that identify a speaker and their plain-text replacements."""

    user_open: tuple
    assistant_open: tuple
    tags: tuple
    controls: frozenset
    separator: tuple
    legacy: dict
    preamble: tuple = ()

    @classmethod
    def probe(cls, tokenizer):
        special, separator, legacy = set(), (), {}

        def fallback():
            return cls((), (), (), frozenset(special), separator, legacy)

        try:
            special = control_ids(tokenizer)
            inner = getattr(tokenizer, "_tokenizer", None)
            tok = inner if callable(getattr(inner, "apply_chat_template", None)) else tokenizer
            other = tokenizer if tok is inner else inner
            encoder = getattr(tok, "encode", None) or getattr(other, "encode", None)
            if not callable(encoder):
                return fallback()

            def encode(text):
                return list(encoder(text, add_special_tokens=False))

            separator = tuple(encode("\n"))
            if not callable(getattr(tok, "apply_chat_template", None)):
                return fallback()
            messages = [{"role": "user", "content": "A"}, {"role": "assistant", "content": "B"}]
            out = tok.apply_chat_template(
                messages, enable_thinking=True, add_generation_prompt=False, tokenize=True, return_dict=False
            )
            result = out["input_ids"] if isinstance(out, dict) else getattr(out, "input_ids", out)
            ids = np.asarray(result).reshape(-1).tolist()

            def locate(probe, start):
                if not probe:
                    raise ValueError("Empty role probe")
                return next(i for i in range(start, len(ids)) if ids[i : i + len(probe)] == probe)

            a, b = encode("A"), encode("B")
            i = locate(a, 0)
            j = locate(b, i + len(a))
            first, middle, last = ids[:i], ids[i + len(a) : j], ids[j + len(b) :]
            template = set(first + middle + last)
            # Some templates include added tokens for an empty thinking channel.
            special.update(template.intersection(getattr(tok, "added_tokens_decoder", {}) or {}))
            newline = list(separator)
            replacements = {s: newline for s in template & special}
            opening = [s for s in first if s in special and s != getattr(tok, "bos_token_id", None)]
            reply = [s for s in middle if s in special and s not in last]
            if opening and reply and opening[-1] not in middle:
                for token, role in zip((opening[-1], reply[-1]), ("user", "assistant"), strict=True):
                    replacements[token] = encode(f"\n[{role}]\n")
            if any(s in special for tokens in replacements.values() for s in tokens):
                return fallback()
            legacy = replacements
            user = first[1:] if first and first[0] == getattr(tok, "bos_token_id", None) else first
            # Ignore template preambles before the final shared opening delimiter.
            shared = next(
                (
                    p
                    for p in reversed(range(len(user)))
                    if user[p] in special and user[p] in middle and user[p] not in last
                ),
                None,
            )
            if shared is not None:
                user = user[shared:]
            if not user or user[0] not in special:
                return fallback()
            cut = next((p for p, token in enumerate(middle) if token == user[0]), None)
            if cut is None:
                cut = next((p for p, token in enumerate(middle) if token in special and token not in last), None)
            if cut is None:
                return fallback()
            reply = middle[cut:]
            # Empty thought channels following the speaker are optional.
            end = next((p for p, token in enumerate(reply[1:], 1) if token in special), len(reply))
            tags = tuple(tuple(encode(f"\n[{role}]\n")) for role in ("user", "assistant"))
            if user == reply[:end] or any(not tag or special.intersection(tag) for tag in (*tags, separator)):
                return fallback()
            preamble = tuple(first[: len(first) - len(user)])
            return cls(tuple(user), tuple(reply[:end]), tags, frozenset(special), separator, legacy, preamble)
        except Exception:  # noqa: BLE001 - template engines can raise tokenizer-specific errors.
            return fallback()


def derive_role_replacements(tokenizer):
    return TurnHeaders.probe(tokenizer).legacy


def format_replay_intervals(cold_ids, intervals, separator_ids, *, special_ids=(), role_replacements=None) -> list[int]:
    """Join chronological fragments, optionally spelling out the original speaker."""
    sep = list(separator_ids)
    special = set(special_ids)
    replay = []
    if role_replacements is not None:
        special.update(role_replacements)
        for lo, hi in merge_intervals(intervals):
            if replay:
                replay.extend(sep)
            for token in map(int, cold_ids[lo:hi]):
                if token in special:
                    replay.extend(role_replacements.get(token, sep))
                else:
                    replay.append(token)
        return replay

    def append(piece):
        if special and sep:
            while piece[: len(sep)] == sep:
                del piece[: len(sep)]
            while piece[-len(sep) :] == sep:
                del piece[-len(sep) :]
        if piece:
            if replay:
                replay.extend(sep)
            replay.extend(piece)

    for lo, hi in merge_intervals(intervals):
        piece = []
        for token in map(int, cold_ids[lo:hi]):
            if token in special:
                append(piece)
                piece = []
            else:
                piece.append(token)
        append(piece)
    return replay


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
