"""Pure-stdlib helpers for Inkling-2-Mini output-head codecs and DynBeam tree topologies.

Kept free of `mlx` / `torch` imports so both Apple Silicon MLX and Linux CUDA runtimes can
share the exact same Latin codec mask and DynBeam topology definitions.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

CODEC_NAMES: tuple[str, ...] = ("full", "latin")


def resolve_codec(codec: str | None) -> str:
    """Validate and normalize an Inkling output-head codec name (`"full"` or `"latin"`)."""
    if codec is None:
        return "full"
    c = str(codec).strip().lower()
    if c not in CODEC_NAMES:
        raise ValueError(f"Unknown codec {codec!r}; expected one of {CODEC_NAMES}")
    return c


def build_latin_codec_mask(tokenizer: Any, order_ids: Sequence[int]) -> list[bool]:
    """Return `list[bool]` aligned to `order_ids`: `True` = keep token under `--codec latin`.

    Drops CJK, Cyrillic, Arabic, Devanagari, Thai, Hangul, Hebrew, Greek, emoji, and other
    non-Latin scripts (~40.8% of Inkling's 200,058-token output head) while keeping 100% of:
      - All special / control / chat / thinking / tool tokens (`id >= 200000` or `all_special_ids`)
      - All ASCII, Latin-1, Latin Extended-A/B (`ord(ch) < 0x0370`)
      - Common typography, punctuation, math operators, arrows, box-drawing, and symbols (`0x2000..0x2BFF`).
    """
    special_ids: set[int] = set()
    for tid in getattr(tokenizer, "all_special_ids", ()) or ():
        if isinstance(tid, int):
            special_ids.add(tid)
    decode_fn = getattr(tokenizer, "decode", None)
    conv_fn = getattr(tokenizer, "convert_ids_to_tokens", None)
    raw_toks = conv_fn(list(order_ids)) if callable(conv_fn) else None

    mask: list[bool] = []
    for i, tid_raw in enumerate(order_ids):
        tid = int(tid_raw)
        if tid >= 200000 or tid in special_ids:
            mask.append(True)
            continue
        piece: str | None = None
        if callable(decode_fn):
            try:
                piece = decode_fn([tid], skip_special_tokens=False)
            except Exception:
                piece = None
        if piece is None and raw_toks is not None:
            rt = raw_toks[i]
            piece = rt.decode("utf-8", errors="replace") if isinstance(rt, bytes) else (rt or "")
        if not piece:
            mask.append(True)
            continue
        ok = True
        for ch in piece:
            cp = ord(ch)
            if cp < 0x0370 or (0x2000 <= cp <= 0x2BFF):
                continue
            ok = False
            break
        mask.append(ok)
    return mask


# Adaptive DynBeam tree topologies (`6..16` nodes, depth `<= 7`, matching DSpark `block_size = 8`).
DYNBEAM_TOPOLOGIES: dict[str, tuple[int, ...]] = {
    "dyn6": (-1, 0, 1, 2, 0, 4),
    "dyn8_bal": (-1, 0, 1, 2, 3, 0, 5, 1),
    "dyn8_deep": (-1, 0, 1, 2, 3, 4, 5, 0),
    "dyn8_lin": (-1, 0, 1, 2, 3, 4, 5, 6),
    "dyn12": (-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 1, 2),
    "dyn16": (-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 1, 11, 2, 3, 0),
}


def choose_dynbeam_topology(ema_p1: float, max_T: int = 16) -> str:
    """Pick a zero-bubble `DynBeam` tree (`6..16` nodes) strictly from the running step-1 confidence EMA."""
    p = float(ema_p1)
    cap = int(max_T)
    if p < 0.56:
        return "dyn6"
    if p < 0.70:
        return "dyn8_bal"
    if p < 0.80:
        return "dyn8_deep"
    if p < 0.88 or cap < 12:
        return "dyn12" if cap >= 12 else "dyn8_lin"
    return "dyn16" if cap >= 16 else "dyn12"
