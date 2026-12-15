"""Compile tokenizer-dependent masks and breadcrumbs once, outside the decode loop."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .profiles import ModelAutomatonProfile, get_profile
from .wisdom import wisdom_cues


def _byte_alphabet():
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    missing = [b for b in range(256) if b not in visible]
    return {**{b: chr(b) for b in visible}, **{b: chr(256 + i) for i, b in enumerate(missing)}}


_BYTES = _byte_alphabet()
_TO_BYTES = {ord(ch): b for b, ch in _BYTES.items()}
PIVOT = re.compile(r"^(?:Wait|Hold\s+on|Actually|Hmm|Oops)\b")


def _byte_piece(piece):
    return piece.translate(_TO_BYTES).encode("latin1").decode("utf8", errors="replace")


def _pieces(vocab, piece):
    out = [""] * (max(vocab.values(), default=-1) + 1)
    for name, tid in vocab.items():
        out[tid] = piece(tid, name)
    return tuple(out)


def _object_decoder(tokenizer, vocab):
    decode = getattr(tokenizer, "decode", None)
    if decode is None or not vocab:
        return None
    # Test the duck-typed signature once, not once per vocabulary entry.
    example = next(iter(vocab.values()))
    for options in (
        {"skip_special_tokens": False, "clean_up_tokenization_spaces": False},
        {"skip_special_tokens": False},
        {},
    ):
        try:
            decode([example], **options)
        except TypeError:
            continue
        return lambda ids: decode(ids, **options)
    raise TypeError("The tokenizer must decode a list containing one token ID.")


def _object_pieces(tokenizer, vocab, decode):
    if decode is not None:
        return _pieces(vocab, lambda tid, name: decode([tid]))
    convert = getattr(tokenizer, "convert_ids_to_tokens", None)
    bytelevel = "Ġ" in vocab or "Ċ" in vocab

    def piece(tid, name):
        raw = convert(tid) if convert else name
        if bytelevel and raw and all(ord(c) in _TO_BYTES for c in raw):
            return _byte_piece(raw)
        return raw or ""

    return _pieces(vocab, piece)


@dataclass(frozen=True, eq=False)
class CompiledAlphabet:
    tok_text: tuple[str, ...]
    pure_space_len: dict[int, int]
    space_tokens_by_len: tuple[tuple[int, int], ...]  # (token ID, number of spaces)
    leading_space_len: dict[int, int]
    has_newline: frozenset[int]
    trailing_spaces_after_nl: dict[int, int]
    code_fence_ids: frozenset[int]
    pivot_starter_ids: frozenset[int]
    think_open_id: int | None
    think_close_id: int | None
    forbidden_in_think_ids: frozenset[int]
    inject_ids: dict[str, tuple[int, ...]]
    forced_think_exit_ids: tuple[int, ...]
    eos_id: int | None
    turn_starts: frozenset[int]
    whitespace_ids: frozenset[int]
    _leading: dict[int, tuple[int, ...]]
    _internal_overflow: tuple[int, ...]
    _tag_masks: dict[str, tuple[int, ...]]
    _patch_cache: dict = field(default_factory=dict, repr=False)
    _encoder: Callable | None = field(default=None, repr=False)
    _decoder: Callable | None = field(default=None, repr=False)
    special_ids: frozenset[int] = frozenset()
    final_channel_id: int | None = None
    think_open_ids: frozenset[int] = frozenset()

    def encode_text(self, text: str) -> tuple[int, ...]:
        if not text:
            return ()
        if self._encoder is None:
            raise ValueError("This alphabet has no text encoder")
        return self._encoder(text)

    def decode_text(self, ids) -> str:
        ids = [i for i in ids if 0 <= i < len(self.tok_text)]
        if self._decoder is not None:
            return self._decoder(ids)
        return "".join(self.tok_text[i] for i in ids)

    def patches(self, allowance, lockdown, tag_prefix, pivot_bias, *, indent_active=True):
        key = (allowance, lockdown, tag_prefix, pivot_bias, indent_active)
        if key not in self._patch_cache:
            ids = set(self._internal_overflow) if indent_active else set()
            if indent_active and allowance is not None:
                for width, group in self._leading.items():
                    if width > allowance:
                        ids.update(group)
            if lockdown:
                ids.update(self.forbidden_in_think_ids)
                ids.update(self._tag_masks.get(tag_prefix, ()))
            hard = tuple((tid, -float("inf")) for tid in sorted(ids))
            soft = (
                tuple((tid, pivot_bias) for tid in sorted(self.pivot_starter_ids - ids))
                if pivot_bias
                else ()
            )
            self._patch_cache[key] = hard + soft
        return self._patch_cache[key]


def compile_alphabet(
    tokenizer, profile: ModelAutomatonProfile | str, *, tools_enabled=False
) -> CompiledAlphabet:
    profile = get_profile(profile) if isinstance(profile, str) else profile
    if isinstance(tokenizer, (str, Path)):
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(tokenizer))
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else tokenizer.vocab
    decode = _object_decoder(tokenizer, vocab)
    pieces = _object_pieces(tokenizer, vocab, decode)
    special_ids = set(getattr(tokenizer, "all_special_ids", ()))
    if hasattr(tokenizer, "get_added_tokens_decoder"):
        special_ids.update(
            tid for tid, token in tokenizer.get_added_tokens_decoder().items() if token.special
        )

    if hasattr(tokenizer, "encode"):

        def encode(s):
            try:
                return tokenizer.encode(s, add_special_tokens=False)
            except TypeError:
                return tokenizer.encode(s)
    elif hasattr(tokenizer, "tokenize_segment"):

        def encode(s):
            return tokenizer.tokenize_segment(s, allow_special=True)
    else:
        # Piece-only tokenizers have no merge ranks. Match the longest available piece.
        by_piece = {piece: tid for tid, piece in enumerate(pieces) if piece}
        widths = sorted({len(s) for s in by_piece}, reverse=True)

        def encode(s):
            result = []
            pos = 0
            while pos < len(s):
                for width in widths:
                    if (
                        pos + width <= len(s)
                        and (tid := by_piece.get(s[pos : pos + width])) is not None
                    ):
                        result.append(tid)
                        pos += width
                        break
                else:
                    raise ValueError(f"No tokenizer piece at offset {pos}")
            return result

    tags = profile.forbidden_in_think_tags if profile.tag_lockdown and not tools_enabled else ()
    # A forbidden literal may be emitted via several ordinary vocabulary pieces.
    suffixes = defaultdict(list)
    for tag in tags:
        for i in range(1, len(tag)):
            suffixes[tag[i:]].append(tag[:i])
    longest_suffix = max(map(len, suffixes), default=0)
    suffix_first = {s[0] for s in suffixes}
    tag_masks, leading = defaultdict(list), defaultdict(list)
    pure, mixed, trailing = {}, {}, {}
    fences, pivots, newline, forbidden, overflow, white = set(), set(), set(), set(), [], set()
    for tid, s in enumerate(pieces):
        if not s:
            continue
        if s.isspace():
            white.add(tid)
        spaces = len(s) - len(s.lstrip(" "))
        if spaces:
            leading[spaces].append(tid)
            if spaces == len(s):
                pure[tid] = spaces
            elif spaces >= 4 and not s.isspace():
                mixed[tid] = spaces
        if "\n" in s:
            lines = s.split("\n")[1:]
            newline.add(tid)
            if not lines[-1].strip(" "):
                trailing[tid] = len(lines[-1])
            cap = profile.indent_cap_spaces
            if cap is not None and any(len(line) - len(line.lstrip(" ")) > cap for line in lines):
                overflow.append(tid)
        if "```" in s:
            fences.add(tid)
        plain = s.lstrip(" \t\r\n")
        if plain == "Hold" or PIVOT.match(plain):
            pivots.add(tid)
        if tags:
            if "<" in s and any(tag in s for tag in tags):
                forbidden.add(tid)
            if s[0] in suffix_first:
                for i in range(1, min(len(s), longest_suffix) + 1):
                    for prefix in suffixes.get(s[:i], ()):
                        tag_masks[prefix].append(tid)

    def ids(text):
        result = encode(text) if text else ()
        return tuple(map(int, getattr(result, "ids", result)))

    injections = {
        reason: ids(text)
        for reason, text in {
            "exact_periodic": profile.inject_on_exact_loop,
            "windowed_ngram": profile.inject_on_exact_loop,
            "parametric_spiral": profile.inject_on_param_spiral,
            "macro_cycle": profile.inject_on_macro_cycle,
            "pivot_storm": profile.inject_on_pivot_storm,
            "gdn_state_stall": profile.inject_on_gdn_stall,
            "router_state_stall": profile.inject_on_router_stall,
            "post_think_recovery": profile.post_think_recovery_cue,
            "force_exit": profile.inject_on_force_exit,
        }.items()
    }
    if profile.state_graph.enabled:
        injections["state_graph_cycle"] = ids(profile.inject_on_state_graph_cycle)
    if profile.wisdom.enabled:
        injections.update((key, ids(text)) for key, text in wisdom_cues(profile.wisdom))
    if profile.belief_monitor.enabled:
        injections["belief_consolidate"] = ids(profile.belief_monitor.consolidation_cue)
    if profile.timed_budget.enabled:
        timed = profile.timed_budget
        injections["timed_budget_warn"] = ids(timed.warn_cue_text)
        injections["timed_budget_exit"] = ids(
            timed.concise_exit_bridge_text + profile.forced_think_exit_text
        )
        injections["final_runway"] = ids(timed.final_cue_text)
    end = getattr(tokenizer, "eos_token_id", None)
    if isinstance(end, (list, tuple)):
        end = next(iter(end), None)
    if end is None:
        # Inkling closes reasoning with end_message, then opens the text channel.
        native = "<|content_model_end_sampling|>" if profile.model_family == "inkling2" else "<|im_end|>"
        end = vocab.get(native, vocab.get("<|endoftext|>"))
    open_names = [profile.think_open]
    if profile.model_family == "inkling2":
        open_names.extend(("<|content_thought|>", "<|content_thinking|>"))
    open_ids = tuple(vocab[name] for name in open_names if name in vocab)
    return CompiledAlphabet(
        pieces,
        pure,
        tuple(sorted(pure.items(), key=lambda p: -p[1])),
        mixed,
        frozenset(newline),
        trailing,
        frozenset(fences),
        frozenset(pivots),
        next(iter(open_ids), None),
        vocab.get(profile.think_close),
        frozenset(forbidden),
        injections,
        ids(profile.forced_think_exit_text),
        int(end) if end is not None else None,
        frozenset(vocab[s] for s in ("<|im_start|>", "<|message_model|>") if s in vocab),
        frozenset(white),
        {n: tuple(v) for n, v in leading.items()},
        tuple(overflow),
        {prefix: tuple(tag_masks[prefix]) for prefixes in suffixes.values() for prefix in prefixes},
        _encoder=ids,
        _decoder=decode,
        special_ids=frozenset(special_ids),
        final_channel_id=vocab.get("<|content_text|>") if profile.model_family == "inkling2" else None,
        think_open_ids=frozenset(open_ids),
    )
