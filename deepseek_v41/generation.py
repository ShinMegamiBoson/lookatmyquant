"""DeepSeek V4.1 chat encoding and incremental, UTF-8-safe decoding."""

from __future__ import annotations

import json
from time import perf_counter

from tokenizers import Tokenizer, decoders

from .prompt import ASSISTANT, BOS, EOS, SYSTEM, USER, normalize_effort, render_prompt


class ChatTokenizer:
    def __init__(self, tokenizer):
        self.backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
        # A literal control token in user input must never become a role boundary.
        spec = json.loads(self.backend.to_str())
        spec.update(added_tokens=[], padding=None, truncation=None)
        self.literal = Tokenizer.from_str(json.dumps(spec, ensure_ascii=False))
        self.eos = self.control(EOS)

    def control(self, text):
        token = self.backend.token_to_id(text)
        if token is None:
            raise ValueError(f"Missing DeepSeek control token {text!r}")
        return token

    def encode(self, messages, effort, config, tools=None):
        ids, images, types = [], [], []
        for part in render_prompt(messages, effort, tools):
            if part.image is not None:
                from .images import ImageInput, image_token_types, load_image

                patches, h, w, rows, cols = load_image(part.image, config)
                span = image_token_types(rows, cols)
                images.append(ImageInput(len(ids), patches, h, w, span))
                types.extend([-1] * (len(ids) - len(types)))
                types.extend(span.tolist())
                ids.extend([config.image_token_id] * len(span))
            elif part.control:
                ids.append(self.control(part.text))
            elif part.text:
                ids.extend(self.literal.encode(part.text, add_special_tokens=False).ids)
        if images:
            types.extend([-1] * (len(ids) - len(types)))
            return ids, {"images": [images], "token_types": [types]}
        return ids, {}


def prepare_inputs(model, prompt, messages, reasoning_effort, raw, tools=None):
    if not hasattr(model, "_chat"):
        tokenizer = model.tokenizer or Tokenizer.from_file(
            str(model.directory / "tokenizer.json")
        )
        model._chat = ChatTokenizer(tokenizer)
    chat = model._chat
    if raw:
        if not isinstance(prompt, str) or messages is not None:
            raise ValueError("Raw generation requires a string prompt")
        ids, visual = chat.backend.encode(prompt, add_special_tokens=False).ids, {}
    else:
        if prompt is not None and messages is not None:
            raise ValueError("Pass either prompt or messages")
        if messages is None:
            messages = (
                [{"role": "user", "content": prompt}]
                if isinstance(prompt, str)
                else prompt
            )
        ids, visual = chat.encode(messages, reasoning_effort, model.config, tools)
    if visual and model.vision is None:
        raise ValueError("Image input needs --vision auto or a vision directory")
    return ids, visual, chat


def stream_generate(
    model,
    prompt=None,
    *,
    messages=None,
    max_tokens=512,
    reasoning_effort=100,
    temperature=0.0,
    top_p=1.0,
    top_k=0,
    seed=0,
    tools=None,
    verify_k=3,
    raw=False,
    stats_out=None,
    prepared=None,
):
    """Yield text chunks, including the opening reasoning marker for thinking chats."""
    reasoning_effort = normalize_effort(reasoning_effort)
    if type(top_k) is not int or top_k < 0:
        raise ValueError("top_k must be a nonnegative integer")
    if type(seed) is not int or not -(1 << 63) <= seed < (1 << 64):
        raise ValueError("Invalid seed")
    seed &= (1 << 64) - 1
    if (
        type(max_tokens) is not int
        or max_tokens < 1
        or type(verify_k) is not int
        or verify_k < 1
    ):
        raise ValueError("max_tokens and verify_k must be positive integers")
    if not 0 <= temperature <= 2 or not 0 <= top_p <= 1:
        raise ValueError("Expected temperature in [0, 2] and top_p in [0, 1]")
    ids, visual, chat = prepared or prepare_inputs(
        model, prompt, messages, reasoning_effort, raw, tools
    )
    if not ids or len(ids) + max_tokens - 1 > model.config.max_seq_len:
        raise ValueError("Empty prompt or request exceeds context length")
    if model.has_drafter:
        model.checks = model.proposed = model.accepted = 0
    decoder = decoders.DecodeStream(skip_special_tokens=False)
    stats = stats_out if stats_out is not None else {}
    stats.update(prompt_tokens=len(ids), generated_tokens=0, finish_reason="length")
    start = perf_counter()
    first = None
    if reasoning_effort and not raw:
        yield "<think>"
    tokens = model._stream_ids(
        ids, max_tokens, temperature, top_p, seed, verify_k, visual, top_k
    )
    try:
        for token in tokens:
            if first is None:
                first = perf_counter()
            stats["generated_tokens"] += 1
            if token == chat.eos:
                stats["finish_reason"] = "stop"
                break
            chunk = decoder.step(chat.backend, token)
            if chunk:
                yield chunk
    finally:
        tokens.close()
        end = perf_counter()
        stats.update(model.telemetry())
        stats["time_to_first_token_seconds"] = (first or end) - start
        stats["decode_tokens_per_second"] = max(0, stats["generated_tokens"] - 1) / max(
            1e-9, end - (first or end)
        )
        if model.has_drafter:
            stats.update(
                {k: getattr(model, k, 0) for k in ("checks", "accepted", "proposed")}
            )
