"""Standalone Tekken byte-pair encoding and token-level reasoning and tool channels."""

import base64
import codecs
import heapq
import json
import uuid
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path

TOOL_TOKENS = {
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_CALLS]",
    "[ARGS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
}


@dataclass(frozen=True)
class Completion:
    thinking: str
    final: str
    thinking_tokens: int
    finished: bool
    tool_calls: list[dict] = field(default_factory=list)


def _tool_definition(tool):
    # Tool.from_openai defaults, in v15 model_dump order. Nested schema order
    # is significant and strict is a request option, not part of the prompt.
    fn = tool["function"]
    return {
        "type": "function",
        "function": {
            "name": fn["name"],
            "description": fn.get("description") or "",
            "parameters": fn.get("parameters") or {},
        },
    }


def _message_text(message):
    content = message.get("content") or ""
    if isinstance(content, str):
        return content
    from ..vision_common import IMAGE_PLACEHOLDER

    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif part.get("type") in ("image", "image_url", "input_image"):
            parts.append(IMAGE_PLACEHOLDER)
        else:
            parts.append(part.get("text", ""))
    return "".join(parts)


class Tekken:
    """Byte-pair encoding with the pattern, merge ranks and IDs in tekken.json."""

    def __init__(self, path):
        import regex

        path = Path(path)
        self.path = path / "tekken.json" if path.is_dir() else path
        data = json.loads(self.path.read_bytes())
        config = data["config"]
        self.pattern = regex.compile(config["pattern"])
        self.offset = config["default_num_special_tokens"]
        self.special = {x["token_str"]: x["rank"] for x in data["special_tokens"]}
        self.bos, self.eos, self.begin, self.end = (
            self.special[k] for k in ("<s>", "</s>", "[THINK]", "[/THINK]")
        )
        self.eos_token_id = self.eos_id = self.eos
        self.vocab = []
        for entry in data["vocab"][: config["default_vocab_size"] - self.offset]:
            if entry["rank"] != len(self.vocab):
                raise ValueError("non-contiguous Tekken merge ranks")
            self.vocab.append(base64.b64decode(entry["token_bytes"]))
        self.ranks = {piece: i for i, piece in enumerate(self.vocab)}

    def _piece(self, piece):
        rank = self.ranks.get(piece)
        if rank is not None:
            return [self.offset + rank]
        # Adjacent pairs live in a linked list. Heap entries include the
        # end offset, so a stale merge cannot consume a newer neighbor.
        n = len(piece)
        prev = list(range(-1, n))
        nxt = list(range(1, n + 2))
        heap = []

        def offer(i):
            if i < 0 or nxt[i] >= n:
                return
            j = nxt[i]
            end = nxt[j]
            rank = self.ranks.get(piece[i:end])
            if rank is not None:
                heapq.heappush(heap, (rank, i, j, end))

        for i in range(n - 1):
            offer(i)
        while heap:
            _, i, j, end = heapq.heappop(heap)
            if nxt[i] != j or nxt[j] != end:
                continue
            nxt[i] = end
            nxt[j] = -1
            prev[end] = i
            offer(prev[i])
            offer(i)
        ids = []
        i = 0
        while i < n:
            ids.append(self.offset + self.ranks[piece[i : nxt[i]]])
            i = nxt[i]
        return ids

    def encode(self, text, *, add_special_tokens=False):
        ids = [self.bos] if add_special_tokens else []
        for match in self.pattern.finditer(text):
            ids.extend(self._piece(match.group().encode()))
        return ids

    def _content(self, content, images):
        if images is None:
            return self.encode(content)
        from ..vision_common import IMAGE_PLACEHOLDER

        parts = content.split(IMAGE_PLACEHOLDER)
        ids = []
        for part in parts[:-1]:
            ids.extend(self.encode(part))
            grid = next(images, None)
            if grid is None:
                raise ValueError("missing image for placeholder")
            ids.extend(grid)
        ids.extend(self.encode(parts[-1]))
        return ids

    def _tool_call(self, call):
        fn = call["function"]
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("each tool call requires a function name")
        args = fn.get("arguments")
        if args is None or args == "":
            args = {}
        elif isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                pass  # v15 quotes non-JSON history as a string
        yield self.special["[TOOL_CALLS]"]
        yield from self.encode(name)
        yield self.special["[ARGS]"]
        yield from self.encode(json.dumps(args, ensure_ascii=False))

    def chat(
        self,
        prompt,
        effort="low",
        *,
        reasoning_effort=None,
        image_tokens=(),
        tools=None,
    ):
        """V15 places tools and settings immediately before the first user turn."""
        effort = normalize_effort(
            effort if reasoning_effort is None else reasoning_effort
        )
        messages = (
            [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        )
        if not messages or messages[-1]["role"] not in ("user", "tool"):
            raise ValueError("a generation prompt must end with a user or tool turn")
        s = self.special
        if not TOOL_TOKENS <= s.keys() and (
            tools or any(m.get("tool_calls") or m["role"] == "tool" for m in messages)
        ):
            raise ValueError("tokenizer lacks v15 tool tokens")
        ids = [self.bos]
        first = True
        images = iter(image_tokens) if image_tokens else None
        call_order = {}
        for role, group in groupby(messages, key=lambda m: m["role"]):
            if role in ("system", "developer"):
                for message in group:
                    ids.extend(
                        [
                            s["[SYSTEM_PROMPT]"],
                            *self._content(_message_text(message), images),
                            s["[/SYSTEM_PROMPT]"],
                        ]
                    )
                continue
            if role == "tool" and not first:
                # Attach image grids in input order before sorting parallel
                # results into call order. IDs themselves are never encoded.
                results = [
                    (
                        call_order.get(m.get("tool_call_id"), len(call_order)),
                        self._content(_message_text(m), images),
                    )
                    for m in group
                ]
                for _, tokens in sorted(results, key=lambda item: item[0]):
                    ids.append(s["[TOOL_RESULTS]"])
                    ids.extend(tokens)
                    ids.append(s["[/TOOL_RESULTS]"])
                call_order.clear()
                continue
            group = list(group)
            content = "\n\n".join(filter(None, map(_message_text, group)))
            if role == "user":
                if first:
                    if tools:
                        definitions = json.dumps(
                            [_tool_definition(t) for t in tools], ensure_ascii=False
                        )
                        ids.extend(
                            [
                                s["[AVAILABLE_TOOLS]"],
                                *self.encode(definitions),
                                s["[/AVAILABLE_TOOLS]"],
                            ]
                        )
                    settings = json.dumps(
                        {"reasoning_effort": effort}, ensure_ascii=False
                    )
                    ids.extend(
                        [
                            s["[MODEL_SETTINGS]"],
                            *self.encode(settings),
                            s["[/MODEL_SETTINGS]"],
                        ]
                    )
                    first = False
                ids.append(s["[INST]"])
                ids.extend(self._content(content, images))
                ids.append(s["[/INST]"])
            elif role == "assistant" and not first:
                # V15 history contains the visible answer. Prior reasoning is private.
                ids.extend(self.encode(content.rstrip(" ")))
                call_order.clear()
                for message in group:
                    for call in message.get("tool_calls") or ():
                        if call.get("id"):
                            call_order[call["id"]] = len(call_order)
                        ids.extend(self._tool_call(call))
                ids.append(self.eos)
            else:
                raise ValueError(
                    "expected a user turn before assistant or tool history"
                )
        if images is not None and next(images, None) is not None:
            raise ValueError("unused image")
        return ids

    def render(self, ids):
        names = {i: t for t, i in self.special.items()}
        return b"".join(
            names[i].encode() if i in names else self.chunk(i) for i in ids
        ).decode("utf-8", "replace")

    def chunk(self, token):
        if token == self.begin:
            return b"<think>"
        if token == self.end:
            return b"</think>"
        if token < self.offset:
            return b""
        return self.vocab[token - self.offset]

    def decode(self, ids):
        return b"".join(self.chunk(i) for i in ids).decode("utf-8", "replace")

    def parse(self, generated, *, prompt=(), tool_names=None):
        ids = list(generated)
        finished = self.eos in ids
        if finished:
            ids = ids[: ids.index(self.eos) + 1]
        # Only the last control marker of the current assistant turn counts.
        # Without a prefix, a closing marker can still identify a continuation.
        thinking = self.end in ids and self.begin not in ids
        boundaries = (
            self.bos,
            self.eos,
            self.special.get("[INST]"),
            self.special.get("[/INST]"),
            self.special.get("[/TOOL_RESULTS]"),
        )
        for token in reversed(prompt):
            if token in boundaries:
                break
            if token in (self.begin, self.end):
                thinking = token == self.begin
                break
        parser = OutputParser(self, thinking, tool_names=tool_names)
        text = {"reasoning": [], "content": [], "tool": []}
        for token in ids:
            for kind, piece in parser.feed(token):
                text[kind].append(piece)
        for kind, piece in parser.flush():
            text[kind].append(piece)
        return Completion(
            "".join(text["reasoning"]),
            "".join(text["content"]),
            parser.thinking_tokens,
            finished and not parser.thinking,
            text["tool"],
        )

    def reference_chat(self, messages, effort="low", *, tools=None):
        """Optional cross-check against the installed Mistral tokenizer."""
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        from mistral_common.protocol.instruct.tool_calls import Tool
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        backend = MistralTokenizer.from_file(str(self.path))
        req = ChatCompletionRequest(
            messages=messages,
            reasoning_effort=normalize_effort(effort),
            tools=[Tool.from_openai(t) for t in tools] if tools else None,
        )
        return list(backend.encode_chat_completion(req).tokens)


def normalize_effort(value):
    if value in ("none", "minimal", "off", "low"):
        return "low"
    if value in ("medium", "high"):
        return "high"
    if value in ("xhigh", "max"):
        return "max"
    raise ValueError("invalid reasoning_effort")


class OutputParser:
    """Split on control IDs, never on user-visible text or partial UTF-8 bytes."""

    def __init__(self, tokenizer, thinking=False, *, tool_names=None):
        self.tok = tokenizer
        self.state = "reasoning" if thinking else "content"
        self.tool_names = tool_names
        self.call = tokenizer.special.get("[TOOL_CALLS]")
        self.args = tokenizer.special.get("[ARGS]")
        self.name = ""
        self.pending = bytearray()
        self.thinking_tokens = 0
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")

    @property
    def thinking(self):
        return self.state == "reasoning"

    def flush(self):
        """Finish a partial UTF-8 sequence without treating truncation as EOS."""
        text = self.decoder.decode(b"", final=True)
        self.decoder.reset()
        return [(self.state, text)] if text else []

    def _finish_tool(self):
        name = self.name
        if not name or (self.tool_names is not None and name not in self.tool_names):
            return []
        try:
            obj = json.loads(self.pending.decode().strip() or "{}")
            if not isinstance(obj, dict):
                return []
            arguments = json.dumps(
                obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            )
            arguments.encode("utf-8")  # Reject unpaired surrogates before writing SSE.
        except (ValueError, RecursionError):
            return []
        return [
            (
                "tool",
                {
                    "id": "call_" + uuid.uuid4().hex[:24],
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                },
            )
        ]

    def feed(self, token):
        if token in (self.call, self.tok.eos):
            events = self._finish_tool() if self.state == "tool_args" else self.flush()
            self.pending.clear()
            self.name = ""
            if token == self.call:
                self.state = "tool_name"
            elif not self.thinking:
                self.state = "content"
            return events
        if token == self.args:
            events = self.flush()
            self.name = (
                self.pending.decode(errors="replace").strip()
                if self.state == "tool_name"
                else ""
            )
            self.pending.clear()
            self.state = "tool_args"
            return events
        if self.state in ("tool_name", "tool_args"):
            self.pending.extend(self.tok.chunk(token))
            return []
        if token in (self.tok.begin, self.tok.end):
            events = self.flush()
            self.state = "reasoning" if token == self.tok.begin else "content"
            return events
        self.thinking_tokens += int(self.thinking)
        text = self.decoder.decode(self.tok.chunk(token))
        return [(self.state, text)] if text else []


M5Tokenizer = Tekken
