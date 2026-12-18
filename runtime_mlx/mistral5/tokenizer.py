"""Standalone Tekken byte-pair encoding and token-level reasoning channels."""

import base64
import codecs
import heapq
import json
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path


@dataclass(frozen=True)
class Completion:
    thinking: str
    final: str
    thinking_tokens: int
    finished: bool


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

    def chat(self, prompt, effort="low", *, reasoning_effort=None, image_tokens=()):
        """V15 places settings before the first user turn, after any system prompt."""
        effort = normalize_effort(
            effort if reasoning_effort is None else reasoning_effort
        )
        messages = (
            [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        )
        if not messages or messages[-1]["role"] != "user":
            raise ValueError("a generation prompt must end with a user turn")
        s = self.special
        ids = [self.bos]
        first = True
        images = iter(image_tokens)
        previous = None
        for role, group in groupby(messages, key=lambda m: m["role"]):
            if role == "system" and previous != "assistant":
                for message in group:
                    ids.extend(
                        [
                            s["[SYSTEM_PROMPT]"],
                            *self.encode(message["content"]),
                            s["[/SYSTEM_PROMPT]"],
                        ]
                    )
                previous = role
                continue
            previous = role
            content = "\n\n".join(message["content"] for message in group)
            if role == "user":
                if first:
                    settings = json.dumps({"reasoning_effort": effort})
                    ids.extend(
                        [
                            s["[MODEL_SETTINGS]"],
                            *self.encode(settings),
                            s["[/MODEL_SETTINGS]"],
                        ]
                    )
                    first = False
                ids.append(s["[INST]"])
                if image_tokens:
                    from ..vision_common import IMAGE_PLACEHOLDER

                    parts = content.split(IMAGE_PLACEHOLDER)
                    for part in parts[:-1]:
                        ids.extend(self.encode(part))
                        grid = next(images, None)
                        if grid is None:
                            raise ValueError("missing image for placeholder")
                        ids.extend(grid)
                    content = parts[-1]
                ids.extend(self.encode(content))
                ids.append(s["[/INST]"])
            elif role == "assistant" and not first:
                # V15 history contains the visible answer. Prior reasoning is private.
                ids.extend(self.encode(content.rstrip(" ")))
                ids.append(self.eos)
            else:
                raise ValueError(
                    "expected an optional leading system message and user/assistant turns"
                )
        if next(images, None) is not None:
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

    def parse(self, generated, *, prompt=()):
        ids = list(generated)
        finished = self.eos in ids
        if finished:
            ids = ids[: ids.index(self.eos)]
        # Only the last control marker of the current assistant turn counts.
        # Without a prefix, a closing marker can still identify a continuation.
        thinking = self.end in ids and self.begin not in ids
        boundaries = (
            self.bos,
            self.eos,
            self.special.get("[INST]"),
            self.special.get("[/INST]"),
        )
        for token in reversed(prompt):
            if token in boundaries:
                break
            if token in (self.begin, self.end):
                thinking = token == self.begin
                break
        parser = OutputParser(self, thinking)
        text = {"reasoning": [], "content": []}
        for token in ids + [self.eos]:
            for kind, piece in parser.feed(token):
                text[kind].append(piece)
        return Completion(
            "".join(text["reasoning"]),
            "".join(text["content"]),
            parser.thinking_tokens,
            finished and not parser.thinking,
        )

    def reference_chat(self, messages, effort="low"):
        """Optional cross-check against the installed Mistral tokenizer."""
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        backend = MistralTokenizer.from_file(str(self.path))
        req = ChatCompletionRequest(
            messages=messages, reasoning_effort=normalize_effort(effort)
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

    def __init__(self, tokenizer, thinking=False):
        self.tok, self.thinking = tokenizer, thinking
        self.thinking_tokens = 0
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def feed(self, token):
        kind = "reasoning" if self.thinking else "content"
        if token in (self.tok.begin, self.tok.end, self.tok.eos):
            text = self.decoder.decode(b"", final=True)
            self.decoder.reset()
            if token != self.tok.eos:
                self.thinking = token == self.tok.begin
        else:
            self.thinking_tokens += int(self.thinking)
            text = self.decoder.decode(self.tok.chunk(token))
        return [(kind, text)] if text else []


M5Tokenizer = Tekken
