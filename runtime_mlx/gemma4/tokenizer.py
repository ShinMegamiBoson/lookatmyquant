"""Gemma 4 turn framing, native function declarations and incremental output events."""

import json
import uuid
from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from . import TARGET

QUOTE = '<|"|>'
OPEN = "<|channel>"
CLOSE = "<channel|>"
THOUGHT = OPEN + "thought\n"
CALL = "<|tool_call>"
END_CALL = "<tool_call|>"
RESPONSE = "<|tool_response>"
IMAGE = "<|image|>"


def thinking_enabled(effort):
    if isinstance(effort, dict):
        effort = effort.get("effort")
    if isinstance(effort, (float, int)) and 0 <= effort <= 1:
        return bool(effort)
    if effort in (None, "none", "off", "disabled"):
        return False
    if effort in ("minimal", "low", "medium", "high", "xhigh", "max", "on", "enabled"):
        return True
    raise ValueError("invalid reasoning_effort")


def _sorted(obj):
    return sorted(obj.items(), key=lambda x: x[0].lower())


def argument(value, escape_keys=False):
    if isinstance(value, str):
        return QUOTE + value + QUOTE
    if isinstance(value, dict):
        return (
            "{"
            + ",".join(
                (argument(k) if escape_keys else k) + ":" + argument(v, escape_keys)
                for k, v in _sorted(value)
            )
            + "}"
        )
    if isinstance(value, list):
        return "[" + ",".join(argument(v, escape_keys) for v in value) + "]"
    return json.dumps(value, allow_nan=False)


def _schema_type(obj, *, root=False):
    if not isinstance(obj, dict):
        raise TypeError("expected a tool schema object")
    if any(key in obj for key in ("$ref", "anyOf", "oneOf", "allOf", "not")):
        raise ValueError("unsupported compound tool schema")
    implicit_object = root or "properties" in obj or "additionalProperties" in obj
    kind = obj.get("type", "object" if implicit_object else None)
    nullable = obj.get("nullable", False)
    if isinstance(kind, list):
        types = [v for v in kind if v != "null"]
        if len(types) != 1:
            raise ValueError("tool schema must have one non-null type")
        nullable = nullable or "null" in kind
        kind = types[0]
    if not isinstance(kind, str) or kind.lower() not in (
        "object",
        "array",
        "string",
        "integer",
        "number",
        "boolean",
    ):
        raise ValueError("invalid tool schema type")
    return kind.upper(), nullable


def _schema(obj, *, root=False):
    fields = []
    kind, nullable = _schema_type(obj, root=root)
    if root and kind != "OBJECT":
        raise ValueError("function parameters must be an object")
    if not root and obj.get("description"):
        fields.append("description:" + argument(obj["description"]))
    if kind == "STRING" and obj.get("enum"):
        if not isinstance(obj["enum"], list):
            raise ValueError("tool schema enum must be an array")
        fields.append("enum:" + argument(obj["enum"], True))
    if kind == "ARRAY" and "items" in obj:
        fields.append("items:" + _schema(obj["items"]))
    if nullable:
        fields.append("nullable:true")
    if kind == "OBJECT":
        props = obj.get("properties", {})
        if not isinstance(props, dict) or not isinstance(
            obj.get("additionalProperties", True), bool
        ):
            raise ValueError("unsupported tool object schema")
        if props or not root:
            fields.append("properties:" + _properties(props))
        required = obj.get("required", [])
        if not isinstance(required, list) or not all(
            isinstance(k, str) for k in required
        ):
            raise ValueError("required must be an array of property names")
        if required:
            fields.append("required:" + argument(required))
    fields.append("type:" + argument(kind))
    return "{" + ",".join(fields) + "}"


def _properties(props):
    return "{" + ",".join(k + ":" + _schema(v) for k, v in _sorted(props)) + "}"


def declaration(tool):
    f = tool["function"]
    body = "description:" + argument(f.get("description") or "")
    if "parameters" in f:
        body += ",parameters:" + _schema(f["parameters"], root=True)
    if "response" in f:
        response = f["response"]
        kind, nullable = _schema_type(response)
        body += ",response:{"
        if response.get("description"):
            body += "description:" + argument(response["description"]) + ","
        if nullable:
            body += "nullable:true,"
        body += "type:" + argument(kind) + "}"
    return "<|tool>declaration:" + f["name"] + "{" + body + "}<tool|>"


def _content(content, role):
    if isinstance(content, list):
        return "".join(
            _content(item["text"], role) if item["type"] == "text" else IMAGE
            for item in content
        )
    if role == "model":
        return "".join(
            part.partition(OPEN)[0] for part in (content or "").split(CLOSE)
        ).strip()
    return (content or "").strip()


def render_chat(messages, thinking=False, tools=None, *, add_generation_prompt=True):
    """Match google/gemma-4-26B-A4B-it, including an open turn after a tool result."""
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    pieces = ["<bos>"]
    system = bool(messages and messages[0]["role"] in ("system", "developer"))
    if thinking or tools or system:
        pieces.append("<|turn>system\n")
        if thinking:
            pieces.append("<|think|>\n")
        if system:
            pieces.append(_content(messages[0]["content"], "system"))
            messages = messages[1:]
        pieces.extend(declaration(tool) for tool in tools or ())
        pieces.append("<turn|>\n")
    turns = []
    for m in messages:
        if m["role"] == "tool":
            if turns:
                turns[-1][1].append(m)
        else:
            turns.append((m, []))
    last_user = max(
        (i for i, (m, _) in enumerate(turns) if m["role"] == "user"), default=-1
    )
    state = previous = None
    for i, (m, results) in enumerate(turns):
        role = "model" if m["role"] == "assistant" else m["role"]
        if role != "model" or previous != "model":
            pieces.append("<|turn>" + role + "\n")
        previous = role
        state = None
        thought = m.get("reasoning") or m.get("reasoning_content")
        if thought and i > last_user:
            pieces.append(THOUGHT + thought + "\n" + CLOSE)
        pieces.append(_content(m.get("content"), role))
        calls = m.get("tool_calls") or []
        names = {}
        for call in calls:
            f = call["function"]
            names[call.get("id")] = f["name"]
            args = f.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict):
                raise TypeError("tool arguments must be a JSON object")
            pieces.append(CALL + "call:" + f["name"] + argument(args) + END_CALL)
            state = "call"
        for response in m.get("tool_responses") or (results if calls else []):
            name = names.get(
                response.get("tool_call_id"), response.get("name") or "unknown"
            )
            value = response.get("response", response.get("content"))
            images = ""
            if isinstance(value, list):
                images = IMAGE * sum(
                    part["type"] in ("image", "image_url") for part in value
                )
                value = "".join(
                    part["text"] for part in value if part["type"] == "text"
                )
            body = value if isinstance(value, dict) else {"value": value}
            pieces.append(
                RESPONSE
                + "response:"
                + name
                + argument(body)
                + "<tool_response|>"
                + images
            )
            state = "response"
        following = turns[i + 1][0]["role"] if i + 1 < len(turns) else None
        if state == "call":
            pieces.append(RESPONSE)
        elif role == "model" and following == "assistant":
            continue
        elif state != "response" or following:
            pieces.append("<turn|>\n")
    if add_generation_prompt:
        if state is None:
            pieces.append("<|turn>model\n")
            if not thinking:
                pieces.append(THOUGHT + CLOSE)
        elif state == "response" and thinking:
            pieces.append(THOUGHT)
    return "".join(pieces)


class _Arguments:
    """Recursive descent keeps commas, braces and newlines inside native strings intact."""

    def __init__(self, text):
        self.text = text
        self.i = 0
        self.json = json.JSONDecoder()

    def take(self, s):
        while self.i < len(self.text) and self.text[self.i].isspace():
            self.i += 1
        if self.text.startswith(s, self.i):
            self.i += len(s)
            return True
        return False

    def value(self):
        if self.take(QUOTE):
            end = self.text.index(QUOTE, self.i)
            s = self.text[self.i : end]
            self.i = end + len(QUOTE)
            return s
        if self.take("{"):
            obj = {}
            if self.take("}"):
                return obj
            while True:
                if self.text.startswith((QUOTE, '"'), self.i):
                    key = self.value()
                else:
                    end = self.text.index(":", self.i)
                    key = self.text[self.i : end].strip()
                    self.i = end
                if not key or key in obj or not self.take(":"):
                    raise ValueError("invalid function argument")
                obj[key] = self.value()
                if self.take("}"):
                    return obj
                if not self.take(","):
                    raise ValueError("missing argument separator")
                self.take("")
        if self.take("["):
            items = []
            if self.take("]"):
                return items
            while True:
                items.append(self.value())
                if self.take("]"):
                    return items
                if not self.take(","):
                    raise ValueError("missing item separator")
        v, self.i = self.json.raw_decode(self.text, self.i)
        return v


def parse_call(text, allowed=None):
    start, sep, body = text.strip().partition("{")
    if not sep or not start.startswith("call:"):
        return None
    name = start[5:].strip()
    if not name or (allowed is not None and name not in allowed):
        return None
    try:
        reader = _Arguments("{" + body)
        obj = reader.value()
        if reader.text[reader.i :].strip():
            return None
        args = json.dumps(
            obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
        args.encode()
    except (ValueError, TypeError, RecursionError):
        return None
    return {
        "id": "call_" + uuid.uuid4().hex[:24],
        "type": "function",
        "function": {"name": name, "arguments": args},
    }


@dataclass
class Completion:
    content: str
    reasoning_content: str
    tool_calls: list

    @property
    def final(self):
        return self.content


class G4Tokenizer:
    def __init__(self, path):
        if isinstance(path, Tokenizer):
            self.tok = path
        else:
            path = Path(path)
            file = next(
                (
                    p / "tokenizer.json"
                    for p in (
                        path,
                        path / "tokenizer",
                        path.parent.parent / "shared",
                        path.parent.parent / "target",
                    )
                    if (p / "tokenizer.json").exists()
                ),
                None,
            )
            if file is None:
                from huggingface_hub import hf_hub_download

                file = hf_hub_download(TARGET, "tokenizer.json")
            self.tok = Tokenizer.from_file(str(file))
        self.special = {
            s: self.tok.token_to_id(s)
            for s in (
                "<bos>",
                "<eos>",
                "<turn|>",
                "<|turn>",
                OPEN,
                CLOSE,
                CALL,
                END_CALL,
                RESPONSE,
                IMAGE,
                "<|image>",
                "<image|>",
            )
        }
        if any(
            self.special[k] is None
            for k in ("<bos>", "<turn|>", OPEN, CLOSE, CALL, END_CALL, RESPONSE)
        ):
            raise ValueError("expected the native Gemma 4 tokenizer")
        self.bos = self.special["<bos>"]
        self.eos = tuple(
            self.special[k]
            for k in ("<eos>", "<turn|>", RESPONSE)
            if self.special[k] is not None
        )

    def encode(self, text, *, add_special_tokens=True):
        ids = self.tok.encode(text, add_special_tokens=False).ids
        return [self.bos, *ids] if add_special_tokens and ids[:1] != [self.bos] else ids

    def chat(self, messages, effort=None, *, thinking=None, tools=None):
        enabled = thinking_enabled(effort) if thinking is None else thinking
        return self.encode(render_chat(messages, enabled, tools))

    def decode(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=False)

    render = decode

    def parse(self, ids, *, tool_names=None, prompt=()):
        parser = OutputParser(
            self, tool_names=tool_names, thinking=self.open_thought(prompt)
        )
        parts = {"content": [], "reasoning": [], "tool": []}
        for token in ids:
            for event, value in parser.feed(token):
                parts[event].append(value)
        for event, value in parser.flush():
            parts[event].append(value)
        return Completion(
            "".join(parts["content"]), "".join(parts["reasoning"]), parts["tool"]
        )

    def open_thought(self, ids):
        return bool(ids) and self.decode(ids[-16:]).endswith(THOUGHT)


class OutputParser:
    def __init__(
        self, tokenizer, thinking=False, *, tool_names=None, allow_thinking=True
    ):
        self.tok = tokenizer
        self.tool_names = tool_names
        self.allow_thinking = allow_thinking
        self.state = "reasoning" if thinking else "content"
        self.thinking_tokens = 0
        self.call_depth = 0
        self.valid_call = False
        self.channels = []
        self.pending = []
        self.decoder = DecodeStream()
        self.header = ""

    def flush(self):
        # Never dispatch a partial function or expose its arguments on truncation.
        return []

    def feed(self, token):
        tags = self.tok.special
        if token in self.tok.eos:
            self.state = "end"
        if self.state == "end":
            return []
        if token == tags[CALL]:
            self.valid_call = self.state == "content" and not self.call_depth
            self.call_depth += 1
            return []
        if token == tags[END_CALL]:
            if not self.call_depth:
                return []
            self.call_depth -= 1
            if self.call_depth:
                return []
            call = (
                parse_call(self.tok.decode(self.pending), self.tool_names)
                if self.valid_call
                else None
            )
            self.pending.clear()
            self.decoder = DecodeStream()
            return [("tool", call)] if call else []
        if token in (tags[OPEN], tags[CLOSE]):
            # Channel boundaries invalidate partial calls. An unexpected nested
            # channel cannot promote reasoning to visible output.
            self.call_depth = 0
            self.pending.clear()
            if token == tags[OPEN]:
                self.channels.append(self.state)
                self.state = "header"
            else:
                self.state = self.channels.pop() if self.channels else "content"
            self.header = ""
            self.decoder = DecodeStream()
            return []
        if self.call_depth:
            if self.valid_call:
                self.pending.append(token)
            return []
        text = self.decoder.step(self.tok.tok, token) or ""
        if self.state == "header":
            self.header += text
            if "\n" not in self.header:
                return []
            channel, _, text = self.header.partition("\n")
            self.state = "reasoning" if channel == "thought" else "ignored"
        if self.state == "ignored" or (
            self.state == "reasoning" and not self.allow_thinking
        ):
            return []
        if self.state == "reasoning" and text:
            self.thinking_tokens += 1
        return [(self.state, text)] if text else []
