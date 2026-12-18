"""DeepSeek V4.1 prompt format. Only template-owned markers become control IDs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

BOS = "<｜begin▁of▁sentence｜>"
EOS = "<｜end▁of▁sentence｜>"
SYSTEM = "<｜System｜>"
USER = "<｜User｜>"
ASSISTANT = "<｜Assistant｜>"
IMAGE = "<｜deepseek_image｜>"
DSML = "｜DSML｜"
EFFORT = {
    "none": 0,
    "off": 0,
    "minimal": 25,
    "low": 50,
    "medium": 75,
    "high": 75,
    "xhigh": 90,
    "max": 100,
}
TASKS = ("action", "query", "authority", "domain", "title", "read_url")

# Exact instruction text from deepseek-ai/DeepSeek-V4.1-Flash-1214, encoding.py (MIT).
_TOOLS = """## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜ calls>" block like the following:

<｜DSML｜ calls>
<｜DSML｜ invoke name="$TOOL_NAME">
<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>
...
</｜DSML｜ invoke>
<｜DSML｜ invoke name="$TOOL_NAME2">
...
</｜DSML｜ invoke>
</｜DSML｜ calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{tool_schemas}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
"""
_MARKERS = re.compile(r"(｜DSML｜|</?think>)")


def normalize_effort(value):
    if isinstance(value, dict):
        value = value.get("effort")
    if type(value) is int and 0 <= value <= 100:
        return value
    if type(value) is float and 0 <= value <= 1:
        return round(value * 100)
    if isinstance(value, str) and value.strip().lower() in EFFORT:
        return EFFORT[value.strip().lower()]
    raise ValueError("Invalid reasoning_effort")


def _blocks(value):
    if isinstance(value, str):
        return [{"type": "text", "text": value}]
    if not isinstance(value, list) or not all(isinstance(b, (dict, str)) for b in value):
        raise ValueError("Expected text or a list of content blocks")
    return [{"type": "text", "text": b} if isinstance(b, str) else b for b in value]


def normalize_messages(messages):
    if (
        not isinstance(messages, list)
        or not messages
        or not all(isinstance(m, dict) for m in messages)
    ):
        raise ValueError("Expected a nonempty list of messages")
    turns = []
    for message in messages:
        role = message.get("role")
        if role == "developer":
            role = "system"
        elif role == "function":
            role = "tool"
        if role not in ("system", "assistant", "user", "tool", "latest_reminder"):
            raise ValueError("Invalid message role")
        content = message.get("content_blocks", message.get("content"))
        if content is None and role in ("assistant", "system"):
            content = ""
        if role == "tool":
            content = [
                {
                    "type": "tool_result",
                    "tool_use_id": message.get("tool_call_id"),
                    "content": content,
                }
            ]
            role = "user"
        if role == "user":
            content = _blocks(content)
            if turns and turns[-1]["role"] == "user" and turns[-1].get("task") is None:
                turns[-1]["content"].extend(content)
                continue
        turn = dict(message, role=role, content=content)
        if role == "assistant":
            if message.get("function_call") and not message.get("tool_calls"):
                turn["tool_calls"] = [{"function": message["function_call"]}]
            calls = turn.get("tool_calls") or []
            if not isinstance(calls, list) or not all(
                isinstance(c, dict) and isinstance(c.get("function"), dict) for c in calls
            ):
                raise ValueError("Invalid assistant tool_calls")
        turns.append(turn)

    # Reorder results before resolving images, keeping intervening text in place.
    order = {}
    for turn in turns:
        if turn["role"] == "assistant" and turn.get("tool_calls"):
            order = {
                c.get("id") or c["function"].get("id"): i for i, c in enumerate(turn["tool_calls"])
            }
            order.pop(None, None)
        elif turn["role"] == "user" and order:
            blocks = turn["content"]
            indices = [i for i, b in enumerate(blocks) if b.get("type") == "tool_result"]
            results = sorted(
                (blocks[i] for i in indices), key=lambda b: order.get(b.get("tool_use_id"), 0)
            )
            for i, result in zip(indices, results):
                blocks[i] = result
    return turns


def _function(tool):
    if not isinstance(tool, dict) or not isinstance(tool.get("function"), dict):
        raise ValueError("Expected a function object")
    fn = tool["function"].copy()
    name = fn.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("Missing tool name")
    ns = fn.pop("namespace", None)
    ns = tool.get("namespace") or ns
    if isinstance(ns, dict):
        if ns.get("description"):
            fn["description"] = ns["description"] + "\n" + (fn.get("description") or "")
        ns = ns["name"]
    if ns and "::" not in name:
        fn["name"] = f"{ns}::{name}"
    return fn


def _arguments(value):
    parsed = value
    for _ in range(2):
        if not isinstance(parsed, str):
            break
        try:
            parsed = json.loads(parsed)
        except ValueError:
            break
    return parsed if isinstance(parsed, dict) else {"arguments": value}


@dataclass
class Part:
    text: str
    control: bool = False
    image: dict | None = None


class Prompt:
    def __init__(self):
        self.parts = []
        self.pending = []

    def literal(self, text):
        if not isinstance(text, str):
            raise TypeError("Expected a string for message text")
        self.pending.append(text)

    def flush(self):
        if self.pending:
            self.parts.append(Part("".join(self.pending)))
            self.pending.clear()

    def control(self, token, image=None):
        self.flush()
        self.parts.append(Part(token, True, image))

    def content(self, value):
        for i, block in enumerate(_blocks(value)):
            if i:
                self.literal("\n\n")
            kind = block.get("type")
            if kind in ("text", "input_text", "output_text"):
                self.literal(block.get("text"))
            elif kind in ("image", "image_url", "input_image"):
                record = block.get("image_url", block)
                if isinstance(record, str):
                    record = {"url": record}
                if not isinstance(record, dict):
                    raise ValueError("Invalid image source")
                self.control(IMAGE, record)
            elif kind == "tool_result":
                self.literal("<tool_result>")
                self.content(block.get("content", ""))
                self.literal("</tool_result>")
            else:
                raise ValueError("Unknown content block")

    def tools(self, tools):
        before, after = _TOOLS.split("{tool_schemas}")
        self.literal("\n\n")
        for piece in _MARKERS.split(before):
            if _MARKERS.fullmatch(piece):
                self.control(piece)
            else:
                self.literal(piece)
        self.literal("\n".join(json.dumps(_function(t), ensure_ascii=False) for t in tools))
        self.literal(after)

    def tag(self, name, *, close=False):
        self.literal("</" if close else "<")
        self.control(DSML)
        self.literal(f" {name}>")

    def calls(self, calls):
        self.literal("\n\n")
        self.tag("calls")
        for call in calls:
            fn = _function(call)
            self.literal("\n")
            self.tag(f'invoke name="{fn["name"]}"')
            self.literal("\n")
            for i, (key, val) in enumerate(_arguments(fn.get("arguments", {})).items()):
                if i:
                    self.literal("\n")
                string = isinstance(val, str)
                flag = "true" if string else "false"
                self.tag(f'parameter name="{key}" string="{flag}"')
                self.literal(val if string else json.dumps(val, ensure_ascii=False))
                self.tag("parameter", close=True)
            self.literal("\n")
            self.tag("invoke", close=True)
        self.literal("\n")
        self.tag("calls", close=True)


def render_prompt(messages, effort, tools=None):
    effort = normalize_effort(effort)
    turns = normalize_messages(messages)
    if tools:
        if turns[0]["role"] != "system":
            turns.insert(0, {"role": "system", "content": ""})
        turns[0]["tools"] = tools
    keep = any(m.get("tools") for m in turns)
    last = max(
        (
            i
            for i, m in enumerate(turns)
            if (m["role"] == "system" and i)
            or (m["role"] == "user" and any(b.get("type") != "tool_result" for b in m["content"]))
        ),
        default=-1,
    )
    p = Prompt()
    p.control(BOS)
    if effort:
        p.control(SYSTEM)
        p.literal(
            f"Reasoning Effort: {effort} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        )
    for i, turn in enumerate(turns):
        role = turn["role"]
        if role == "system":
            if i or not effort:
                p.control(SYSTEM)
        elif role == "user":
            p.control(USER)
        elif role == "latest_reminder":
            p.control("<｜latest_reminder｜>")
        elif effort and (keep or i > last) and not (i and turns[i - 1].get("task")):
            p.literal(turn.get("reasoning_content") or turn.get("reasoning") or "")
            p.control("</think>")
        p.content(turn["content"])
        if role == "system" and turn.get("tools"):
            p.tools(turn["tools"])
        if role == "assistant":
            if turn.get("tool_calls"):
                p.calls(turn["tool_calls"])
            if not turn.get("wo_eos"):
                p.control(EOS)
        if i + 1 < len(turns) and turns[i + 1]["role"] not in ("assistant", "latest_reminder"):
            continue
        task = turn.get("task")
        if task is not None:
            if task not in TASKS:
                raise ValueError("Unknown task")
            if task == "action":
                p.control(ASSISTANT)
                p.control("<think>" if effort else "</think>")
            p.control(f"<｜{task}｜>")
        elif role == "user" or (i and role == "system"):
            p.control(ASSISTANT)
            p.control("<think>" if effort and (keep or i >= last) else "</think>")
    p.flush()
    return p.parts
