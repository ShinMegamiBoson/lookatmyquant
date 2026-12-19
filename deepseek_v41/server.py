"""DeepSeek adapter for the shared OpenAI HTTP transport."""

import json
import os
import re
import uuid
from contextlib import closing
from pathlib import Path

from runtime_mlx.server import (
    BoundedHTTPServer,
    ClientGone,
    RequestError,
    _completion_limit,
    _is_loopback,
    _memory_prompt_cache,
    _number,
    make_handler,
    request_tools,
    shared_prefix_length,
)

from .generation import prepare_inputs
from .prompt import DSML, normalize_effort
from .runtime import PromptCache

_CALLS = f"<{DSML} calls>"
_END_CALLS = f"</{DSML} calls>"
_END_INVOKE = f"</{DSML} invoke>"
_INVOKE = re.compile(r'\s*<｜DSML｜ invoke\s+name="([^"]+)">')
_PARAM = re.compile(
    r'\s*<｜DSML｜ parameter\s+name="([^"]+)"\s+string="(true|false)">(.*?)</｜DSML｜ parameter>',
    re.S,
)


def _tool(body, names):
    """Convert a complete invoke frame. Never execute a partial or undeclared call."""
    header = _INVOKE.match(body)
    if not header or header[1] not in names:
        return None
    pos, args = header.end(), {}
    try:
        while param := _PARAM.match(body, pos):
            key, string, value = param.groups()
            if key in args:
                return None
            args[key] = value if string == "true" else json.loads(value)
            pos = param.end()
        if body[pos:].strip():
            return None
        arguments = json.dumps(args, ensure_ascii=False, allow_nan=False)
        arguments.encode()
    except (ValueError, RecursionError):
        return None
    return {
        "type": "function",
        "id": "call_" + uuid.uuid4().hex[:24],
        "function": {"name": header[1], "arguments": arguments},
    }


class OutputParser:
    def __init__(self, tool_names=()):
        self.names = tool_names
        self.pending = ""
        self.frame = None
        self.kind = "content"
        self.called = False

    def feed(self, chunk):
        text = self.pending + chunk
        self.pending = ""
        while text:
            tags = (
                (_END_INVOKE, _END_CALLS)
                if self.frame is not None
                else ("<think>", "</think>", _CALLS, _END_CALLS)
            )
            end, found = len(text), None
            for tag in tags:
                pos = text.find(tag)
                if 0 <= pos < end:
                    end, found = pos, tag
            if not found:
                # A decoder can split a marker anywhere, including immediately after '<'.
                keep = min(len(text), max(map(len, tags)) - 1)
                while keep and not any(tag.startswith(text[-keep:]) for tag in tags):
                    keep -= 1
                end -= keep
                self.pending = text[end:]
            if end:
                if self.frame is None:
                    yield self.kind, text[:end]
                else:
                    self.frame.append(text[:end])
            if not found:
                break
            text = text[end + len(found) :]
            if found == _CALLS:
                self.frame = []
            elif found == _END_INVOKE:
                call = _tool("".join(self.frame), self.names)
                self.frame.clear()
                if call:
                    self.called = True
                    yield "tool", call
            elif found == _END_CALLS:
                self.frame = None
                self.kind = "content"
            else:
                self.kind = "reasoning" if found == "<think>" else "content"

    def close(self):
        if self.pending and self.frame is None and self.pending in ("<", "</"):
            yield self.kind, self.pending
        self.pending = ""


def split_reasoning(chunks, tool_names=()):
    parser = OutputParser(tool_names)
    for chunk in chunks:
        yield from parser.feed(chunk)
    yield from parser.close()


class Engine:
    def __init__(self, model, args):
        self.model, self.args = model, args
        self.prompt_cache = _memory_prompt_cache(args, PromptCache)
        self.supports_vision = getattr(model, "vision", None) is not None
        args.context = min(args.context or model.config.max_seq_len, model.config.max_seq_len)

    def prepare(self, req):
        args = self.args
        limit = _completion_limit(req, args.max_tokens)
        try:
            effort = req.get("reasoning_effort")
            effort = normalize_effort(args.reasoning_effort if effort is None else effort)
            messages = req.get("messages")
            if (
                not isinstance(messages, list)
                or not messages
                or not all(isinstance(m, dict) for m in messages)
            ):
                raise ValueError("Expected a nonempty list of messages")
            messages = [
                dict(m, role="system") if m.get("role") == "developer" else m for m in messages
            ]
            tools, names = request_tools(req, messages=messages)
            prepared = prepare_inputs(self.model, None, messages, effort, False, tools)
        except (ValueError, KeyError, TypeError, OSError, RecursionError) as error:
            raise RequestError(400, str(error)) from error
        remaining = args.context - len(prepared[0])
        if remaining <= 0:
            raise RequestError(
                400, "The request exceeds the available context size", "exceed_context_size_error"
            )
        cache = self.prompt_cache if not prepared[1] and req.get("cache_prompt", True) is not False else None
        checkpoint = None
        if cache is not None:
            checkpoint = shared_prefix_length(
                messages, prepared[0],
                lambda prefix: prepare_inputs(self.model, None, prefix, effort, False, tools)[0],
                tools=tools,
            )
        return {
            "prepared": prepared,
            "prompt_cache": cache,
            "checkpoint_prefix": checkpoint,
            "tool_names": names,
            "max_tokens": min(limit, remaining),
            "reasoning_effort": effort,
            "temperature": _number(req, "temperature", args.temp, low=0, high=2),
            "top_p": _number(req, "top_p", args.top_p, low=0, high=1),
            "top_k": _number(req, "top_k", getattr(args, "top_k", 0), low=0, integer=True),
            "seed": _number(
                req, "seed", args.seed, low=-(1 << 63), high=(1 << 64) - 1, integer=True
            ),
        }

    def run(self, job, emit, gone):
        stats = {}
        job = job.copy()
        parser = OutputParser(job.pop("tool_names"))
        with closing(self.model.stream_generate(**job, stats_out=stats)) as chunks:
            for chunk in chunks:
                if gone():
                    raise ClientGone()
                for event in parser.feed(chunk):
                    emit(*event)
                if getattr(emit, "matched_stop", None):
                    break
            for event in parser.close():
                emit(*event)
        n, m = stats["prompt_tokens"], stats["generated_tokens"]
        return {
            "prompt_tokens": n,
            "completion_tokens": m,
            "total_tokens": n + m,
            "prompt_tokens_details": {"cached_tokens": stats.get("prompt_cached_tokens", 0)},
        }, "tool_calls" if parser.called else stats["finish_reason"]


def serve(model, args):
    engine = Engine(model, args)
    handler = make_handler(
        engine,
        args.model_id or Path(args.model).name,
        api_key=os.getenv("LAMQ_API_KEY"),
        loopback=_is_loopback(args.host),
    )
    with BoundedHTTPServer((args.host, args.port), handler) as server:
        print(f"Serving at http://{args.host}:{server.server_port}/v1", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0
