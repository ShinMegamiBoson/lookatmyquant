"""DeepSeek adapter for the shared OpenAI HTTP transport."""

import os
from contextlib import closing
from pathlib import Path

from runtime_mlx.server import (
    BoundedHTTPServer,
    ClientGone,
    RequestError,
    _is_loopback,
    _number,
    make_handler,
)

from .generation import prepare_inputs


def split_reasoning(chunks):
    """Recognize tags even when a decoder splits them across multiple chunks."""
    pending, key = "", "content"
    for chunk in chunks:
        pending += chunk
        while pending:
            tag = "<think>" if key == "content" else "</think>"
            before, found, after = pending.partition(tag)
            if found:
                if before:
                    yield key, before
                key = "reasoning" if key == "content" else "content"
                pending = after
                continue
            # Retain the longest suffix that could begin a split tag.
            keep = min(len(pending), len(tag) - 1)
            while keep and not pending.endswith(tag[:keep]):
                keep -= 1
            cut = len(pending) - keep
            if cut:
                yield key, pending[:cut]
            pending = pending[cut:]
            break
    if pending:
        yield key, pending


class Engine:
    def __init__(self, model, args):
        self.model, self.args = model, args
        args.context = min(
            args.context or model.config.max_seq_len, model.config.max_seq_len
        )

    def prepare(self, req):
        args = self.args
        effort = _number(
            req,
            "reasoning_effort",
            args.reasoning_effort,
            low=0,
            high=100,
            integer=True,
        )
        limit = _number(req, "max_completion_tokens", None, low=1, integer=True)
        if limit is None:
            limit = _number(req, "max_tokens", args.max_tokens, low=1, integer=True)
        try:
            prepared = prepare_inputs(
                self.model, None, req.get("messages"), effort, False
            )
        except (ValueError, KeyError, TypeError, OSError) as error:
            raise RequestError(400, str(error)) from error
        if len(prepared[0]) + limit - 1 > args.context:
            raise RequestError(400, "Prompt and completion exceed context length")
        return {
            "prepared": prepared,
            "max_tokens": limit,
            "reasoning_effort": effort,
            "temperature": _number(req, "temperature", args.temp, low=0, high=2),
            "top_p": _number(req, "top_p", args.top_p, low=1e-9, high=1),
            "seed": _number(req, "seed", args.seed, low=0, integer=True),
        }

    def run(self, job, emit, gone):
        stats = {}
        with closing(self.model.stream_generate(**job, stats_out=stats)) as chunks:
            for key, text in split_reasoning(chunks):
                if gone():
                    raise ClientGone()
                emit(key, text)
        n, m = stats["prompt_tokens"], stats["generated_tokens"]
        return {
            "prompt_tokens": n,
            "completion_tokens": m,
            "total_tokens": n + m,
        }, stats["finish_reason"]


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
