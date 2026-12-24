"""One Gemma 4 tokenizer, model and prefix cache per interactive or HTTP session."""

import json
import time
from contextlib import closing

from ..mistral5.session import NanoSession
from . import VERIFY_K
from .bundle import load_model
from .cache import CHUNK, PromptCache
from .tokenizer import (
    CALL,
    CLOSE,
    IMAGE,
    OPEN,
    THOUGHT,
    G4Tokenizer,
    OutputParser,
    thinking_enabled,
)


class G4Session(NanoSession):
    # Interactive history, benchmarking, cache clearing and close share the
    # CLI contract. Token framing and generation are specific to Gemma.
    def __init__(self, path, args):
        self.args = args
        meta = json.loads((path / "manifest.json").read_bytes())
        config = meta["config"]
        self.context = (
            getattr(args, "context", None) or config["max_position_embeddings"]
        )
        if not 1 < self.context <= config["max_position_embeddings"]:
            raise ValueError("context exceeds the Gemma 4 limit")
        count = getattr(args, "prompt_cache", None)
        count = 4 if count is None else count
        directory = getattr(args, "prompt_cache_dir", None)
        budget = getattr(args, "prompt_cache_gb", 20.0 if directory else 1.0)
        self.cache = (
            PromptCache(
                count,
                (1 << 30) if directory else int(budget * (1 << 30)),
                directory=directory,
                max_disk_bytes=int(budget * (1 << 30)),
            )
            if count and budget and not getattr(args, "no_prefix_cache", False)
            else None
        )
        chunk = getattr(args, "prefill_chunk", None)
        self.chunk_size = chunk if chunk and chunk > 0 else CHUNK
        self.tok = G4Tokenizer(path)
        self.empty_thought = self.tok.encode(THOUGHT + CLOSE, add_special_tokens=False)
        self.thought_open = self.tok.encode(THOUGHT, add_special_tokens=False)
        self.model_header = self.tok.encode("<|turn>model\n", add_special_tokens=False)
        self.turn_end = self.tok.encode("<turn|>\n", add_special_tokens=False)
        self.tool_end = self.tok.encode("<tool_response|>", add_special_tokens=False)
        self.model = load_model(path, args, meta)

    def _thinking(self, effort):
        return thinking_enabled(effort) and not getattr(self.args, "no_thinking", False)

    def encode(
        self, messages, effort, sources=(), *, tools=None, public_only=False, gone=None
    ):
        from ..vision_common import IMAGE_PLACEHOLDER

        enabled = self._thinking(effort)
        if not sources:
            return self.tok.chat(messages, thinking=enabled, tools=tools), None
        from ..server import ClientGone
        from .vision import prepare_image

        if self.model.vision is None:
            raise ValueError("image input requires --vision")
        config = json.loads((self.model.vision / "manifest.json").read_bytes())[
            "config"
        ]
        messages = [
            dict(m, content=m["content"].replace(IMAGE_PLACEHOLDER, IMAGE))
            for m in messages
        ]
        prompt = self.tok.chat(messages, thinking=enabled, tools=tools)
        tags = self.tok.special
        if prompt.count(tags[IMAGE]) != len(sources):
            raise ValueError("number of image tokens differs from the number of images")
        ids, images = [], []
        for token in prompt:
            if token != tags[IMAGE]:
                ids.append(token)
                continue
            if gone and gone():
                raise ClientGone()
            n, pixels, positions = prepare_image(
                sources[len(images)], config, public_only=public_only
            )
            ids.append(tags["<|image>"])
            images.append((len(ids), len(ids) + n, pixels, positions))
            ids.extend([token] * n)
            ids.append(tags["<image|>"])
            if len(ids) >= self.context:
                raise ValueError("images exceed context")
        return ids, images

    def _stable_prefix_end(self, ids):
        """Keep completed turns when a retry changes the generation header."""
        end = len(ids)
        for opener in (self.empty_thought, self.thought_open):
            if ids[-len(opener) :] == opener:
                end -= len(opener)
                break
        if ids[end - len(self.tool_end) : end] == self.tool_end:
            return end
        if ids[end - len(self.model_header) : end] == self.model_header:
            end -= len(self.model_header)
        if ids[end - len(self.turn_end) : end] == self.turn_end:
            return end
        return len(ids)

    def _checkpoint(self, ids):
        if self.cache is None:
            return None
        turn = self.tok.special["<|turn>"]
        starts = [i for i, k in enumerate(ids) if k == turn]
        if len(starts) > 1 and self.tok.render(ids[: starts[1]]).startswith(
            "<bos><|turn>system\n"
        ):
            return starts[1]
        return None

    def prepare(self, req, *, gone=None):
        from ..server import (
            RequestError,
            _completion_limit,
            _number,
            normalize_messages,
            request_tools,
        )

        sources = []
        messages = normalize_messages(req.get("messages"), images=sources)
        tools, names = request_tools(req, messages=messages)
        choice = req.get("tool_choice") or req.get("function_call")
        if isinstance(choice, dict):
            choice = choice.get("type", "function")
        required = choice in ("required", "any", "tool", "function")
        template = req.get("chat_template_kwargs") or {}
        if not isinstance(template, dict):
            raise RequestError(400, "chat_template_kwargs must be an object")
        effort = req.get(
            "reasoning_effort",
            template.get("enable_thinking", self.args.reasoning_effort),
        )
        try:
            ids, image = self.encode(
                messages,
                effort,
                sources,
                tools=tools,
                public_only=req.get("_remote_image_client", False),
                gone=gone,
            )
        except (OSError, TypeError, ValueError, KeyError, RecursionError) as exc:
            raise RequestError(400, str(exc)) from exc
        if required and self.tok.open_thought(ids):
            ids.append(self.tok.special[CLOSE])
        if len(ids) >= self.context:
            raise RequestError(
                400, "request exceeds context", "exceed_context_size_error"
            )
        cache = (
            self.cache is not None
            and image is None
            and req.get("cache_prompt", True) is not False
        )
        return {
            "ids": ids,
            "tool_names": names,
            "require_tool": required,
            "allow_thinking": self._thinking(effort),
            "image": image,
            "checkpoint_prefix": self._checkpoint(ids) if cache else None,
            "max_tokens": min(
                _completion_limit(req, self.args.max_tokens), self.context - len(ids)
            ),
            "temp": _number(req, "temperature", self.args.temp, low=0, high=2),
            "top_p": _number(req, "top_p", self.args.top_p, low=0, high=1),
            "top_k": _number(req, "top_k", self.args.top_k, low=0, integer=True),
            "min_p": _number(req, "min_p", self.args.min_p, low=0, high=1),
            "seed": _number(
                req,
                "seed",
                self.args.seed,
                low=-(1 << 63),
                high=(1 << 64) - 1,
                integer=True,
            ),
            "use_cache": cache,
        }

    def tokens(
        self,
        ids,
        *,
        use_cache=True,
        checkpoint_prefix=None,
        allow_thinking=True,
        **options,
    ):
        generate = (
            self.model.generate if self.args.device == "mlx" else self.model.stream
        )
        cache = self.cache if use_cache and options.get("image") is None else None
        if not allow_thinking or getattr(self.args, "no_thinking", False):
            options["blocked_token"] = self.tok.special[OPEN]
        steps = getattr(self.args, "draft_block_size", None)
        return generate(
            ids,
            chunk_size=self.chunk_size,
            eos_id=self.tok.eos,
            steps=steps or VERIFY_K,
            adaptive_draft=steps is None
            and not getattr(self.args, "no_adaptive", False),
            prompt_cache=cache,
            checkpoint_prefix=checkpoint_prefix if cache is not None else None,
            cache_end=self._stable_prefix_end(ids) if cache is not None else None,
            **options,
        )

    def run(self, job, emit, gone):
        from ..server import ClientGone, RequestError

        if gone():
            raise ClientGone()
        job = job.copy()
        required = job.pop("require_tool", False)
        if required:
            job["force_token"] = self.tok.special[CALL]
        job["gone"] = gone
        parser = OutputParser(
            self.tok,
            self.tok.open_thought(job["ids"]),
            tool_names=job.pop("tool_names"),
            allow_thinking=job["allow_thinking"],
        )
        called = False
        pending = []
        count, finish = 0, "length"
        with closing(self.tokens(**job)) as tokens:
            for count, token in enumerate(tokens, 1):
                if gone():
                    raise ClientGone()
                for kind, payload in parser.feed(token):
                    called |= kind == "tool"
                    if required and not called:
                        pending.append((kind, payload))
                        continue
                    for event in pending:
                        emit(*event)
                    pending.clear()
                    emit(kind, payload)
                if getattr(emit, "matched_stop", None) or token in self.tok.eos:
                    finish = "stop"
                    break
        if required and not called:
            raise RequestError(
                400, "tool_choice requires a valid call to a selected tool"
            )
        for event in parser.flush():
            emit(*event)
        n = len(job["ids"])
        return {
            "prompt_tokens": n,
            "completion_tokens": count,
            "total_tokens": n + count,
            "prompt_tokens_details": {"cached_tokens": self.model.stats.cached_tokens},
            "completion_tokens_details": {"reasoning_tokens": parser.thinking_tokens},
        }, "tool_calls" if called else finish

    def _encode_cli(self, messages, prompt):
        from ..vision_common import IMAGE_PLACEHOLDER

        images = getattr(self.args, "image", None)
        if getattr(self.args, "raw", False):
            if images:
                raise ValueError("images require chat formatting")
            return self.tok.encode(prompt), None
        if images:
            messages = [
                *messages[:-1],
                dict(messages[-1], content=IMAGE_PLACEHOLDER * len(images) + prompt),
            ]
        return self.encode(
            messages,
            getattr(self.args, "thinking", False) or self.args.reasoning_effort,
            images,
        )

    def stream_cli(self, messages, *, prompt=None):
        from ..runtime import Chunk

        args = self.args
        ids, pixels = self._encode_cli(messages, prompt)
        if not ids or len(ids) >= self.context:
            raise ValueError("prompt must fit the model context")
        start = time.perf_counter()
        thinking = self._thinking(
            getattr(args, "thinking", False) or args.reasoning_effort
        )
        limit = args.max_tokens
        if thinking and not getattr(args, "_max_tokens_explicit", True):
            limit = max(limit, 2048)
        parser = OutputParser(
            self.tok, self.tok.open_thought(ids), allow_thinking=thinking
        )
        finish = "length"
        parts, reasoning, calls = [], [], []
        as_json = getattr(args, "json", False)
        with closing(
            self.tokens(
                ids,
                image=pixels,
                allow_thinking=thinking,
                checkpoint_prefix=self._checkpoint(ids),
                max_tokens=min(limit, self.context - len(ids)),
                temp=args.temp,
                min_p=args.min_p,
                top_p=args.top_p,
                top_k=args.top_k,
                seed=args.seed,
            )
        ) as tokens:
            for token in tokens:
                if token in self.tok.eos:
                    finish = "stop"
                    break
                visible = []
                for kind, payload in parser.feed(token):
                    if kind == "content":
                        parts.append(payload)
                        visible.append(payload)
                    elif kind == "reasoning":
                        if as_json:
                            reasoning.append(payload)
                        else:
                            visible.append(payload)
                    elif as_json:
                        calls.append(payload)
                    else:
                        visible.append(json.dumps(payload, ensure_ascii=False))
                yield Chunk(text="".join(visible), token_ids=[token])
        stats = self.model.stats
        elapsed = time.perf_counter() - start - stats.prefill_seconds
        yield Chunk(
            text="",
            finish_reason="tool_calls" if calls else finish,
            prompt_tokens=len(ids),
            generation_tokens=stats.generated,
            prompt_tps=(len(ids) - stats.cached_tokens)
            / max(stats.prefill_seconds, 1e-9),
            generation_tps=max(0, stats.generated - 1) / max(elapsed, 1e-9),
            tokens_per_check=1 + stats.accepted / stats.blocks
            if stats.blocks
            else None,
            stats={
                **stats.streaming_stats(),
                "cached_tokens": stats.cached_tokens,
                "accepted": stats.accepted,
                "proposed": stats.proposed,
                "assistant_content": "".join(parts),
                "reasoning_content": "".join(reasoning),
                "tool_calls": calls,
            },
        )
