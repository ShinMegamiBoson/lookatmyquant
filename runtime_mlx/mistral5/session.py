"""One tokenizer, decoder and local prefix cache per CLI or server session."""

import codecs
import json
import time
from contextlib import closing

from .bundle import load_model
from .cache import PromptCache
from .tokenizer import OutputParser, Tekken


class NanoSession:
    def __init__(self, path, args):
        self.args = args
        if getattr(args, "prompt_cache_dir", None):
            raise ValueError("Nano supports in-memory prompt snapshots only")
        count = getattr(args, "prompt_cache", None)
        count = 4 if count is None else count
        budget = getattr(args, "prompt_cache_gb", 1.0)
        self.cache = (
            PromptCache(count, int(budget * (1 << 30)))
            if (count and budget and not getattr(args, "no_prefix_cache", False))
            else None
        )
        params = json.loads((path / "params.json").read_bytes())
        self.vision_config = params.get("vision_encoder")
        self.context = getattr(args, "context", params["max_position_embeddings"])
        if self.context > params["max_position_embeddings"]:
            raise ValueError("context exceeds the model limit")
        self.chunk_size = args.prefill_chunk if (args.prefill_chunk or 0) > 0 else 512
        self.tok = Tekken(path)
        self.model = load_model(path, args)

    def clear(self):
        if self.cache:
            self.cache.clear()

    def close(self):
        self.clear()
        self.model.close()

    def encode(self, messages, effort, sources=(), *, public_only=False, gone=None):
        if not sources:
            return self.tok.chat(messages, effort), None
        from PIL import Image

        from ..server import ClientGone
        from ..vision_common import VisionContextError
        from .vision import prepare_image

        if self.model.vision is None or self.vision_config is None:
            raise ValueError(
                "image input requires a Pixtral companion (--vision auto or a local path)"
            )
        # Tokenize once with one sentinel per image. Each image needs at least
        # one patch and an end marker. Reserve one token for the completion.
        sources = list(sources)
        layout = self.tok.chat(messages, effort, image_tokens=[(None,)] * len(sources))
        spare = self.context - 1 - len(layout) - len(sources)
        if spare < 0:
            raise VisionContextError("images exceed the available context")
        pixel_budget = Image.MAX_IMAGE_PIXELS
        ids, pixels = [], []
        images = iter(sources)
        for token in layout:
            if token is not None:
                ids.append(token)
                continue
            if gone is not None and gone():
                raise ClientGone()
            grid, image = prepare_image(
                next(images),
                self.vision_config,
                public_only=public_only,
                visual_budget=spare + 2,
                pixel_budget=pixel_budget,
            )
            spare -= len(grid) - 2
            if pixel_budget is not None:
                pixel_budget -= image.shape[-2] * image.shape[-1]
            ids.extend(grid)
            pixels.append(image)
        return ids, pixels

    def prepare(self, req, *, gone=None):
        from ..server import RequestError, _number, normalize_messages
        from ..vision_common import VisionContextError

        images = []
        messages = normalize_messages(req.get("messages"), images=images)
        if req.get("tools") or any(m.get("tool_calls") for m in messages):
            raise RequestError(
                400, "Nano supports system, user and assistant text or image turns"
            )
        if _number(req, "top_p", 1.0, low=0, high=1) != 1 or _number(
            req, "top_k", 0, low=0, integer=True
        ):
            raise RequestError(400, "Nano supports temperature and min_p sampling")
        effort = req.get("reasoning_effort")
        if effort is None:
            effort = self.args.reasoning_effort
        if getattr(self.args, "no_thinking", False):
            effort = "low"
        try:
            ids, pixels = self.encode(
                messages,
                effort,
                images,
                public_only=req.get("_remote_image_client", False),
                gone=gone,
            )
        except VisionContextError as exc:
            raise RequestError(400, str(exc), "exceed_context_size_error") from exc
        except (ValueError, OSError) as exc:
            raise RequestError(400, str(exc)) from exc
        if len(ids) >= self.context:
            raise RequestError(
                400, "request exceeds context", "exceed_context_size_error"
            )
        limit = _number(req, "max_completion_tokens", None, low=1, integer=True)
        if limit is None:
            limit = _number(
                req, "max_tokens", self.args.max_tokens, low=1, integer=True
            )
        return {
            "ids": ids,
            "image": pixels,
            "max_tokens": min(self.context - len(ids), limit),
            "temp": _number(req, "temperature", self.args.temp, low=0, high=2),
            "min_p": _number(req, "min_p", self.args.min_p, low=0, high=1),
            "seed": _number(
                req,
                "seed",
                self.args.seed,
                low=-(1 << 63),
                high=(1 << 64) - 1,
                integer=True,
            ),
            "use_cache": req.get("cache_prompt", True) is not False,
        }

    def tokens(self, ids, *, use_cache=True, **options):
        return self.model.generate(
            ids,
            **options,
            eos_id=self.tok.eos,
            chunk_size=self.chunk_size,
            prompt_cache=self.cache if use_cache else None,
        )

    def run(self, job, emit, gone):
        from ..server import ClientGone

        if gone():
            raise ClientGone()
        if job.get("image") is not None:
            # HTTP handlers supply the disconnect check at run time. Stop
            # between vision forwards even if preparation had no callback.
            images = job["image"]

            def live_images():
                for image in images:
                    if gone():
                        raise ClientGone()
                    yield image

            job = {**job, "image": live_images()}
        parser = OutputParser(self.tok)
        count, finish = 0, "length"
        with closing(self.tokens(**job)) as tokens:
            for count, token in enumerate(tokens, 1):
                if gone():
                    raise ClientGone()
                for event in parser.feed(token):
                    emit(*event)
                if token == self.tok.eos:
                    finish = "stop"
                    break
        for event in parser.feed(self.tok.eos):
            emit(*event)
        n = len(job["ids"])
        return {
            "prompt_tokens": n,
            "completion_tokens": count,
            "total_tokens": n + count,
            "prompt_tokens_details": {"cached_tokens": self.model.stats.cached_tokens},
            "completion_tokens_details": {"reasoning_tokens": parser.thinking_tokens},
        }, finish

    def _encode_cli(self, messages, prompt):
        args = self.args
        images = getattr(args, "image", None)
        if getattr(args, "raw", False):
            if images:
                raise ValueError("--image requires chat formatting")
            return self.tok.encode(prompt), None
        if images:
            from ..vision_common import IMAGE_PLACEHOLDER

            messages = [
                *messages[:-1],
                dict(messages[-1], content=IMAGE_PLACEHOLDER * len(images) + prompt),
            ]
        return self.encode(messages, args.reasoning_effort, images)

    def benchmark(self, load_seconds):
        args = self.args
        ids, pixels = args.tokens, None
        if ids is None:
            ids, pixels = self._encode_cli(
                [{"role": "user", "content": args.prompt}], args.prompt
            )
        elif getattr(args, "image", None):
            raise ValueError("--image requires a text prompt")
        if not ids or len(ids) + args.max_tokens > self.context:
            raise ValueError("prompt and generation must fit the Nano context")
        start = time.perf_counter()
        with closing(
            self.tokens(
                ids,
                use_cache=False,
                image=pixels,
                max_tokens=args.max_tokens,
                temp=args.temp,
                min_p=args.min_p,
                seed=args.seed,
            )
        ) as tokens:
            first = next(tokens)
            ready = time.perf_counter()
            output = [first, *tokens]
        elapsed = time.perf_counter() - ready
        stats = self.model.stats
        return {
            "engine": args.device,
            "preset": args.preset,
            "prompt_tokens": ids,
            "generated_tokens": output,
            "text": self.tok.decode(output),
            "load_seconds": load_seconds,
            "prefill_seconds": stats.prefill_seconds,
            "time_to_first_token_seconds": ready - start,
            "decode_tokens_per_second": (len(output) - 1) / elapsed
            if elapsed and len(output) > 1
            else None,
            "accepted": stats.accepted,
            "proposed": stats.proposed,
        }

    def stream_cli(self, messages, *, prompt=None):
        from ..runtime import Chunk

        args = self.args
        ids, pixels = self._encode_cli(messages, prompt)
        if not ids or len(ids) >= self.context:
            raise ValueError("prompt must be nonempty and fit the model context")
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        start = time.perf_counter()
        history = [] if args.command == "chat" else None
        finish = "length"
        with closing(
            self.tokens(
                ids,
                image=pixels,
                max_tokens=min(args.max_tokens, self.context - len(ids)),
                temp=args.temp,
                min_p=args.min_p,
                seed=args.seed,
            )
        ) as tokens:
            for token in tokens:
                if token == self.tok.eos:
                    finish = "stop"
                    break
                if history is not None:
                    history.append(token)
                yield Chunk(
                    text=decoder.decode(self.tok.chunk(token)), token_ids=[token]
                )
        stats = self.model.stats
        elapsed = time.perf_counter() - start - stats.prefill_seconds
        yield Chunk(
            text=decoder.decode(b"", final=True),
            finish_reason=finish,
            prompt_tokens=len(ids),
            generation_tokens=stats.generated,
            prompt_tps=(len(ids) - stats.cached_tokens)
            / max(stats.prefill_seconds, 1e-9),
            generation_tps=max(0, stats.generated - 1) / max(elapsed, 1e-9),
            tokens_per_check=(1 + stats.accepted / stats.blocks)
            if stats.blocks
            else None,
            stats={
                "cached_tokens": stats.cached_tokens,
                "memory_preset": (
                    f"{args.cache_gb:g} GB"
                    if getattr(args, "cache_gb", None) is not None
                    else args.preset
                ),
                "accepted": stats.accepted,
                "proposed": stats.proposed,
                **(
                    {"assistant_content": self.tok.parse(history).final}
                    if history is not None
                    else {}
                ),
            },
        )
