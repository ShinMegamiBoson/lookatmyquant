"""Single-stream packed Nano inference with CUDA graph replay and prompt reuse."""

import math
import time
from contextlib import nullcontext
from pathlib import Path
from random import Random

import torch

from runtime_mlx.mistral5.cache import (
    MIXER_CHUNK,
    GenerationStats,
    Prefix,
    expert_window,
    prompt_spans,
)

from .cuda_graph import BatchState, FastDecodeEngine, Sequence
from .mtp import VERIFY_K, SpecDecoder, load_mtp, sample_logits
from .packed_runtime import M5PackedRuntime


class M5RuntimeCUDA:
    def __init__(self, model, *, mtp=None, vision=None, vision_mode="offload"):
        self.model, self.mtp = model, mtp
        self.device, self.config = model.device, model.config
        self.vision = Path(vision) if vision else None
        self.vision_mode = vision_mode
        self.vision_weights = None

    def image_prompt(self, ids, images):
        from .pack_layers import read_json
        from .vision import load_vision, vision_forward

        if self.vision is None:
            raise ValueError("a Pixtral vision companion is required")
        c = read_json(self.vision / "manifest.json")["config"]
        device = "cpu" if self.vision_mode == "cpu" else self.device
        weights = self.vision_weights or load_vision(self.vision, device)
        if self.vision_mode in ("resident", "cpu"):
            self.vision_weights = weights
        features = torch.cat(
            [
                vision_forward(
                    weights,
                    c,
                    torch.as_tensor(image, device=device, dtype=torch.bfloat16),
                )
                for image in images
            ],
            dim=1,
        )
        tokens = torch.as_tensor(ids)[None]
        x = self.model.embed(tokens)
        mask = tokens[0] == c["image_token_id"]
        if features.shape != (1, int(mask.sum()), self.config.dim):
            raise ValueError("expected one image token per projected patch")
        x[:, mask] = features.to(x)
        return x

    @staticmethod
    def save_prefix(path, snapshot):
        from safetensors.torch import save_file

        data = snapshot.tensors()
        for name, state in (("target", snapshot.target), ("draft", snapshot.draft)):
            if state is not None:
                for k in state.kv:
                    data[name + ".kv." + k] = data.pop(name + "." + k)
        save_file({k: v.contiguous() for k, v in data.items()}, path)

    def load_prefix(self, path, length, speculative):
        from safetensors.torch import load_file

        data = load_file(path, device=str(self.device))

        def restore(name, n):
            state = BatchState(1, n, self.device)
            state.cursor.fill_(n)
            state.position = n
            for k, v in Prefix.unpack(data, name).items():
                if k.startswith("kv."):
                    k = k[3:]
                    state.kv.add(k)
                state.cache[k] = v
            return state

        return Prefix(
            restore("target", length),
            data["hidden"],
            restore("draft", length - 1) if speculative else None,
        )

    @torch.no_grad()
    def prefill_prompt(
        self,
        prompt,
        engine,
        *,
        draft=None,
        prompt_cache=None,
        checkpoint_prefix: int | None = None,
        image=None,
        chunk_size=512,
    ):
        if not len(prompt) or len(prompt) > engine.capacity:
            raise ValueError("invalid prompt length")
        cached, snapshot = 0, None
        if image is not None:
            prompt_cache = None
        if prompt_cache is not None:
            cached, snapshot = prompt_cache.match(
                prompt, (self, draft is not None, chunk_size)
            )
        engine.graphs.clear()
        engine.active = [Sequence(0, len(prompt), Random())]
        engine.state = state = BatchState(1, engine.capacity, self.device)
        last = None
        if snapshot is not None:
            state.restore_prefix(snapshot.target)
            if draft is not None:
                draft.state.restore_prefix(snapshot.draft)
            last = snapshot.hidden
        features = self.image_prompt(prompt, image) if image is not None else None
        state.mixer_chunk = min(chunk_size, MIXER_CHUNK)
        checkpoint = checkpoint_prefix if prompt_cache is not None else None
        window = expert_window(chunk_size, self.model.cache)
        for start, end in prompt_spans(prompt, cached, window, checkpoint=checkpoint):
            state.visible = end
            x = (
                self.model.embed(torch.as_tensor(prompt[start:end])[None])
                if features is None
                else features[:, start:end]
            )
            h = self.model.run_embeddings(x, state)
            if draft is not None and end > 1:
                draft.state.visible = end - 1
                if last is None:
                    draft.head(x[:, 1:], h[:, :-1], draft.state)
                else:
                    draft.head(x, torch.cat([last, h[:, :-1]], dim=1), draft.state)
                draft.state.visible = None
            last = h[:, -1:].clone()
            if prompt_cache is not None and end in (checkpoint, len(prompt)):
                prompt_cache.store(
                    prompt[:end],
                    Prefix(
                        state.snapshot(),
                        last.clone(),
                        draft.state.snapshot() if draft is not None else None,
                    ),
                )
        state.visible = None
        return last, cached

    @torch.no_grad()
    def generate(
        self,
        prompt,
        max_tokens,
        *,
        eos_id=None,
        image=None,
        temp=0.0,
        min_p=0.005,
        top_p=1.0,
        top_k=0,
        seed=None,
        prompt_cache=None,
        checkpoint_prefix: int | None = None,
        chunk_size=512,
    ):
        if temp < 0 or not math.isfinite(temp) or not 0 <= min_p <= 1:
            raise ValueError("invalid temperature or min_p")
        if not 0 < top_p <= 1 or type(top_k) is not int or top_k < 0:
            raise ValueError("expected 0 < top_p <= 1 and nonnegative integer top_k")
        capacity = len(prompt) + max_tokens
        if max_tokens <= 0 or capacity > self.config.max_position_embeddings:
            raise ValueError("invalid generation length")
        with (
            torch.cuda.device(self.device)
            if self.device.type == "cuda"
            else nullcontext()
        ):
            start = time.perf_counter()
            self.stats = stats = GenerationStats(prompt_tokens=len(prompt))
            engine = FastDecodeEngine(self.model, capacity)
            spec = (
                SpecDecoder(
                    engine,
                    self.mtp,
                    temperature=temp,
                    min_p=min_p,
                    top_p=top_p,
                    top_k=top_k,
                    seed=seed,
                )
                if self.mtp is not None
                else None
            )
            h, stats.cached_tokens = self.prefill_prompt(
                prompt,
                engine,
                draft=spec.draft if spec else None,
                prompt_cache=prompt_cache,
                checkpoint_prefix=checkpoint_prefix,
                image=image,
                chunk_size=chunk_size,
            )
            rng = spec.rng if spec else Random(seed)
            token = int(
                sample_logits(
                    self.model.logits(h)[:, 0], [rng], temp, min_p, top_p, top_k
                ).item()
            )
            if spec:
                spec.root, spec.hidden = token, h
            stats.prefill_seconds = time.perf_counter() - start
            while stats.generated < max_tokens:
                start = time.perf_counter()
                # Keep the short tail on the ordinary decode path. A terminal
                # root needs no new graph capture, draft or target projection.
                remaining = max_tokens - stats.generated
                if spec and remaining > VERIFY_K and token != eos_id:
                    produced = spec.block(remaining=remaining, eos_id=eos_id)
                    token = spec.root
                    stats.blocks, stats.accepted = spec.blocks, spec.accepted
                    stats.proposed = spec.proposed
                else:
                    produced = [token]
                    if token != eos_id and stats.generated + 1 < max_tokens:
                        token = int(
                            sample_logits(
                                engine._forward([[token]])[0][:, 0],
                                [rng],
                                temp,
                                min_p,
                                top_p,
                                top_k,
                            ).item()
                        )
                stats.decode_seconds += time.perf_counter() - start
                for item in produced:
                    stats.generated += 1
                    yield item
                    if item == eos_id or stats.generated == max_tokens:
                        return

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.vision_weights = self.mtp = None
        self.model.close()


def load_tier(
    path,
    *,
    device="cuda",
    preset="all",
    cache_bytes=None,
    mtp=None,
    mtp_variant="mtp_rtr2",
    vision=None,
    vision_mode="offload",
):
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("PyTorch could not find an NVIDIA CUDA device")
    with torch.cuda.device(device) if str(device).startswith("cuda") else nullcontext():
        model = M5PackedRuntime(
            path, device=device, preset=preset, cache_bytes=cache_bytes
        )
        try:
            head = load_mtp(model, mtp_variant, mtp) if mtp else None
            runtime = M5RuntimeCUDA(
                model, mtp=head, vision=vision, vision_mode=vision_mode
            )
            runtime.cache_paths = [Path(path)]
            if mtp:
                root = Path(mtp)
                runtime.cache_paths.append(
                    root
                    if (root / "dense.safetensors").is_file()
                    else root / mtp_variant
                )
            return runtime
        except BaseException:
            model.close()
            raise
