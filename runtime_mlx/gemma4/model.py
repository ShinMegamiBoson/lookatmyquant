"""Apple silicon inference for Gemma 4, with one global byte-bounded expert LRU."""

import logging
import os
import subprocess
from collections import OrderedDict
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from ..mistral5.cache import expert_window
from ..mistral5.model import _Arena, _blocks, _open, _read_into
from . import DRAFTER_VARIANTS, TRELLIS_RATES, VERIFY_K
from . import metal_kernels as metal
from .bundle import resolve_preset
from .cache import CHUNK, GenerationStats, KVCache, snapshot
from .layout import (
    TextConfig,
    cache_limit,
    packed_matrix,
    read_manifest,
)


def _mlx_cache_limit(resident: bool) -> int | None:
    override = os.getenv("LAMQ_MLX_CACHE_MB")
    if override is not None:
        mb = int(override)
        return None if mb < 0 else mb << 20
    if (
        not resident
        or mx.device_info().get("max_recommended_working_set_size", 0) <= 24 << 30
    ):
        return 256 << 20
    return None


@dataclass
class Output:
    logits: mx.array | None
    hidden: mx.array | None


class Weights:
    def __init__(self, folder, meta=None):
        self.meta = meta or read_manifest(folder)
        self.tensors = mx.load(Path(folder) / "weights.safetensors")
        self.packed = {
            name: packed_matrix(self.tensors, name, p)
            for name, p in self.meta["packed"].items()
        }
        # Reuse one FP32 affine scale/bias pair across all verify widths.
        # Keeping the input and the affine arithmetic in FP32 also avoids
        # different BF16 rounding between MLX vector and matrix kernels.
        for name, p in self.packed.items():
            if p["rate"] == "q4_g64":
                for field in ("scales", "biases"):
                    p[field + "_bf16"] = p[field]
                    p[field] = self.tensors[name + "." + field] = p[field].astype(
                        mx.float32
                    )
        self.signs = {}
        if "layer_types" in self.meta["config"]:
            c = self.config = TextConfig.from_dict(self.meta["config"])
            self.freq = {}
            for kind in set(c.layer_types):
                n = c.dim(kind)
                theta, frac = c.rope(kind)
                freq = np.zeros(n // 2, np.float32)
                width = int(frac * n // 2)
                freq[:width] = 1 / (
                    theta ** (np.arange(width, dtype=np.float32) * 2 / n)
                )
                self.freq[kind] = mx.array(freq)
            mx.eval(self.tensors, self.freq)

    def sign(self, n, seed):
        key = n, seed
        if key not in self.signs:
            self.signs[key] = metal.signs(n, seed)
        return self.signs[key]


class ExpertBank:
    def __init__(self, root, w, stack, preset, limit):
        self.c = w.config
        self.preset = preset if limit is None else "custom"
        self.resident = preset == "all" and limit is None
        self.limit = cache_limit(w.meta, preset, limit)
        self.tables = mx.stack([w.tensors["table." + r] for r in TRELLIS_RATES])
        self.desc, self.bits = metal.metadata(
            self.c.hidden_size, self.c.moe_intermediate_size
        )
        self.signs = {n: w.sign(n, 0) for n in self.bits}
        self.slabs = []
        self.directory = []
        self.files = []
        self.sizes = []
        self.file_offsets = []
        self.cache = None
        for i, layer in enumerate(w.meta["experts"]):
            path = root / f"experts/{i}.bin"
            directory = np.array(
                [[r["offset"] // 16, TRELLIS_RATES.index(r["rate"])] for r in layer],
                np.uint32,
            )
            if self.resident:
                data = mx.empty(path.stat().st_size // 4, mx.uint32)
                mx.eval(data)
                with path.open("rb") as f:
                    _read_into(f.fileno(), 0, data)
                self.slabs.append(data)
                self.directory.append(mx.array(directory))
            else:
                self.files.append(_open(stack, path, nocache=True))
                self.directory.append(directory)
                self.sizes.append([r["bytes"] for r in layer])
                self.file_offsets.append([r["offset"] for r in layer])
        if not self.resident:
            self.cache = _Arena(stack, self.limit, None, workers=8)
            sizes = [s for layer in self.sizes for s in layer]
            # A full LRU must coexist with one layer's unverified draft rows.
            # These pinned slots never count towards the admission budget.
            tail = VERIFY_K * self.c.top_k_experts
            extra = max(sum(sorted(layer)[-tail:]) for layer in self.sizes)
            working = max(
                max(map(sum, self.sizes)), min(sum(sizes), self.limit + extra)
            )
            self.cache.reserve(sizes, 1, min_bytes=working)
        mx.eval(self.tables, self.bits, self.desc, self.signs)

    def start_select(self, layer, ids, *, admit_prefix=None):
        # Reading the routes also fences the preceding layer's last slab read.
        # Flatten on the host. An MLX reshape queued here would also wait
        # for the independent dense branch submitted after the router.
        routes = np.asarray(ids).reshape(-1).tolist()
        active, _ = self.cache.prefetch(
            layer,
            self.files[layer],
            self.sizes[layer],
            routes,
            file_offsets=self.file_offsets[layer],
            admit_prefix=admit_prefix,
        )
        return active

    def finish_select(self, layer, active):
        # The arena finalizes all offsets before submitting reads. Build the
        # dispatch directory while the worker threads fill their slots.
        cache = self.cache
        current = self.directory[layer].copy()
        for e in active:
            current[e, 0] = _blocks(cache.offsets[layer, e])
        records = mx.array(current)
        if cache.jobs:
            cache.join()
        return cache.slab, records

    def select(self, layer, ids, *, admit_prefix=None):
        if self.resident:
            return self.slabs[layer], self.directory[layer]
        active = self.start_select(layer, ids, admit_prefix=admit_prefix)
        return self.finish_select(layer, active)

    def stats(self):
        return (
            self.cache.stats()
            if self.cache
            else {"resident_bytes": sum(x.nbytes for x in self.slabs)}
        )


class G4RuntimeMLX:
    def __init__(
        self,
        folder,
        preset="all",
        *,
        expert_cache_bytes=None,
        cache_gb=None,
        drafter=None,
        vision=None,
        vision_mode="auto",
        verify_files=False,
        elide=True,
    ):
        self.folder = Path(folder)
        self.cache_paths = (self.folder, self.folder / "experts")
        self.meta = read_manifest(self.folder, verify_files)
        if "experts" not in self.meta:
            raise ValueError("expected a Gemma 4 text tier")
        preset = resolve_preset(self.meta, preset, cache_gb=cache_gb)
        if cache_gb is not None:
            expert_cache_bytes = int(cache_gb * 1e9)
        self.stack = ExitStack()
        self.rows = OrderedDict()
        self.assistants = {}
        self.encoders = {}
        self.cache = self.runner = self.embedding = None
        self.closed = False
        self.drafter = drafter
        self.vision = vision
        self.vision_mode = vision_mode
        self.elide = elide
        self.stats = GenerationStats()
        self.ops = metal.Transformer()
        self.native_error = None
        try:
            limit = _mlx_cache_limit(preset == "all" and expert_cache_bytes is None)
            if limit is not None:
                previous = mx.set_cache_limit(limit)
                self.stack.callback(mx.set_cache_limit, previous)
            self.w = Weights(self.folder, self.meta)
            self.config = self.w.config
            self.fd = _open(
                self.stack, self.folder / "embed_bf16/embed.bin", nocache=True
            )
            self.bank = ExpertBank(
                self.folder, self.w, self.stack, preset, expert_cache_bytes
            )
            if drafter:
                self.assistant(drafter)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.runner:
            self.runner.close()
        self.stack.close()
        self.assistants.clear()
        self.encoders.clear()
        self.rows.clear()
        self.cache = self.w = self.bank = self.runner = self.embedding = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def assistant(self, variant=DRAFTER_VARIANTS[0]):
        if variant not in self.assistants:
            path = (
                self.folder.parent.parent / "shared/assistant_packed" / variant
                if variant in DRAFTER_VARIANTS
                else Path(variant)
            )
            meta = read_manifest(path, assistant_for=self.config)
            self.assistants[variant] = Weights(path, meta)
        return self.assistants[variant]

    def image_features(self, pixels, positions, variant="bf16", mode=None):
        from . import VISION_VARIANTS
        from .vision import Vision

        path = (
            self.folder.parent.parent / "shared/vision_packed" / variant
            if variant in VISION_VARIANTS
            else Path(variant)
        )
        key = path, mode or self.vision_mode
        if key not in self.encoders:
            self.encoders[key] = Vision(*key)
        return self.encoders[key](pixels, positions)

    def check_ids(self, ids):
        if any(not 0 <= token < self.config.vocab_size for token in ids):
            raise ValueError("embedding token out of range")

    def row_bytes(self, ids):
        self.check_ids(ids)
        width = 2 * self.config.hidden_size
        if self.embedding is not None:
            return np.asarray(self.embedding.view(mx.uint16))[list(ids)].tobytes()
        rows = []
        for token in ids:
            row = self.rows.pop(token, None)
            if row is None:
                row = os.pread(self.fd, width, token * width)
                if len(row) != width:
                    raise EOFError("short embedding row")
            self.rows[token] = row
            if len(self.rows) > 4096:
                self.rows.popitem(last=False)
            rows.append(row)
        return b"".join(rows)

    def embed(self, ids):
        if self.embedding is not None:
            self.check_ids(ids)
            x = self.embedding[mx.array(ids)]
        else:
            raw = np.frombuffer(self.row_bytes(ids), np.uint16).reshape(
                -1, self.config.hidden_size
            )
            x = mx.array(raw).view(mx.bfloat16)
        return x * mx.array(self.config.hidden_size**0.5, mx.bfloat16)

    def reset(self, capacity):
        if not 0 < capacity <= self.config.max_position_embeddings:
            raise ValueError("invalid context capacity")
        if self.cache is not None and capacity <= self.cache.capacity:
            self.cache.seek(0)
            return
        if self.cache is not None:
            if self.runner is not None:
                self.runner.retire()
            self.cache = None
            mx.clear_cache()
        self.cache = KVCache(self.config, capacity)

    def _native(self, method, *args):
        if self.native_error or (not self.bank.resident and method != "draft"):
            return None
        from .native_m4 import Runner, supported

        if not supported():
            return None
        try:
            if self.runner is None:
                self.runner = Runner(self)
            return getattr(self.runner, method)(self, *args)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            # The cursor advances only after a successful replay. MLX can
            # overwrite any partial tail from the same absolute position.
            self.native_error = str(exc)
            logging.getLogger(__name__).warning(
                "Gemma 4 Metal 4 unavailable, using MLX: %s", exc
            )
            if self.runner:
                self.runner.close()
                self.runner = None
            self.embedding = None
            return None

    def block(
        self,
        ids,
        *,
        native=True,
        prefill=False,
        speculative=False,
        skip=False,
        embeds=None,
        images=None,
        hidden_only=False,
    ):
        cache = self.cache
        t = len(ids)
        if not 0 < t <= CHUNK or cache.length + t > cache.capacity:
            raise ValueError("bad block length or cache overflow")
        cache.writable()
        if (
            native
            and not prefill
            and t <= VERIFY_K + 1
            and embeds is None
            and images is None
        ):
            out = self._native("step", ids)
            if out is not None:
                cache.seek(cache.length + t)
                return out
        x = self.embed(ids) if embeds is None else embeds
        return self._forward(
            x, t, prefill, skip, images, hidden_only, speculative=speculative
        )

    def _forward(
        self,
        x,
        t,
        prefill,
        skip,
        images,
        hidden_only,
        *,
        chunks=None,
        gone=None,
        speculative=False,
    ):
        cache = self.cache
        h, z = self.ops.forward(
            self.w,
            x,
            t,
            cache,
            bank=self.bank,
            images=images,
            # The assistant reads the last hidden row and shared KV. All KV
            # rows are already written before elision. Use the same final-row
            # reduction with and without a drafter so greedy starts identically.
            elide=prefill and self.elide,
            skip=skip,
            chunks=chunks,
            gone=gone,
            speculative=speculative,
        )
        if skip:
            mx.eval(list(cache.cache.values()))
            out = Output(None, None)
        else:
            if prefill:
                z, h = z[-1:], h[-1:]
            logits = None if hidden_only else self.ops.head(self.w, z, len(z))
            mx.eval(h, [] if hidden_only else logits, list(cache.cache.values()))
            out = Output(logits, h)
        cache.seek(cache.length + t)
        return out

    def prefill(
        self,
        ids,
        capacity,
        *,
        chunk_size=CHUNK,
        prompt_cache=None,
        checkpoint_prefix=None,
        cache_end=None,
        image=None,
        gone=None,
    ):
        from .generation import check_cancelled
        from .vision import encode_images, insert_images

        check_cancelled(gone)
        ids = list(map(int, ids))
        if not ids or len(ids) > capacity or chunk_size < 1:
            raise ValueError("invalid prompt or context")
        self.reset(capacity)
        spans, images = [], None
        if image is not None:
            prompt_cache = None
            spans, images = encode_images(self, len(ids), image, gone)
        start = 0
        checkpoints = {}
        if prompt_cache is not None:
            start, prefix = prompt_cache.match(ids, (self, False, chunk_size))
            if prefix:
                h = self.cache.restore(prefix, start)
                del prefix
                if start == len(ids):
                    out = Output(self.ops.head(self.w, h, 1), h)
                    mx.eval(out.logits)
            for n in (checkpoint_prefix, len(ids) if cache_end is None else cache_end):
                if n and start < n <= len(ids):
                    size = self.cache.prefix_nbytes(n)
                    tier = prompt_cache.checkpoint(n, size)
                    if tier:
                        checkpoints[n] = tier
        self.stats.cached_tokens = start
        micro = min(chunk_size, CHUNK)
        window = micro if self.bank.resident else expert_window(micro, self.bank.cache)
        for end in sorted({*checkpoints, len(ids)}):
            while start < end:
                check_cancelled(gone)
                chunks = []
                stop = start
                while stop < min(start + window, end):
                    right = min(stop + micro, end)
                    for left, boundary, _ in spans:
                        if left < right < boundary:
                            right = left if stop < left else boundary
                            break
                    if chunks and right - start > window:
                        break
                    chunks.append((stop - start, right - start))
                    stop = right
                tokens = ids[start:stop]
                embeds = None
                if spans:
                    parts = [
                        insert_images(self, tokens[a:b], start + a, spans)
                        for a, b in chunks
                    ]
                    embeds = mx.concatenate(parts) if len(parts) > 1 else parts[0]
                skip, hidden_only = stop != end, stop != len(ids)
                if len(chunks) == 1:
                    out = self.block(
                        tokens,
                        prefill=True,
                        skip=skip,
                        embeds=embeds,
                        images=images,
                        hidden_only=hidden_only,
                    )
                else:
                    self.cache.writable()
                    out = self._forward(
                        self.embed(tokens) if embeds is None else embeds,
                        len(tokens),
                        True,
                        skip,
                        images,
                        hidden_only,
                        chunks=chunks,
                        gone=gone,
                    )
                start = stop
            if end in checkpoints:
                check_cancelled(gone)
                prompt_cache.store(
                    ids[:end],
                    self.cache.prefix(out.hidden, compact=checkpoints[end] == "memory"),
                )
        return out

    def save_prefix(self, path, prefix):
        mx.save_safetensors(str(path), prefix.tensors())

    def load_prefix(self, path, length, draft):
        data = mx.load(path)
        return snapshot(
            {k[7:]: v for k, v in data.items() if k.startswith("target.")},
            data["hidden"],
        )

    def draft(self, token, hidden, n, *, variant=None, sampler=None, native=True):
        if not 1 <= n <= VERIFY_K or not 0 <= token < self.config.vocab_size:
            raise ValueError("invalid assistant width or input token")
        w = self.assistant(variant or self.drafter or DRAFTER_VARIANTS[0])
        if native and (sampler is None or sampler.greedy):
            result = self._native("draft", w, token, hidden, n)
            # A greedy mask changes the sequence only if a winner is blocked.
            # Drafting reads the target KV without advancing it, so in that
            # case we can recompute the proposals with the mask below.
            if result is not None and (
                sampler is None or sampler.blocked not in result[0]
            ):
                return result
        from .generation import ProposalProbabilities

        sampled = sampler is not None and not sampler.greedy
        tokens, scores = [], ProposalProbabilities() if sampled else []
        for _ in range(n):
            pair = mx.concatenate([self.embed([token]), hidden], axis=-1)
            hidden, z = self.ops.forward(w, pair, 1, self.cache)
            logits = self.ops.head(w, z, 1)
            if sampled:
                p = sampler.distribution(logits[0])
                token = sampler.sample(p)
                scores.append(p)
            else:
                token = (
                    sampler.draw(logits[0])
                    if sampler
                    else int(mx.argmax(logits).item())
                )
                scores.append(logits)
            tokens.append(token)
        return tokens, scores if sampled else mx.concatenate(scores, 0)

    prefill_tokens = prefill

    def verify_tokens(self, ids):
        return self.block(ids, speculative=not self.bank.resident and len(ids) > 1)

    def generate(self, ids, **options):
        from .generation import stream_tokens

        return stream_tokens(self, ids, **options)
