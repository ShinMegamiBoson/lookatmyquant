"""Resident and demand-paged Gemma 4 with replayable target verification."""

import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from functools import wraps
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from runtime_mlx.gemma4 import DRAFTER_VARIANTS as DRAFTERS
from runtime_mlx.gemma4 import EOS, FULL, SLIDING, TRELLIS_RATES, VERIFY_K
from runtime_mlx.gemma4.bundle import resolve_preset
from runtime_mlx.gemma4.cache import CHUNK as PREFILL_CHUNK
from runtime_mlx.gemma4.cache import GenerationStats, snapshot
from runtime_mlx.gemma4.generation import check_cancelled, stream_tokens
from runtime_mlx.gemma4.layout import (
    cache_limit,
    packed_matrix,
    read_manifest,
    validate_assistant,
)

from ..file_io import READ_ONLY, pread
from . import codecs as codec
from . import kernels
from .arch import Output, TextModel, attention, cast, geglu, inv_freq
from .assistant import draw, verify
from .vision import Vision


def _on_device(method):
    """Triton launches on the calling thread's current CUDA device."""

    @wraps(method)
    def run(self, *args, **kwargs):
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                return method(self, *args, **kwargs)
        return method(self, *args, **kwargs)

    return run


def _read(fd, offset, size, dtype):
    buf = bytearray()
    while len(buf) < size:
        chunk = pread(fd, min(size - len(buf), 1 << 28), offset + len(buf))
        if not chunk:
            raise EOFError("short read from packed model")
        buf.extend(chunk)
    return torch.frombuffer(buf, dtype=dtype)


class DiskRows:
    def __init__(self, path, c, device, capacity=4096, *, dtype=None):
        self.dim = c.hidden_size
        self.count = c.vocab_size
        self.device = device
        self.dtype = dtype or kernels.compute_dtype(device)
        self.capacity = capacity
        if path.stat().st_size != self.dim * self.count * 2:
            raise ValueError("wrong embedding size")
        self.fd = os.open(path, READ_ONLY)
        self.rows = OrderedDict()

    def __call__(self, ids):
        values = []
        for token in ids.reshape(-1).tolist():
            if not 0 <= token < self.count:
                raise IndexError(token)
            row = self.rows.pop(token, None)
            if row is None:
                row = _read(self.fd, token * 2 * self.dim, 2 * self.dim, torch.bfloat16)
                row = cast(row, self.dtype)
            self.rows[token] = row
            if len(self.rows) > self.capacity:
                self.rows.popitem(last=False)
            values.append(row)
        return torch.stack(values).view(*ids.shape, self.dim).to(self.device)

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        self.rows.clear()


class ExpertBank:
    """A single byte-limited LRU across all layers. In-flight CUDA reads own their records."""

    def __init__(self, root, manifest, c, device, preset, limit, tensors):
        self.device = torch.device(device)
        self.c = c
        self.records = manifest["experts"]
        self.resident = preset == "all" and limit is None
        self.limit = cache_limit(manifest, preset, limit)
        self.used = self.hits = self.misses = self.read_bytes = 0
        self.cache = OrderedDict()
        self.fds = {}
        self.pool = None
        self.slabs = []
        self.ptrs = []
        self.rates = []
        self.files = []
        self.tables = torch.stack([tensors["table." + r] for r in TRELLIS_RATES])
        for i, layer in enumerate(self.records):
            path = root / f"experts/{i}.bin"
            self.files.append(path)
            end = path.stat().st_size
            self.rates.append(
                torch.tensor(
                    [TRELLIS_RATES.index(r["rate"]) for r in layer],
                    dtype=torch.int32,
                    device=device,
                )
            )
            if self.resident:
                with path.open("rb") as f:
                    slab = _read(f.fileno(), 0, end, torch.uint8).to(device)
                self.slabs.append(slab)
                self.ptrs.append(
                    torch.tensor(
                        [slab.data_ptr() + r["offset"] for r in layer],
                        dtype=torch.long,
                        device=device,
                    )
                )

    def record(self, i, e):
        return self._select(i, (e,))[e]

    def _select(self, i, experts):
        layer = self.records[i]
        if self.resident:
            return {
                e: self.slabs[i].narrow(0, layer[e]["offset"], layer[e]["bytes"])
                for e in experts
            }
        # Hold hits until both projections launch, even if a later miss evicts
        # them. Only positional file reads run on workers, never CUDA or the LRU.
        active = {}
        cold = []
        for e in experts:
            key = i, e
            if key in self.cache:
                active[e] = self.cache[key]
                self.cache.move_to_end(key)
                self.hits += 1
            else:
                cold.append(e)
        if not cold:
            return active
        if i not in self.fds:
            self.fds[i] = os.open(self.files[i], READ_ONLY)
        fd = self.fds[i]

        def read(e):
            rec = layer[e]
            return _read(fd, rec["offset"], rec["bytes"], torch.uint8)

        if len(cold) > 1:
            if self.pool is None:
                self.pool = ThreadPoolExecutor(max_workers=4)
            loaded = self.pool.map(read, cold)
        else:
            loaded = map(read, cold)
        for e, raw in zip(cold, loaded, strict=True):
            size = raw.numel()
            while self.cache and self.used + size > self.limit:
                self.used -= self.cache.popitem(last=False)[1].numel()
            active[e] = raw.to(self.device)
            self.read_bytes += size
            self.misses += 1
            if size <= self.limit:
                self.cache[i, e] = active[e]
                self.used += size
        return active

    def __call__(self, i, x, ids, weights, observer=None):
        c = self.c
        if x.is_cuda and c.hidden_size % 64 == 0 and c.moe_intermediate_size % 64 == 0:
            if self.resident:
                ptrs = self.ptrs[i]
            else:
                # Only the selected records survive until both projection launches.
                active = self._select(i, dict.fromkeys(ids.flatten().tolist()))
                ptrs = torch.tensor(
                    [
                        active[e].data_ptr() if e in active else 0
                        for e in range(c.num_experts)
                    ],
                    device=x.device,
                    dtype=torch.long,
                )
            return kernels.moe(
                x,
                ids,
                weights,
                ptrs,
                self.rates[i],
                self.tables,
                c.moe_intermediate_size,
            )
        out = torch.zeros_like(x)
        experts = ids.unique(sorted=True).tolist()
        active = self._select(i, experts)
        for e in experts:
            slot, tok = torch.where(ids.T == e)
            rate = self.records[i][e]["rate"]
            a, b = codec.unpack_record(
                active[e], c.hidden_size, c.moe_intermediate_size, rate
            )
            table = self.tables[TRELLIS_RATES.index(rate)]
            gate, up = F.linear(
                x[tok], codec.decode_dense_matrix(a, dtype=x.dtype, table=table)
            ).chunk(2, -1)
            y = F.linear(
                geglu(gate, up),
                codec.decode_dense_matrix(b, dtype=x.dtype, table=table),
            )
            out.index_add_(0, tok, (y * weights[tok, slot, None]).to(x.dtype))
        return out

    def stats(self, tokens):
        return {
            "hit_rate": self.hits / max(1, self.hits + self.misses),
            "read_mb_per_token": self.read_bytes / 1e6 / max(1, tokens),
            "cached_bytes": self.used,
            "hits": self.hits,
            "misses": self.misses,
        }

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()
            self.pool = None
        for fd in self.fds.values():
            os.close(fd)
        self.fds.clear()
        self.cache.clear()
        self.slabs.clear()
        self.ptrs.clear()
        self.rates.clear()
        self.tables = None
        self.used = 0


class PackedWeights:
    def __init__(self, root, device, meta=None, *, stream=False, dtype=None):
        self.meta = meta or read_manifest(root)
        self.device = torch.device(device)
        self.dtype = dtype or kernels.compute_dtype(device)
        self.tensors = load_file(
            str(Path(root) / "weights.safetensors"),
            device="cpu" if stream or self.dtype == torch.float16 else str(device),
        )
        if self.dtype == torch.float16:
            # Convert on the host so even affine scale loads avoid BF16 on
            # pre-Ampere devices. Codebooks and packed integer codes stay intact.
            for name, tensor in self.tensors.items():
                if tensor.dtype == torch.bfloat16:
                    tensor = cast(tensor, self.dtype)
                self.tensors[name] = tensor if stream else tensor.to(self.device)

    def packed(self, name):
        p = packed_matrix(self.tensors, name, self.meta["packed"][name])
        p = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in p.items()}
        table = self.tensors.get("table." + p["rate"])
        return p, table.to(self.device) if table is not None else None

    def __getitem__(self, name):
        if name in self.tensors:
            return self.tensors[name].to(self.device)
        p, table = self.packed(name)
        return codec.decode_dense_matrix(p, dtype=self.dtype, table=table).view(
            p.get("original_shape", p["shape"])
        )

    def linear(self, name, x):
        if name in self.tensors:
            return F.linear(x, self[name])
        p, table = self.packed(name)
        return kernels.dense(x, p, table)


class KVCache:
    """An absolute cursor and bounded sliding rings with room for rollback.

    The device cursor is also an input to the graph. Rejected writes are
    unreachable after rewind, even across a sliding-ring wrap.
    """

    CHUNK = PREFILL_CHUNK

    @classmethod
    def sliding_size(cls, c, capacity, image_tokens):
        # The entire image is written before its first query reads history.
        return min(
            capacity, c.sliding_window + max(cls.CHUNK, image_tokens) + VERIFY_K + 1
        )

    def __init__(self, c, batch, capacity, device, dtype=None, *, image_tokens=0):
        if not 0 < capacity <= c.max_position_embeddings:
            raise ValueError("invalid context capacity")
        self.c = c
        self.dtype = dtype or kernels.compute_dtype(device)
        self.length = 0
        self.capacity = capacity
        self.static = False
        self.ring_size = self.sliding_size(c, capacity, image_tokens)
        self.start = torch.zeros((), dtype=torch.long, device=device)
        self.layers = []
        self.last = {}
        self.slots = {}
        for i, kind in enumerate(c.layer_types):
            size = capacity if kind == FULL else self.ring_size
            heads = (
                c.num_global_key_value_heads if kind == FULL else c.num_key_value_heads
            )
            shape = (batch, heads, size, c.dim(kind))
            self.layers.append(
                tuple(
                    torch.zeros(shape, device=device, dtype=self.dtype)
                    for _ in range(2)
                )
            )
            self.last[kind] = i
            if size not in self.slots:
                self.slots[size] = torch.arange(size, device=device)

    def update(self, i, pos, k, v):
        keys, values = self.layers[i]
        size = keys.size(2)
        loc = pos[0] % size
        keys.index_copy_(2, loc, k)
        values.index_copy_(2, loc, v)
        # Eager prefill can slice by the host cursor without a device sync.
        # Replay must see new writes beyond the cursor at capture time.
        used = size if self.static else min(size, self.length + k.size(2))
        end = pos[:, -1:]
        key_pos = end - (end - self.slots[size][:used]) % size
        return keys[:, :, :used], values[:, :, :used], key_pos

    @torch.inference_mode()
    def seek(self, length):
        if length < 0 or length > self.capacity:
            raise ValueError("KV capacity exceeded")
        self.length = length
        self.start.fill_(length)

    def shared(self):
        out = {}
        for kind, i in self.last.items():
            keys, values = self.layers[i]
            start = (
                max(0, self.length - self.c.sliding_window - 1)
                if kind == SLIDING
                else 0
            )
            if self.length <= keys.size(2):
                out[kind] = (
                    keys[:, :, start : self.length],
                    values[:, :, start : self.length],
                )
            else:
                loc = torch.arange(start, self.length, device=keys.device) % keys.size(
                    2
                )
                out[kind] = (keys.index_select(2, loc), values.index_select(2, loc))
        return out


def _graph_constants(model, device):
    # A graph holds raw addresses. Pin cached tensors even if another
    # session closes and clears the process-wide lookup caches.
    c = model.config
    constants = [
        inv_freq(c.dim(kind), *c.rope(kind), device) for kind in set(c.layer_types)
    ]
    keys = {
        (p["shape"][1], p["seed"])
        for p in model.w.meta["packed"].values()
        if "seed" in p
    }
    constants.extend(codec.signs(n, seed, device) for n, seed in keys)
    return constants


class Graph:
    """Embedding disk reads happen before replay. The entire target runs inside it."""

    def __init__(self, model, cache, embeds):
        self.x = embeds.clone()
        # Share the device buffers and cursor, leaving eager prefill dynamic.
        cache = copy(cache)
        cache.static = True
        self.constants = _graph_constants(model, embeds.device)
        c = model.config
        self.constants.append(
            kernels.metadata(c.hidden_size, c.moe_intermediate_size, embeds.device)
        )
        self.constants.extend(
            codec.signs(n, 0, embeds.device)
            for n in (c.hidden_size, c.moe_intermediate_size)
        )
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=embeds.device)
        current = torch.cuda.current_stream(embeds.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                model.forward(embeds=self.x, cache=cache)
        current.wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            out = model.forward(embeds=self.x, cache=cache)
            self.hidden, self.logits = out.hidden, out.logits

    def __call__(self, embeds):
        self.x.copy_(embeds)
        self.graph.replay()
        # Keep past verifier outputs valid when the same graph is replayed.
        return Output(self.logits.clone(), self.hidden.clone(), {})


class _DraftGraph:
    """Replay one assistant step, keeping the two true KV lengths.

    Padding KV to the graph capacity changes the BF16 attention reduction
    for some lengths. Capture the five fixed-shape regions on either side of
    the four attention calls. KV and the device cursor stay fixed for K steps.
    """

    def __init__(self, assistant, cache, pair, shared):
        self.constants = _graph_constants(assistant, pair.device)
        self.x = pair.clone()
        self.stages = []
        self.boundaries = []
        position = cache.start.view(1, 1)

        def run(attend):
            return assistant.forward(embeds=self.x, shared=attend, position=position)

        def begin():
            graph = torch.cuda.CUDAGraph()
            self.stages.append(graph)
            graph.capture_begin()

        def split(kind, q):
            self.stages[-1].capture_end()
            buf = q.new_empty((1, 1, q.size(1) * q.size(-1)))
            self.boundaries.append((kind, q, buf))
            begin()
            return buf

        stream = torch.cuda.Stream(device=pair.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                run(lambda kind, q: attention(q, *shared[kind], None))
            begin()
            try:
                output = run(split)
                self.logits, self.hidden = output.logits, output.hidden
            finally:
                if torch.cuda.is_current_stream_capturing():
                    self.stages[-1].capture_end()
        torch.cuda.current_stream().wait_stream(stream)

    def __call__(self, pair, shared):
        self.x.copy_(pair)
        for graph, (kind, q, buf) in zip(
            self.stages[:-1], self.boundaries, strict=True
        ):
            graph.replay()
            # KVCache.shared already returns precisely the visible window.
            buf.copy_(attention(q, *shared[kind], None))
        self.stages[-1].replay()
        return Output(self.logits.clone(), self.hidden.clone(), {})


class G4PackedRuntimeCUDA(TextModel):
    forward = _on_device(TextModel.forward)

    def __init__(
        self,
        folder,
        preset="all",
        device="cuda",
        *,
        expert_cache_bytes=None,
        verify_files=False,
        cache_gb=None,
        drafter=None,
        vision=None,
        vision_mode="auto",
        graph=True,
        dtype=None,
    ):
        self.folder = Path(folder)
        self.shared_dir = self.folder.parent.parent / "shared"
        self.meta = read_manifest(self.folder, verify=verify_files)
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        self.dtype = dtype or kernels.compute_dtype(device)
        if "experts" not in self.meta:
            raise ValueError("expected a Gemma 4 text tier")
        preset = resolve_preset(self.meta, preset, device=device, cache_gb=cache_gb)
        self.drafter = drafter
        self.vision = vision
        self.vision_mode = vision_mode
        self.stats = GenerationStats()
        self.cache_paths = (self.folder, self.folder / "experts")
        if cache_gb is not None:
            expert_cache_bytes = int(cache_gb * 1e9)
        w = PackedWeights(self.folder, device, self.meta, dtype=self.dtype)
        super().__init__(self.meta["config"], w)
        w.experts = ExpertBank(
            self.folder,
            self.meta,
            self.config,
            device,
            preset,
            expert_cache_bytes,
            w.tensors,
        )
        w.embedding = DiskRows(
            self.folder / "embed_bf16/embed.bin", self.config, device, dtype=self.dtype
        )
        self.cache = None
        self.graphs = {}
        self.draft_graphs = {}
        self.assistants = {}
        self.encoders = {}
        self.graph_enabled = graph and w.experts.resident and self.device.type == "cuda"
        if drafter:
            try:
                self.assistant(drafter)
            except BaseException:
                self.close()
                raise

    def close(self):
        self.graphs.clear()
        self.draft_graphs.clear()
        self.cache = None
        self.w.embedding.close()
        self.w.experts.close()
        self.assistants.clear()
        self.encoders.clear()
        self.w.tensors.clear()
        inv_freq.cache_clear()
        codec.signs.cache_clear()
        codec._windows.cache_clear()
        kernels.metadata.cache_clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def assistant(self, variant=DRAFTERS[0]):
        if variant not in self.assistants:
            w = PackedWeights(
                self.shared_dir / "assistant_packed" / variant
                if variant in DRAFTERS
                else Path(variant),
                self.device,
                dtype=self.dtype,
            )
            self.assistants[variant] = TextModel(
                validate_assistant(self.config, w.meta, w.tensors), w
            )
        return self.assistants[variant]

    @_on_device
    def image_features(self, pixels, positions, variant="bf16", mode=None):
        from runtime_mlx.gemma4 import VISION_VARIANTS

        folder = (
            self.shared_dir / "vision_packed" / variant
            if variant in VISION_VARIANTS
            else Path(variant)
        )
        mode = mode or self.vision_mode
        if mode == "auto":
            mode = "offload" if self.w.experts.resident else "stream"
        key = (variant, mode)
        if key not in self.encoders:
            self.encoders[key] = Vision(folder, self.device, mode, dtype=self.dtype)
        return self.encoders[key](torch.as_tensor(pixels), torch.as_tensor(positions))

    def multimodal(self, ids, features, image_token_id=258880):
        mask = ids == image_token_id
        embeds = self.embed(ids)
        features = torch.cat(features)
        if int(mask.sum()) != len(features):
            raise ValueError("image token count mismatch")
        embeds[mask] = features.to(embeds)
        start = mask & ~F.pad(mask[:, :-1], (1, 0))
        blocks = start.long().cumsum(-1).masked_fill(~mask, -1)
        return self.forward(embeds=embeds, image_blocks=blocks)

    def reset(self, batch, capacity, *, image_tokens=0):
        if (
            self.cache is None
            or self.cache.capacity != capacity
            or self.cache.ring_size
            != KVCache.sliding_size(self.config, capacity, image_tokens)
            or self.cache.layers[0][0].size(0) != batch
        ):
            self.graphs.clear()
            self.draft_graphs.clear()
            self.cache = None
            self.cache = KVCache(
                self.config,
                batch,
                capacity,
                self.device,
                self.dtype,
                image_tokens=image_tokens,
            )
        self.cache.seek(0)

    @torch.inference_mode()
    @_on_device
    def block(self, ids, graph=False, hidden_only=False):
        cache = self.cache
        n = ids.size(1)
        if not 0 < n <= cache.CHUNK or cache.length + n > cache.capacity:
            raise ValueError("bad block length or cache overflow")
        x = self.embed(ids)
        if graph:
            if (
                not self.w.experts.resident
                or not x.is_cuda
                or hidden_only
                or n > VERIFY_K + 1
            ):
                raise ValueError(
                    "graph replay requires resident CUDA verification blocks"
                )
            if n not in self.graphs:
                self.graphs[n] = Graph(self, cache, x)
            out = self.graphs[n](x)
        else:
            out = self.forward(embeds=x, cache=cache, hidden_only=hidden_only)
        cache.seek(cache.length + n)
        out.shared = cache.shared()
        return out

    @torch.inference_mode()
    @_on_device
    def prefill(self, ids, capacity):
        self.reset(ids.size(0), capacity)
        for chunk in ids.split(KVCache.CHUNK, 1):
            out = self.block(chunk, hidden_only=True)
        h = out.hidden[:, -1:]
        return Output(self.head(h), h, out.shared)

    @torch.inference_mode()
    @_on_device
    def graph_parity(self, ids, capacity):
        self.prefill(ids, capacity)
        base = self.cache.length
        probe = (
            ids[:, -1:] + torch.arange(1, VERIFY_K + 2, device=ids.device)
        ) % self.config.vocab_size
        errors = []
        serial = None
        if ids.size(0) == 1:
            one = [self.block(t) for t in probe.split(1, 1)]
            serial = (
                torch.cat([o.logits for o in one], 1),
                torch.cat([o.hidden for o in one], 1),
            )

        def compare(tokens, pos, reference_rows=None):
            self.cache.seek(pos)
            a = self.block(tokens)
            self.cache.seek(pos)
            b = self.block(tokens, graph=True)
            for lhs, rhs in ((a.logits, b.logits), (a.hidden, b.hidden)):
                torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)
                errors.append(float((lhs - rhs).abs().max()))
            if reference_rows is not None:
                for rows, got in zip(reference_rows, (b.logits, b.hidden), strict=True):
                    want = rows[:, : tokens.size(1)]
                    torch.testing.assert_close(
                        got,
                        want,
                        rtol=0,
                        atol=0,
                        msg=lambda msg: (
                            f"verify width {tokens.size(1)} vs sequential decode: {msg}"
                        ),
                    )
                    errors.append(float((got - want).abs().max()))

        for width in range(1, VERIFY_K + 2):
            compare(probe[:, :width], base, serial)
        for rollback in range(1, VERIFY_K + 1):
            compare(probe[:, :1], base + VERIFY_K + 1 - rollback)
        self.cache.seek(base)
        return max(errors)

    def _draft_step(self, variant, pair, graph, shared=None):
        cache = self.cache
        shared = cache.shared() if shared is None else shared
        if not graph:
            return self.assistant(variant).forward(
                embeds=pair, shared=shared, position=cache.start.view(1, 1)
            )
        if variant not in self.draft_graphs:
            self.draft_graphs[variant] = _DraftGraph(
                self.assistant(variant), cache, pair, shared
            )
        return self.draft_graphs[variant](pair, shared)

    @torch.inference_mode()
    @_on_device
    def draft_graph_parity(self, ids, capacity, variant):
        """Warm the draft graph and compare all K projections before and after a cursor change."""
        out = self.prefill(ids, capacity)
        errors = []
        for advance in (0, 1):
            if advance:
                out = self.block(out.logits[:, -1].argmax(-1, keepdim=True), graph=True)
            token, hidden = (
                out.logits[:, -1].argmax(-1, keepdim=True),
                out.hidden[:, -1:],
            )
            shared = self.cache.shared()
            for _ in range(VERIFY_K):
                pair = torch.cat((self.embed(token), hidden), -1)
                a = self._draft_step(variant, pair, False)
                b = self._draft_step(variant, pair, True, shared)
                for lhs, rhs in ((a.logits, b.logits), (a.hidden, b.hidden)):
                    torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)
                    errors.append(float((lhs - rhs).abs().max()))
                hidden = b.hidden
                token = b.logits[:, 0].argmax(-1, keepdim=True)
        return max(errors)

    def _draft(self, variant, token, hidden, n, graph, sample, generator, eos):
        if not graph:
            return self.assistant(variant).draft(
                self,
                token,
                hidden,
                self.cache.shared(),
                self.cache.length,
                n,
                sample=sample,
                generator=generator,
                eos=eos,
            )[:2]
        tokens, scores = [], []
        shared = self.cache.shared()
        for _ in range(n):
            pair = torch.cat((self.embed(token), hidden), -1)
            out = self._draft_step(variant, pair, True, shared)
            hidden = out.hidden
            token = draw(out.logits[:, 0], sample, generator)
            scores.append(out.logits)
            tokens.append(token)
            if eos and int(token.item()) in eos:
                break
        return torch.cat(tokens, 1), torch.cat(scores, 1)

    @torch.inference_mode()
    @_on_device
    def generate(
        self,
        ids,
        count,
        *,
        variant=None,
        steps=VERIFY_K,
        sample=False,
        generator=None,
        graph=False,
        eos=EOS,
        capacity=None,
    ):
        """Single-sequence assisted generation. Each round validates bonus + K tokens."""
        if ids.size(0) != 1 or count < 1 or not 1 <= steps <= VERIFY_K:
            raise ValueError(
                "expected one prompt, positive length and supported draft count"
            )
        variant = variant or self.drafter
        assistant = self.assistant(variant) if variant else None
        out = self.prefill(ids, capacity or ids.size(1) + count)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = perf_counter()
        token = draw(out.logits[:, -1], sample, generator)
        result = [int(token.item())]
        accepted = drafted = rounds = 0
        hidden = out.hidden[:, -1:]
        while len(result) < count and result[-1] not in eos:
            n = min(steps, count - len(result) - 1) if assistant else 0
            if n < 1:
                out = self.block(token, graph)
                hidden = out.hidden
                token = draw(out.logits[:, 0], sample, generator)
                result.append(int(token.item()))
                continue
            pos = self.cache.length
            candidates, q = self._draft(
                variant, token, hidden, n, graph, sample, generator, eos
            )
            out = self.block(torch.cat((token, candidates), 1), graph)
            keep, token = verify(
                candidates, q, out.logits, sample=sample, generator=generator
            )
            self.cache.seek(pos + 1 + keep)
            hidden = out.hidden[:, keep : keep + 1]
            drafted += candidates.size(1)
            accepted += keep
            rounds += 1
            result.extend(candidates[0, :keep].tolist())
            if result[-1] not in eos:
                result.append(int(token.item()))
        seconds = perf_counter() - start
        return result, {
            "accepted": accepted,
            "drafted": drafted,
            "rounds": rounds,
            "acceptance_rate": accepted / max(drafted, 1),
            "tau": (accepted + rounds) / max(rounds, 1),
            "seconds": seconds,
            "tokens_per_second": len(result) / max(seconds, 1e-12),
        }

    def stream(self, ids, **options):
        return stream_tokens(self, ids, **options)

    @torch.inference_mode()
    def verify_tokens(self, ids):
        out = self.block(
            torch.tensor([ids], device=self.device), graph=self.graph_enabled
        )
        return Output(out.logits[0], out.hidden[0], {})

    @torch.inference_mode()
    @_on_device
    def draft(self, token, hidden, n, *, variant, sampler):
        shared = self.cache.shared()
        tokens, scores = [], []
        for _ in range(n):
            embedding = self.embed(torch.tensor([[token]], device=self.device))
            pair = torch.cat([embedding, hidden.view(1, 1, -1)], -1)
            out = self._draft_step(variant, pair, self.graph_enabled, shared)
            hidden = out.hidden
            token = sampler.draw(out.logits[0, 0])
            tokens.append(token)
            scores.append(out.logits[0])
        return tokens, torch.cat(scores, 0)

    def save_prefix(self, path, prefix):
        from safetensors.torch import save_file

        save_file(prefix.tensors(), str(path))

    def load_prefix(self, path, length, draft):
        data = load_file(str(path), device=str(self.device))
        return snapshot(
            {k[7:]: v for k, v in data.items() if k.startswith("target.")},
            data["hidden"],
        )

    def _snapshot_bytes(self, h):
        # PromptCache charges eight bytes per token as well as the tensors.
        n = self.cache.length
        return (
            8 * n
            + h.nbytes
            + sum(buf[:, :, :n].nbytes for pair in self.cache.layers for buf in pair)
        )

    def _snapshot(self, h):
        data = {}
        for i, pair in enumerate(self.cache.layers):
            for j, buf in enumerate(pair):
                end = self.cache.length
                idx = torch.arange(
                    max(0, end - buf.size(2)), end, device=self.device
                ) % buf.size(2)
                data[f"{i}.{j}"] = buf.index_select(2, idx)
        return snapshot(data, h.clone().contiguous())

    def _restore(self, prefix, n):
        for i, pair in enumerate(self.cache.layers):
            for j, buf in enumerate(pair):
                src = prefix.target.cache[f"{i}.{j}"]
                count = min(src.size(2), buf.size(2))
                slots = torch.arange(n - count, n, device=self.device) % buf.size(2)
                buf.index_copy_(2, slots, src[:, :, -count:])
        self.cache.seek(n)
        return prefix.hidden

    @torch.inference_mode()
    @_on_device
    def prefill_tokens(
        self,
        ids,
        capacity,
        *,
        chunk_size,
        checkpoint_prefix,
        prompt_cache,
        image,
        cache_end=None,
        gone=None,
    ):
        check_cancelled(gone)
        if image is not None:
            image = tuple(image)
        image_tokens = max(
            (right - left for left, right, _, _ in image or ()), default=0
        )
        self.reset(1, capacity, image_tokens=image_tokens)
        start = 0
        ids_t = torch.tensor([ids], device=self.device)
        blocks = embeds = None
        if image is not None:
            prompt_cache = None
            embeds = self.embed(ids_t)
            blocks = torch.full_like(ids_t, -1)
            for index, (left, right, pixels, positions) in enumerate(image):
                (features,) = self.image_features(pixels, positions, self.vision)
                if right - left != len(features):
                    raise ValueError("image token count mismatch")
                embeds[0, left:right] = features.to(embeds)
                blocks[:, left:right] = index
        if prompt_cache is not None:
            start, prefix = prompt_cache.match(ids, (self, False, chunk_size))
            if prefix:
                h = self._restore(prefix, start)
        self.stats.cached_tokens = start
        checkpoints = set()
        if prompt_cache is not None and prompt_cache.max_entries:
            for n in (checkpoint_prefix, len(ids) if cache_end is None else cache_end):
                if n and start < n <= len(ids):
                    checkpoints.add(n)
        for end in sorted({*checkpoints, len(ids)}):
            while start < end:
                check_cancelled(gone)
                stop = min(end, start + min(chunk_size, KVCache.CHUNK))
                if image is None:
                    out = self.block(ids_t[:, start:stop], hidden_only=True)
                else:
                    for left, right, _, _ in image:
                        if left < stop < right:
                            stop = left if start < left else right
                    out = self.forward(
                        embeds=embeds[:, start:stop],
                        image_blocks=blocks,
                        cache=self.cache,
                        hidden_only=True,
                    )
                    self.cache.seek(stop)
                h = out.hidden[0, -1:]
                start = stop
            if end in checkpoints and self._snapshot_bytes(h) <= prompt_cache.max_bytes:
                check_cancelled(gone)
                prompt_cache.store(ids[:end], self._snapshot(h))
        return Output(self.head(h), h, {})


G4RuntimeCUDA = G4PackedRuntimeCUDA
