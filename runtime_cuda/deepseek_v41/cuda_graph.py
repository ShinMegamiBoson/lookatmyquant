"""Single-token and speculative DeepSeek decode. All mutable device state is owned by one request.

Streaming graphs pause at the routed expert boundary. The CPU fills that
layer's residual addresses before the next graph consumes them. The optional
segment comparison repeats only the current segment on a miss.
"""

from collections.abc import Mapping
from contextlib import nullcontext
from time import perf_counter
from weakref import proxy

import numpy as np
import torch

from . import arch
from . import triton_kernels as fast


def _capacity(end, limit):
    return min(limit, max(512, 1 << (end + 63).bit_length()))


class _CacheView(Mapping):
    """Present chronological windows to eager callers without rolling on replay."""

    def __init__(self, engine):
        self.engine = proxy(engine)

    def __iter__(self):
        return iter(self.engine.buffers)

    def __len__(self):
        return len(self.engine.buffers)

    def __getitem__(self, key):
        engine = self.engine
        buf = engine.buffers[key]
        pos = engine.position
        if key in engine.windows:
            if engine.width > 1:
                if key.startswith("mtp."):
                    pos = engine.draft_position
                ix = torch.arange(
                    max(0, pos - engine.c.window_size), pos, device=buf.device
                )
                return buf.index_select(1, ix % buf.size(1))
            width = buf.size(1)
            if pos <= width:
                return buf[:, :pos]
            return buf.roll(-(pos % width), 1)
        if key in engine.pairs:
            if engine.width > 1 and pos % 2:
                start = (pos - 1) % (engine.width + 1)
                return tuple(t[:, start : start + 1] for t in buf)
            return tuple(t[:, : pos % 2] for t in buf)
        return buf


class _Addresses(np.ndarray):
    """Mirror the LRU's two scalar address writes (insert and eviction)."""

    def __setitem__(self, index, ptr):
        super().__setitem__(index, ptr)
        layer, expert = self.locations[index]
        self.states[self.devices[layer]].slot_addr[layer, expert].fill_(int(ptr))


class DecodeState:
    """Fixed per-device scalars and a bounded append buffer for a single attempt."""

    def __init__(self, config, batch, device, streaming):
        self.device = device
        self.streaming = streaming
        self.route_boundary = None
        self.segment_boundary = None
        self.position = torch.zeros(3, dtype=torch.int32, device=device)
        self.pos = self.position[:1]
        self.ends = {r: self.position[r : r + 1] for r in (1, 2)}
        self.stats = torch.zeros(4, dtype=torch.int32, device=device)
        self.had_miss, self.miss_count, self.hit_count, self.miss_slot_count = (
            self.stats.split(1)
        )
        self.accepted = torch.zeros(1, dtype=torch.int64, device=device)
        self.attempts = torch.zeros(2, dtype=torch.int64, device=device)
        if streaming:
            shape = config.n_layers, config.n_routed_experts
            self.slot_addr = torch.zeros(shape, dtype=torch.int64, device=device)
            self.touched = torch.zeros(shape, dtype=torch.int32, device=device)
            n = batch * config.n_layers * config.n_activated_experts
            self.misses = torch.empty((2, n), dtype=torch.int32, device=device)
            self.miss_layers, self.miss_experts = self.misses.unbind()

    def missing(self):
        n = int(self.miss_count.item())
        return self.misses[:, :n].T.cpu().tolist() if n else ()


class _Inputs:
    """A reusable pinned staging area. Fence only the copies before host reuse."""

    def __init__(self, device):
        self.device = device
        self.host = {}
        self.buffers = {}
        self.event = torch.cuda.Event() if device.type == "cuda" else None
        self.pending = False

    def begin(self):
        if self.pending and not self.event.query():
            self.event.synchronize()
        self.pending = False

    def put(self, key, src, dtype, target=None):
        if key not in self.buffers:
            self.buffers[key] = (
                torch.empty(src.shape, device=self.device, dtype=dtype)
                if target is None
                else target
            )
            if self.event is not None and not src.is_cuda:
                self.host[key] = torch.empty(src.shape, dtype=dtype, pin_memory=True)
        if key in self.host:
            src = self.host[key].copy_(src)
        self.buffers[key].copy_(src, non_blocking=True)

    def finish(self):
        if self.event is not None:
            self.event.record(torch.cuda.current_stream(self.device))
            self.pending = True


class _Rows:
    """The architecture's Engram interface consumes a future of decoded rows."""

    def __init__(self, tensor):
        self.tensor = tensor

    def result(self):
        return self.tensor


class _StreamingGraphs:
    """Capture contiguous ranges of an ordinary stage on one side stream.

    Cutting just after routing joins layer i's expert projections and layer
    i+1's attention in one launch. Each graph owns its pool, so the inputs to
    a replayable segment remain live even when the last layer overwrites x.
    """

    def __init__(self, engine, device):
        self.engine = proxy(engine)
        self.state = engine.states[device]
        self.parts = []

    def _begin(self):
        self.graph = torch.cuda.CUDAGraph()
        self.graph.capture_begin()

    def _cut(self, layer, wanted=None):
        self.graph.capture_end()
        self.parts.append((self.graph, layer, wanted))
        self._begin()
        if wanted is None:
            self.state.stats.zero_()

    def capture(self, run):
        state = self.state
        if self.engine.layerwise:
            # Old slot addresses may have been evicted since the other parity
            # was captured. Warm kernels with base weights only.
            state.slot_addr.zero_()
            state.route_boundary = lambda *_: None
        try:
            for _ in range(2):
                run()
            if self.engine.layerwise:
                state.route_boundary = self._cut
            else:
                state.segment_boundary = self._cut
            self._begin()
            try:
                result = run()
            finally:
                self.graph.capture_end()
            self.parts.append((self.graph, None, None))
            return result
        finally:
            state.route_boundary = state.segment_boundary = None

    def replay(self):
        e, state = self.engine, self.state
        for graph, layer, wanted in self.parts:
            graph.replay()
            e.part_replays += 1
            if e.layerwise:
                if layer is not None:
                    addresses, records = e.lru.get_many(layer, wanted)
                    # Hold every routed record until the following graph has
                    # been enqueued, even when the cache holds just one expert.
                    slots = state.slot_addr[layer]
                    if records:
                        slots.copy_(addresses)
                    else:
                        slots.zero_()
                continue
            retries = 0
            while state.had_miss.item():
                state.attempts.add_(state.stats[2:])
                if retries == e.max_retries:
                    raise RuntimeError("residual cache cannot hold a segment")
                e._fill()
                retries += 1
                e.retries += 1
                graph.replay()
                e.part_replays += 1
            state.attempts.add_(state.stats[2:])
            state.accepted.add_(state.hit_count)


class FastDecodeEngine:
    max_retries = 8

    @torch.inference_mode()
    def __init__(self, model, *, capture=True, width=1):
        self.width = width
        if not model.batch:
            raise ValueError("prefill before starting fast decode")
        if capture and not model.ops.triton:
            raise ValueError("capture requires the BF16 CUDA Triton runtime")
        self.model = proxy(model)
        self.c = c = model.config
        self.batch, self.position = model.batch, model.position
        self.bank = bank = model.expert_bank
        self.lru = bank.lru
        self.devices = tuple(dict.fromkeys(model.devices))
        self.layers = {
            d: [i for i, dev in enumerate(model.devices) if dev == d]
            for d in self.devices
        }
        stacked = bool(self.lru.sources) and bank.threshold is not None
        policy = getattr(model, "streaming_policy", "layer")
        if policy not in ("layer", "segments", "eager"):
            raise ValueError("invalid streaming policy")
        self.streaming = stacked and (policy != "eager" if capture else width == 1)
        self.capture = capture and (not self.lru.sources or self.streaming)
        self.layerwise = self.capture and self.streaming and policy == "layer"
        self.segmented = self.capture and self.streaming and policy == "segments"
        self.part_replays = 0
        self.reserve_end = getattr(model, "decode_reserve", 0)
        self.states = {
            d: DecodeState(c, self.batch * width, d, self.streaming)
            for d in self.devices
        }
        self.inputs = {d: _Inputs(d) for d in self.devices}
        self.streams = (
            {d: torch.cuda.Stream(device=d) for d in self.devices}
            if self.capture
            else {}
        )
        self.graphs = {}
        self.rope_version = self.rope_cap = 0
        self.rope = {}
        self.caps = ()
        self.ratios = tuple(sorted(set(c.compress_ratios[: c.n_layers]) - {0}))
        self.buffers = dict(model.cache)
        self.windows, self.pairs = set(), set()
        self.retries = self.fallbacks = self.captures = self.replays = 0
        self._fills = 0
        self._times = []
        self._free_times = []
        self._positions = torch.empty(3, dtype=torch.int32)
        model._duration = getattr(model, "_duration", 0.0)
        for i, device in enumerate(model.devices):
            name = f"layers.{i}.attn"
            window = self.buffers[name]
            ring = window.new_empty((self.batch, c.window_size + width - 1, c.head_dim))
            count = min(self.position, c.window_size)
            at = torch.arange(self.position - count, self.position, device=device)
            ring.index_copy_(1, at.remainder_(ring.size(1)), window[:, -count:])
            self.windows.add(name)
            self.buffers[name] = ring
            if i in c.kv_source_layer_ids and c.compress_ratios[i] == 2:
                key = name + ".compressor"
                pair = tuple(
                    t.new_empty((self.batch, width + 1, t.size(-1)))
                    for t in self.buffers[key]
                )
                if self.position % 2:
                    for dst, src in zip(pair, self.buffers[key]):
                        offset = (self.position - 1) % (width + 1)
                        dst[:, offset : offset + 1].copy_(src)
                self.pairs.add(key)
                self.buffers[key] = pair
        if len(self.devices) == 2:
            shape = self.batch, width, c.hc_mult
            self.mid = (
                torch.empty(
                    (*shape, c.dim), device=self.devices[1], dtype=model.ops.dtype
                ),
                torch.empty(shape, device=self.devices[1], dtype=torch.float32),
            )
            if self.streaming and not self.capture:
                self.mid_miss = torch.empty_like(self.states[self.devices[1]].had_miss)
        if self.streaming and not self.layerwise:
            self._watch_addresses()
        model.cache = _CacheView(self)
        model._decode_engine = self

    def _watch_addresses(self):
        lru = self.lru
        self._host_addresses = lru.addresses
        view = lru.addresses.view(_Addresses)
        view.devices, view.states = self.model.devices, self.states
        view.locations = [None] * len(view)
        for i, start in lru.starts.items():
            n = lru.sources[i][2]
            dev = self.model.devices[i]
            addresses = torch.from_numpy(lru.addresses[start : start + n])
            self.states[dev].slot_addr[i].copy_(addresses)
            view.locations[start : start + n] = [(i, e) for e in range(n)]
        lru.addresses = view

    def _flush_recency(self):
        # A host eviction is the first point at which recency is observable.
        # Preserve token, layer and expert order across devices, even when
        # thousands of successful replays occurred without a host lookup.
        touched = []
        for state in self.states.values():
            stamp = state.touched.cpu().numpy()
            i, e = np.nonzero(stamp)
            touched.extend(zip(stamp[i, e], i, e))
            state.touched.zero_()
        for _, i, e in sorted(touched):
            ix = self.lru.starts[i] + e
            if self.lru.addresses[ix]:
                self.lru.recency[ix] = self.lru.clock
                self.lru.clock += 1

    def _fill(self):
        self._flush_recency()
        wanted = dict.fromkeys(
            tuple(p) for s in self.states.values() for p in s.missing()
        )
        for i, e in wanted:
            self.lru.get(i, e)
        self._fills += len(wanted)

    def _grow(self):
        c = self.c
        pos = self.position
        last = pos + self.width - 1
        end = max(last + 1, self.reserve_end)
        caps = tuple(_capacity(end // r, c.max_seq_len // r) for r in self.ratios)
        if self.width > 1:
            last = max(last, pos + c.dspark_block_size - 1)
        if self.graphs and (caps != self.caps or last >= self.rope_cap):
            # A caller may enqueue several known tokens without reading logits.
            # Retire pending replays before releasing their captured storage.
            self._drain_times(True)
            self.graphs.clear()
        if last >= self.rope_cap:
            self.rope_cap = max(65536, 1 << last.bit_length())
            self.rope_version += 1
            for compressed in (False, True):
                freq = arch._freqs(
                    c.rope_head_dim,
                    c.compress_rope_theta if compressed else c.rope_theta,
                    c.original_seq_len if compressed else 0,
                    c.rope_factor,
                    c.beta_fast,
                    c.beta_slow,
                )
                angle = torch.arange(self.rope_cap)[:, None] * freq
                tables = angle.cos(), angle.sin()
                for d in self.devices:
                    self.rope[d, compressed] = tuple(t.to(d) for t in tables)
        if caps != self.caps:
            self.caps = caps
            for i in c.kv_source_layer_ids:
                if i >= c.n_layers:
                    continue
                ratio = c.compress_ratios[i]
                cap = caps[self.ratios.index(ratio)]
                name = f"layers.{i}.attn."
                layout = {"indexer": (c.index_head_dim, self.model.ops.dtype)}
                if self.model.kv_dtype == "fp4":
                    layout["compressed"] = (c.head_dim // 2, torch.uint8)
                    layout["compressed.scales"] = (c.head_dim // 16, torch.uint8)
                else:
                    layout["compressed"] = (c.head_dim, torch.bfloat16)
                for suffix, (width, dtype) in layout.items():
                    key = name + suffix
                    if key not in self.buffers:
                        self.buffers[key] = arch._Cache(self.model.ops, c.max_seq_len)
                    entry = self.buffers[key]
                    old = entry.data
                    if old is None or old.size(1) != cap:
                        entry.data = torch.zeros(
                            (self.batch, cap, width),
                            dtype=dtype,
                            device=self.model.devices[i],
                        )
                        if old is not None:
                            # A resumed prompt may already exceed the old bucket.
                            n = min(pos // ratio, old.size(1))
                            entry.data[:, :n].copy_(old[:, :n])
        return (
            self.batch,
            2 in self.ratios and pos % 2 == 1,
            caps,
            self.rope_version,
            self.streaming,
        )

    def _stage_inputs(self, ids):
        m, c = self.model, self.c
        futures = {}
        if m.engram_hash is not None:
            hashes = m.engram_hash(ids, self.position)
            for j, i in enumerate(c.engram_layer_ids):
                if i in m.engram_stores:
                    futures[i] = m.engram_stores[i].prefetch(hashes[:, :, j])
        m.ops.device = self.devices[0]
        h = m.embed_store(ids) if m.embed_store is not None else m._embed(ids)
        end = self.position + self.width
        positions = self._positions
        positions[0], positions[1], positions[2] = self.position, end, end // 2
        for d, inputs in self.inputs.items():
            inputs.begin()
            inputs.put("positions", positions, torch.int32, self.states[d].position)
            if d == self.devices[0]:
                inputs.put("h", h, m.ops.dtype)
            for j, i in enumerate(c.engram_layer_ids):
                if m.devices[i] != d:
                    continue
                if i in futures:
                    inputs.put(i, futures[i].result(), m.ops.dtype)
                else:
                    inputs.put(i, hashes[:, :, j], torch.int32)
            inputs.finish()

    def _norm(self, name, x):
        return fast.triton_rmsnorm_decode(
            x, self.model.weights[name + ".weight"], self.c.norm_eps
        )

    def _rope(self, x, compressed, stride=1, inverse=False):
        device = self.model.ops.device
        return fast.triton_rope_decode(
            x, *self.rope[device, compressed], self.states[device].pos, stride, inverse
        )

    def _compress(self, name, x, ratio, slots, commit):
        linear = self.model._linear
        if ratio == 1:
            z = linear(name + ".wkv", x)
        else:
            a, b = self.buffers[name]
            f = x.float()
            a.index_copy_(1, slots["pair"], linear(name + ".wkv", f))
            b.index_copy_(1, slots["pair"], linear(name + ".wgate", f))
            if not commit:
                return None
            z = (a * self.model.ops.softmax(b, 1)).sum(1, keepdim=True)
        return self._norm(name + ".norm", z.to(x.dtype))

    def _compressed(self, name, x, qr, i, shared, slots, commit):
        m, c = self.model, self.c
        o = m.ops
        ratio = c.compress_ratios[i]
        source = i in c.kv_source_layer_ids
        key = name + ".indexer"
        if source:
            latent = self._compress(name + ".compressor", x, ratio, slots, commit)
            shared["keys"] = self.buffers[key].data
            shared["extra"] = self.buffers[name + ".compressed"].data
            scales = self.buffers.get(name + ".compressed.scales")
            shared["scales"] = None if scales is None else scales.data
            if latent is not None:
                at = slots[ratio]
                k = self._norm(key + ".k_norm", m._linear(key + ".wk", latent))
                k = self._rope(k, True, ratio)
                k = o.fp4decode(*o.fp4pack(k, 32)).to(x.dtype)
                shared["keys"].index_copy_(1, at, k)
                kv = self._rope(latent, True, ratio)
                if scales is not None:
                    kv, s = o.fp4pack(kv, 16)
                    scales.data.index_copy_(1, at, s)
                else:
                    kv = kv.bfloat16()
                shared["extra"].index_copy_(1, at, kv)
        if i in c.index_source_layer_ids:
            q = m._linear(key + ".wq_b", qr).reshape(
                self.batch, self.width, c.index_n_heads, c.index_head_dim
            )
            q = self._rope(q, True)
            q = o.fp4decode(*o.fp4pack(q, 32)).to(x.dtype)
            w = m._linear(key + ".weights_proj", x) * (
                c.index_head_dim**-0.5 * c.index_n_heads**-0.5
            )
            keys = shared["keys"]
            dots = o.dot(q.float(), keys[:, None].float())
            scores = (dots.to(x.dtype).clamp_min(0) * w[..., None]).sum(2)
            end = self.states[o.device].ends[ratio].view(1, 1)
            if self.width > 1:
                end = (slots["absolute"][:, None] + 1) // ratio
            if x.device.type == "cpu":
                m._prefix_index_cpu(scores, end, i, shared)
                return shared["extra"], shared["idx"], shared["scales"]
            width = scores.size(-1)
            scores.masked_fill_(o.arange(width) >= end, -torch.inf)
            if i == c.candidate_source_layer_id:
                shared["candidates"] = o.candidate_blocks(
                    scores, end, c.candidate_topk_blocks, c.candidate_block_size
                )
            elif 0 <= c.candidate_source_layer_id < i:
                scores.masked_fill_(~shared["candidates"], -torch.inf)
            idx = o.sort(o.topk(scores, min(c.index_topk, width)))
            shared["idx"] = torch.where(idx < end, idx, -1).int()
        return shared["extra"], shared["idx"], shared["scales"]

    def _attention(self, name, x, i, shared, slots, commit):
        m, c = self.model, self.c
        compressed = c.compress_ratios[i] > 0
        qr = self._norm(name + ".q_norm", m._linear(name + ".wq_a", x))
        q = m._linear(name + ".wq_b", qr).reshape(
            self.batch, self.width, c.n_heads, c.head_dim
        )
        q = self._rope(q, compressed)
        kv = self._norm(name + ".kv_norm", m._linear(name + ".wkv", x))
        kv = self._rope(kv, compressed)
        ring = self.buffers[name]
        ring.index_copy_(
            1, slots["window"], m.ops.fp8(kv) if m.kv_dtype == "fp4" else kv.bfloat16()
        )
        extra = (
            self._compressed(name, x, qr, i, shared, slots, commit)
            if compressed
            else ()
        )
        sink = m.weights[name + ".attn_sink"]
        if self.width > 1:
            y = fast.triton_sparse_attn(q, ring, slots["causal"], sink, *extra)
        else:
            y = fast.triton_sparse_attn_decode(
                q, ring, self.states[m.ops.device].pos, sink, *extra
            )
        y = self._rope(y, compressed, inverse=True).reshape(
            self.batch, self.width, c.o_groups, -1
        )
        y = m._grouped_projection(name + ".wo_a", m.ops.fp8(y))
        return m._linear(
            name + ".wo_b", y.reshape(self.batch, self.width, -1).to(x.dtype)
        )

    def _layer(self, prefix, x, pre, i, shared, slots, commit, main=None):
        m, c, o = self.model, self.c, self.model.ops
        for kind in ("attn", "ffn"):
            hc = prefix + ".hc_" + kind
            z = x.flatten(2).float()
            fn = m.weights[hc + "_fn"]
            if fast.serial_rows.get():
                # ATen chooses different reduction trees for batched FP32
                # projections. A changed mix can flip a subsequent FP8 bin.
                mix = torch.cat(
                    [
                        o.dot(row, fn)
                        * o.rsqrt((row * row).sum(-1, True) / z.size(-1) + c.norm_eps)
                        for row in z.split(1, dim=1)
                    ],
                    1,
                )
            else:
                inv = o.rsqrt((z * z).sum(-1, True) / z.size(-1) + c.norm_eps)
                mix = o.dot(z, fn) * inv
            nxt, post, comb = o.sinkhorn(
                mix,
                m.weights[hc + "_scale"],
                m.weights[hc + "_base"],
                c.hc_mult,
                c.hc_sinkhorn_iters,
                c.hc_eps,
            )
            name = prefix + "." + kind
            v = self._norm(name + "_norm", fast.triton_hc_decode(x, pre))
            if kind == "attn":
                if main is None:
                    v = self._attention(name, v, i, shared, slots, commit)
                else:
                    v = self._draft_attention(name, v, main, slots)
            elif fast.fast_verify.get():
                token = fast.route_counter.set(self.counts[o.device][i : i + 1])
                try:
                    v = m._moe(name, v, i, None)
                finally:
                    fast.route_counter.reset(token)
            else:
                v = m._moe(name, v, i, None)
            x, pre = fast.triton_hc_decode(x, comb, post, v), nxt
        return x, pre

    def _stage(self, d, commit, fallback=False):
        m, c, bank = self.model, self.c, self.bank
        o, state = m.ops, self.states[d]
        o.device = d
        inputs = self.inputs[d].buffers
        state.stats.zero_()
        pos = state.pos.long()
        slots = {"window": pos % c.window_size, "pair": pos & 1, 1: pos, 2: pos // 2}
        if self.width > 1:
            slots = self._block_slots(pos, commit)
        x, pre = m._expand(inputs["h"]) if d == self.devices[0] else self.mid
        shared = {}
        hidden = []
        routed, expanded = bank.routed, bank.expanded
        bank.decode_state = None if fallback else state
        try:
            for i in self.layers[d]:
                prefix = f"layers.{i}"
                if i in c.engram_layer_ids:

                    def engram(
                        v, data, name=prefix + ".engram", disk=i in m.engram_stores
                    ):
                        return m._engram(
                            name, v, data, _Rows(data) if disk else None, None
                        )

                    if not fast.serial_rows.get():
                        x = engram(x, inputs[i])
                    else:
                        x = torch.cat(
                            [
                                engram(v, row)
                                for v, row in zip(x.split(1, 1), inputs[i].split(1, 1))
                            ],
                            1,
                        )
                if self.width > 1 and i in c.dspark_target_layer_ids:
                    hidden.append(o.sum(x, 2) / c.hc_mult)
                x, pre = self._layer(prefix, x, pre, i, shared, slots, commit)
                if (
                    state.segment_boundary is not None
                    and (i + 1) % 5 == 0
                    and i != self.layers[d][-1]
                ):
                    state.segment_boundary(i)
            if d != self.devices[-1]:
                return (x, pre, *hidden)
            h = self._norm("norm", fast.triton_hc_decode(x, pre))
            if self.width == 1:
                h = h[:, -1]
            logits = m._linear(
                "head", h if o.fast_bf16 and "head.weight" in m.weights else h.float()
            )
            if self.width == 1:
                return logits
            return logits, torch.cat([*getattr(self, "mid_hidden", ()), *hidden], -1)
        finally:
            bank.decode_state = None
            if not o.triton:
                state.hit_count.fill_(bank.expanded - expanded)
            bank.routed, bank.expanded = routed, expanded

    def _run(self, d, key, fallback):
        if not self.capture or fallback:
            return self._stage(d, key[1], fallback)
        return self._replay(
            d, key, lambda: self._stage(d, key[1]), split=self.streaming
        )

    def _replay(self, d, key, run, *, split=False):
        cache_key = d, key
        if cache_key not in self.graphs:
            stream = self.streams[d]
            current = torch.cuda.current_stream(d)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                if split:
                    graph = _StreamingGraphs(self, d)
                    result = graph.capture(run)
                else:
                    for _ in range(2):
                        run()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        result = run()
            current.wait_stream(stream)
            self.graphs[cache_key] = graph, result
            self.captures += 1
        graph, result = self.graphs[cache_key]
        graph.replay()
        self.replays += 1
        return result

    def _attempt(self, key, fallback=False):
        miss = None
        for d in self.devices:
            with torch.cuda.device(d) if d.type == "cuda" else nullcontext():
                result = self._run(d, key, fallback)
                if d != self.devices[-1]:
                    for dst, src in zip(
                        (*self.mid, *getattr(self, "mid_hidden", ())),
                        result,
                        strict=True,
                    ):
                        dst.copy_(src, non_blocking=True)
                if self.streaming and not self.capture and not fallback:
                    state = self.states[d]
                    state.attempts.add_(state.stats[2:])
                    if miss is not None:
                        self.mid_miss.copy_(miss, non_blocking=True)
                        state.had_miss.add_(self.mid_miss)
                    miss = state.had_miss
        return result, miss is not None and bool(miss.item())

    @torch.inference_mode()
    def decode(self, token_ids):
        m = self.model
        if (
            m._decode_engine is not self
            or self.position != m.position
            or self.batch != m.batch
        ):
            raise RuntimeError("stale decode state")
        if self.position + self.width > self.c.max_seq_len:
            raise ValueError("request outside model batch/context bounds")
        ids = torch.as_tensor(token_ids, dtype=torch.long, device="cpu").reshape(
            self.batch, self.width
        )
        start = perf_counter()
        if self.devices[-1].type == "cuda":
            first, last = (
                self._free_times.pop()
                if self._free_times
                else (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
            )
            first.record(torch.cuda.current_stream(self.devices[-1]))
        key = self._grow()
        self._stage_inputs(ids)
        for retry in range(self.max_retries + 1):
            logits, missed = self._attempt(key)
            if not missed:
                break
            if retry == self.max_retries:
                self._flush_recency()
                self.fallbacks += 1
                logits, _ = self._attempt(key, fallback=True)
                break
            self._fill()
            self.retries += 1
        if (
            self.bank.threshold is not None
            and not self.segmented
            and (not missed or not m.ops.triton)
        ):
            for state in self.states.values():
                state.accepted.add_(state.hit_count)
        self.bank.routed += (
            self.batch * self.width * self.c.n_layers * self.c.n_activated_experts
        )
        self.position += self.width
        m.position = self.position
        self.lru.tokens += self.batch * self.width
        m._decode = getattr(m, "_decode", 0) + self.batch
        if self.capture:
            # The caller may retain logits across any number of subsequent replays.
            logits = (
                logits.clone() if self.width == 1 else tuple(t.clone() for t in logits)
            )
        if self.devices[-1].type == "cuda":
            last.record(torch.cuda.current_stream(self.devices[-1]))
            self._times.append((first, last))
            self._drain_times(False)
        else:
            m._duration = getattr(m, "_duration", 0) + perf_counter() - start
        return logits

    def _drain_times(self, wait):
        while self._times:
            first, last = self._times[0]
            if wait:
                last.synchronize()
            elif not last.query():
                break
            self.model._duration += first.elapsed_time(last) / 1000
            self._free_times.append(self._times.pop(0))

    @torch.inference_mode()
    def flush_stats(self):
        self._drain_times(True)
        expanded = 0
        for state in self.states.values():
            expanded += int(state.accepted.item())
            state.accepted.zero_()
        self.bank.expanded += expanded
        if self.streaming and not self.layerwise:
            self.lru.hits += max(0, expanded - self._fills)
            self._fills = 0

    @torch.inference_mode()
    def park(self):
        """Detach between requests without discarding warmed graph storage."""
        m = self.model
        if m._decode_engine is not self or getattr(self, "pending", False):
            raise RuntimeError("cannot park an inactive or uncommitted engine")
        self.flush_stats()
        if self.streaming and not self.layerwise:
            self._flush_recency()
            self.lru.addresses = self._host_addresses
        m.cache = {}
        m._decode_engine = None

    @torch.inference_mode()
    def resume(self, draft_start=None):
        """Repopulate live prefixes in place after the next eager prefill."""
        m = self.model
        if m._decode_engine is not None or m.batch != self.batch or not m.position:
            raise RuntimeError("expected a fresh prefill of the same batch size")
        self.position = m.position
        self.draft_position = m.position if draft_start is None else draft_start
        self._grow()
        for name in self.windows:
            end = self.draft_position if name.startswith("mtp.") else self.position
            ring, window = self.buffers[name], m.cache[name]
            at = torch.arange(end - window.size(1), end, device=ring.device)
            ring.index_copy_(1, at % ring.size(1), window)
        if self.position % 2:
            slot = (self.position - 1) % (self.width + 1)
            for name in self.pairs:
                for dst, src in zip(self.buffers[name], m.cache[name]):
                    dst[:, slot : slot + 1].copy_(src)
        for name, entry in m.cache.items():
            if isinstance(entry, arch._Cache):
                n = self.position // self.c.compress_ratios[int(name.split(".")[1])]
                self.buffers[name].data[:, :n].copy_(entry.data[:, :n])
        if self.streaming and not self.layerwise:
            self._watch_addresses()
        m.cache = _CacheView(self)
        m._decode_engine = self

    @torch.inference_mode()
    def close(self, discard=False):
        if self.model._decode_engine is not self:
            return
        saved = {} if discard else dict(self.model.cache)
        if discard:
            self.pending = False
        self.park()
        self.graphs.clear()
        self.model.cache = saved


class FastSpecEngine(FastDecodeEngine):
    """Fixed-width verification with target graphs for resident banks.

    The ring has width-1 guard rows. Writing a complete candidate block can
    never overwrite the history needed after committing just its anchor.
    """

    @torch.inference_mode()
    def __init__(
        self,
        model,
        *,
        capture=True,
        draft_start=None,
        verify_k=None,
        strict_parity=False,
    ):
        if model.batch != 1:
            raise ValueError("DSpark requires a single stream")
        super().__init__(
            model,
            capture=capture,
            width=arch.verification_width(model.config, verify_k),
        )
        self.strict_parity = strict_parity
        self.counts = {
            d: torch.zeros(self.c.n_layers, device=d, dtype=torch.int32)
            for d in self.devices
        }
        self.total_unique = {d: torch.zeros_like(v) for d, v in self.counts.items()}
        self.pending = False
        self.draft_capture = capture
        d = self.devices[-1]
        if capture and d not in self.streams:
            self.streams[d] = torch.cuda.Stream(device=d)
        self.mid_hidden = [
            torch.empty((1, self.width, self.c.dim), dtype=model.ops.dtype, device=d)
            for i in self.c.dspark_target_layer_ids
            if model.devices[i] != d
        ]
        self.draft_position = self.position if draft_start is None else draft_start
        self.draft_inputs = _Inputs(d)
        self.main = torch.zeros(
            (1, self.width, self.c.dim * len(self.c.dspark_target_layer_ids)),
            dtype=model.ops.dtype,
            device=d,
        )
        self.draft_replays = 0
        for j in range(self.c.n_mtp_layers):
            name = f"mtp.{j}.attn"
            if name in self.buffers:
                window = self.buffers[name]
                ring = window.new_empty(
                    (1, self.c.window_size + self.width, self.c.head_dim)
                )
                at = torch.arange(
                    self.draft_position - window.size(1), self.draft_position, device=d
                )
                ring.index_copy_(1, at % ring.size(1), window)
                self.windows.add(name)
                self.buffers[name] = ring

    def _block_slots(self, pos, commit):
        w, length = self.c.window_size, self.width
        absolute = pos + torch.arange(length, device=pos.device)
        last = absolute[:, None]
        rows = (last + 1 - w).clamp_min(0) + torch.arange(w, device=pos.device)
        ring = w + length - 1
        return {
            "absolute": absolute,
            "window": absolute % ring,
            "causal": torch.where(rows <= last, rows % ring, -1)[None].int(),
            "pair": absolute % (length + 1),
            1: absolute,
            2: pos // 2 + torch.arange((length + int(commit)) // 2, device=pos.device),
        }

    def _rotated(self, x, positions, compressed=False, inverse=False):
        rd = self.c.rope_head_dim
        cos, sin = (
            t.index_select(0, positions) for t in self.rope[x.device, compressed]
        )
        if x.ndim == 4:
            cos, sin = cos[:, None], sin[:, None]
        if inverse:
            sin = -sin
        a, b = x[..., -rd::2].float(), x[..., -rd + 1 :: 2].float()
        z = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)
        return torch.cat((x[..., :-rd], z.to(x.dtype)), -1)

    def _rope(self, x, compressed, stride=1, inverse=False):
        base = self.states[x.device].pos.long() // stride
        positions = (base + torch.arange(x.size(1), device=x.device)) * stride
        return self._rotated(x, positions, compressed, inverse)

    def _compress(self, name, x, ratio, slots, commit):
        if ratio == 1:
            return super()._compress(name, x, ratio, slots, commit)
        # Keep the preceding row live through retries. It participates in the
        # first pair exactly when this block starts at an odd position.
        a, b = self.buffers[name]
        n = (self.width + int(commit)) // 2
        at = slots["absolute"][:1] - int(commit) + torch.arange(2 * n, device=x.device)
        rows = at % (self.width + 1)
        for buf, suffix in ((a, ".wkv"), (b, ".wgate")):
            buf.index_copy_(
                1, slots["pair"], self.model._linear(name + suffix, x.float())
            )
        u, v = (t.index_select(1, rows).reshape(1, n, 2, -1) for t in (a, b))
        if self.strict_parity:
            z = torch.cat(
                [
                    (a * self.model.ops.softmax(b, 1)).sum(1, keepdim=True)
                    for a, b in zip(u.unbind(1), v.unbind(1))
                ],
                1,
            )
        else:
            z = (u * self.model.ops.softmax(v, 2)).sum(2)
        return self._norm(name + ".norm", z.to(x.dtype))

    def _stage(self, d, commit, fallback=False):
        token = fast.serial_rows.set(self.strict_parity)
        block = fast.fast_verify.set(not self.strict_parity)
        try:
            return super()._stage(d, commit, fallback)
        finally:
            fast.fast_verify.reset(block)
            fast.serial_rows.reset(token)

    def verify_block(self, ids):
        if self.pending:
            raise RuntimeError("commit the previous verification first")
        result = super().decode(ids)
        # Replays replace per-layer counts. Include only the successful pass.
        if not self.strict_parity:
            for d in self.devices:
                self.total_unique[d].add_(self.counts[d])
        self.pending = True
        return result

    def commit_verified(self, count):
        if not self.pending or not 1 <= count <= self.width:
            raise ValueError("invalid verified prefix")
        rejected = self.width - count
        self.position -= rejected
        self.lru.tokens -= rejected
        self.model._rewind_tail(self.position)
        self.pending = False

    def _draft_attention(self, name, x, main, slots):
        m, c = self.model, self.c
        length = c.dspark_block_size
        main_pos, query_pos, idx = slots
        ring = self.buffers[name]

        def keys(v, pos):
            k = self._norm(name + ".kv_norm", m._linear(name + ".wkv", v))
            k = self._rotated(k, pos)
            return m.ops.fp8(k) if m.kv_dtype == "fp4" else k.bfloat16()

        ring.index_copy_(1, main_pos % ring.size(1), keys(main, main_pos))
        qr = self._norm(name + ".q_norm", m._linear(name + ".wq_a", x))
        q = m._linear(name + ".wq_b", qr).reshape(1, length, c.n_heads, c.head_dim)
        q = self._rotated(q, query_pos)
        kv = torch.cat((ring, keys(x, query_pos)), 1)
        y = fast.triton_sparse_attn(q, kv, idx, m.weights[name + ".attn_sink"])
        y = self._rotated(y, query_pos, inverse=True).reshape(1, length, c.o_groups, -1)
        y = m._grouped_projection(name + ".wo_a", m.ops.fp8(y))
        return m._linear(name + ".wo_b", y.reshape(1, length, -1).to(x.dtype))

    def _draft_stage(self, temperature, top_p, top_k):
        m, c = self.model, self.c
        b = self.draft_inputs.buffers
        start, end = b["position"].split(1)
        d, w, k = start.device, c.window_size, c.dspark_block_size
        m.ops.device = d
        main_pos = start + torch.arange(self.width, device=d)
        query_pos = end + torch.arange(k, device=d)
        ring = w + self.width
        # Keep the five draft keys adjacent to the valid history, matching
        # eager attention's softmax tile boundaries even on short prefixes.
        offset = torch.arange(w + k, device=d)
        n = end.clamp_max(w)
        idx = torch.where(
            offset < n,
            (end - n + offset) % ring,
            torch.where(offset < n + k, ring + offset - n, -1),
        )
        slots = main_pos, query_pos, idx.int().expand(1, k, -1)
        x, pre = m._expand(b["h"])
        main = self._norm("mtp.0.main_norm", m._linear("mtp.0.main_proj", self.main))
        for j in range(c.n_mtp_layers):
            prefix = f"mtp.{j}"
            x, pre = self._layer(prefix, x, pre, c.n_layers + j, {}, slots, False, main)
        x = fast.triton_hc_decode(x, pre)
        logits = m._linear("head", self._norm(prefix + ".norm", x).float())
        out, embeddings = [b["token"]], []
        for j in range(k):
            e = m.weights[prefix + ".markov_head.embed.weight"].index_select(0, out[-1])
            embeddings.append(e)
            logits[:, j] += m._linear(prefix + ".markov_head.head", e.float())
            if temperature == 0:
                out.append(logits[:, j].argmax(-1))
            else:
                p = arch._probs(logits[:, j], temperature, top_p, top_k)
                out.append(arch._draw(p, b["uniforms"][:, j]))
        confidence = m._linear(
            prefix + ".confidence_head.proj",
            torch.cat((x, torch.stack(embeddings, 1)), -1).float(),
        )
        return torch.stack(out, 1), logits, confidence.squeeze(-1)

    @torch.inference_mode()
    def forward_spec(
        self,
        input_ids,
        hidden,
        start_pos,
        *,
        temperature=None,
        top_p=1.0,
        top_k=0,
        uniforms=None,
    ):
        if (
            self.pending
            or start_pos != self.draft_position
            or start_pos + hidden.size(1) != self.position
        ):
            raise ValueError("draft must consume exactly the committed hidden states")
        m, c = self.model, self.c
        temp = c.temperature if temperature is None else temperature
        k = c.dspark_block_size
        d = self.devices[-1]
        ids = torch.as_tensor(input_ids, dtype=torch.long, device="cpu").reshape(1)
        tokens = ids.new_full((1, k), c.dspark_noise_token_id)
        tokens[:, 0] = ids
        self._grow()
        with torch.cuda.device(d) if d.type == "cuda" else nullcontext():
            m.ops.device = d
            h = m.embed_store(tokens) if m.embed_store is not None else m._embed(tokens)
            b = self.draft_inputs
            b.begin()
            b.put("h", h, m.ops.dtype)
            b.put("token", ids, torch.long)
            b.put("position", torch.tensor([start_pos, self.position]), torch.long)
            b.put(
                "uniforms",
                torch.rand(1, k) if uniforms is None else uniforms[:, :k],
                torch.float32,
            )
            b.finish()
            self.main[:, : hidden.size(1)].copy_(hidden)
            run = lambda: self._draft_stage(temp, top_p, top_k)
            if self.draft_capture:
                result = self._replay(d, ("draft", temp, top_p, top_k, self.rope_version), run)
                result = tuple(t.clone() for t in result)
                self.draft_replays += 1
            else:
                result = run()
        self.draft_position = self.position
        return result
