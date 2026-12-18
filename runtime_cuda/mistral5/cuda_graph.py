"""Graph replay for Nano with per-sequence cursors and exact shortcut routing."""

from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial
from random import Random
from weakref import proxy

import torch
import torch.nn.functional as F

from runtime_mlx.mistral5.cache import MIXER_CHUNK, prefill_window, prompt_spans

from . import triton_kernels as kernels
from .arch import DSA
from .packed_runtime import ExpertBank, M5PackedRuntime


@dataclass
class Sequence:
    index: int
    position: int
    rng: Random
    tokens: list = field(default_factory=list)


class BatchState:
    """All mutable tensors share the leading dimension. KV never wraps."""

    def __init__(self, batch, capacity, device):
        self.capacity = capacity
        self.cursor = torch.zeros(batch, dtype=torch.long, device=device)
        self.cache = {}
        self.kv = set()
        self.position = 0
        self.visible = None

    def columns(self, t, device=None):
        return self.cursor[:, None] + torch.arange(t, device=self.cursor.device)

    def append(self, key, x):
        if key not in self.cache:
            self.cache[key] = x.new_zeros(len(x), self.capacity, x.size(-1))
            self.kv.add(key)
        dest = self.cache[key]
        dest.scatter_(1, self.columns(x.size(1))[..., None].expand_as(x), x)
        return dest[:, : self.visible]

    def causal(self, t, n, device):
        return torch.arange(n, device=device) <= self.columns(t)[..., None]

    def select(self, keep):
        rows = torch.tensor(keep, device=self.cursor.device, dtype=torch.long)
        self.cursor = self.cursor.index_select(0, rows)
        for key, value in self.cache.items():
            self.cache[key] = value.index_select(0, rows)

    def snapshot(self):
        """Clone the live prefix of a single request, including indexer keys."""
        if len(self.cursor) != 1:
            raise ValueError("a prompt snapshot contains exactly one sequence")
        saved = BatchState(1, self.position, self.cursor.device)
        saved.cursor.copy_(self.cursor)
        saved.position, saved.kv = self.position, self.kv.copy()
        saved.cache = {
            k: (v[:, : self.position] if k in self.kv else v).clone()
            for k, v in self.cache.items()
        }
        return saved

    def restore_prefix(self, saved):
        """Restore into the buffers used by capture. Never alias a saved tensor."""
        if saved.position > self.capacity:
            raise ValueError("cached prompt exceeds capacity")
        self.position, self.kv = saved.position, saved.kv.copy()
        self.cursor.copy_(saved.cursor)
        for key, value in saved.cache.items():
            if key in self.kv:
                if key not in self.cache:
                    self.cache[key] = value.new_zeros(1, self.capacity, value.size(-1))
                self.cache[key][:, : self.position].copy_(value)
            else:
                self.cache[key] = value.clone()

    def checkpoint(self, width):
        """Save only the overwritten KV stripe plus the recurrent state."""
        columns = self.columns(width)
        saved = {}
        for k, v in self.cache.items():
            if k in self.kv:
                saved[k] = v.gather(1, columns[..., None].expand(-1, -1, v.size(-1)))
            else:
                saved[k] = v.clone()
        # Each new batch or select() allocates a new cursor, even on a
        # same-size permutation. Its identity binds this stripe to its rows.
        return self.cursor, self.position, self.cursor.clone(), columns, saved

    def restore(self, snapshot):
        owner, position, cursor, columns, saved = snapshot
        if owner is not self.cursor:
            raise ValueError("checkpoint belongs to a different batch")
        self.position = position
        self.cursor.copy_(cursor)
        for key, value in saved.items():
            if key in self.kv:
                self.cache[key].scatter_(1, columns[..., None].expand_as(value), value)
            else:
                self.cache[key].copy_(value)

    def row(self, i):
        row = BatchState.__new__(BatchState)
        row.__dict__.update(self.__dict__)
        row.cursor = self.cursor[i : i + 1]
        row.cache = {k: v[i : i + 1] for k, v in self.cache.items()}
        return row

    def stage(self):
        """A streaming replay writes GDP and convolution into scratch.

        KV writes are idempotent at the uncommitted cursor. A retry overwrites
        the same slots and starts from the original recurrence and windows.
        """
        trial = BatchState.__new__(BatchState)
        trial.__dict__.update(self.__dict__)
        trial.cursor = self.cursor.clone()
        trial.cache = {
            k: v if k in self.kv else v.clone() for k, v in self.cache.items()
        }
        return trial

    def commit(self, trial):
        for k, v in trial.cache.items():
            if k not in self.kv:
                self.cache[k].copy_(v)
        self.cursor.copy_(trial.cursor)
        self.position = trial.position


# Both state layouts use the same tiled attention and indexer.
BatchDSA = DSA


def packed_linear(weights, dense, tables, x, name):
    key = name + ".weight"
    if key not in dense:
        return F.linear(x, weights[key].to(x.dtype))
    p = dense[key]
    return kernels.dense(x, p, tables.get(p["rate"]), head=name == "output")


class _Hot(OrderedDict):
    """Keep a CPU mirror in lockstep with ExpertCache's variable-size evictions."""

    def __init__(self, hot, mirror, layers):
        self.mirror, self.layers = mirror, layers
        super().__init__(hot)

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.mirror[self.layers[key[0]], key[1]] = value.data_ptr()

    def popitem(self, last=True):
        key, value = super().popitem(last)
        self.mirror[self.layers[key[0]], key[1]] = 0
        return key, value


class StreamingSlots:
    """Pure LRU shared by all layers, with a single GPU address table.

    Only one scalar crosses to the host on a hit. Replay hit recency in
    original order before the next eviction, including all duplicate IDs.
    """

    def __init__(self, bank):
        self.bank = bank
        self.layers = {i: j for j, i in enumerate(bank.c.moe_indices)}
        self.device, self.stream, self.cache = bank.device, bank.transfer, bank.cache
        self.mirror = torch.zeros((len(self.layers), bank.c.experts), dtype=torch.int64)
        self.cache.hot = _Hot(self.cache.hot, self.mirror, self.layers)
        self.slot_addr = self.mirror.to(self.device, copy=True)
        self.had_miss = torch.zeros((), device=self.device, dtype=torch.bool)
        self.live = {}
        self.transient = False
        self.fills = 0
        self.history = []
        self.deferred = 0

    def ticket(self, i, ids):
        addresses = self.slot_addr[self.layers[i]]
        self.had_miss.copy_((addresses.gather(0, ids.flatten()) == 0).any())
        return ids

    def flush_hits(self):
        if self.history:
            events = torch.cat([ids for _, ids in self.history]).tolist()
            pos = 0
            for i, ids in self.history:
                for e in events[pos : pos + ids.numel()]:
                    self.cache.hot.move_to_end((i, e))
                pos += ids.numel()
            self.history.clear()
            self.deferred = 0

    def prefetch(self, i, ticket):
        miss = self.had_miss.item()
        if not miss and ticket.is_cuda and ticket.size(-2) < kernels.PREFILL_ROWS:
            # Graph storage is reused. Keep just the route IDs until eviction.
            self.history.append((i, ticket.flatten().clone()))
            self.cache.hits += ticket.numel()
            self.deferred += ticket.numel()
            if self.deferred >= self.slot_addr.numel():
                self.flush_hits()
            return
        self.flush_hits()
        host = ticket.flatten().tolist()
        if self.stream is not None:
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with (
            torch.cuda.stream(self.stream) if self.stream is not None else nullcontext()
        ):
            self.live = {}
            try:
                for e in host:
                    key = i, e
                    if not miss and key not in self.cache.hot:
                        raise RuntimeError("stale expert address")
                    self.live[e] = self.cache.access(key)
                if miss:
                    # A tiny cache can evict an earlier member of the same block.
                    # Pin its allocation until the projection has been enqueued.
                    self.transient = any(
                        (i, e) not in self.cache.hot for e in self.live
                    )
                    mirror = self.mirror.clone() if self.transient else self.mirror
                    if self.transient:
                        for e, v in self.live.items():
                            mirror[self.layers[i], e] = v.data_ptr()
                    self._publish(mirror)
                    self.fills += 1
            except BaseException:
                # Evictions may have invalidated addresses before a later
                # allocation failed. Restore synchronously without pinning.
                self.slot_addr.copy_(self.mirror)
                self.transient = False
                self.live.clear()
                raise

    def _publish(self, mirror):
        # A distinct pinned snapshot keeps subsequent CPU edits out of the DMA.
        src = mirror.pin_memory() if self.stream is not None else mirror
        self.slot_addr.copy_(src, non_blocking=True)

    def join(self):
        if self.stream is not None:
            current = torch.cuda.current_stream(self.device)
            current.wait_stream(self.stream)
            for v in self.live.values():
                v.record_stream(current)

    def release(self):
        if self.transient:
            self._publish(self.mirror)
            self.transient = False
        self.live.clear()

    def cpu_records(self, i, ids):
        ordinal = {e: j for j, e in enumerate(self.live)}
        remap = torch.tensor([ordinal[e] for e in ids.flatten().tolist()]).view_as(ids)
        return self.bank.compact(i, self.live), remap


class FastBank:
    def __init__(self, bank):
        self.bank, self.c = bank, bank.c
        self.slots = StreamingSlots(bank) if bank.cache is not None else None
        self.recording = False
        self.cut = None

    def close(self):
        self.bank.close()
        if self.slots is not None:
            self.slots.live.clear()
            self.slots.history.clear()
            # The engine can still hold a reference to these slots after close.
            self.slots.slot_addr = self.slots.had_miss = self.slots.stream = None
            self.slots = None

    def routed(self, prefix, ids, weights):
        i = int(prefix.split(".")[1])
        if i not in self.bank.rates:
            return
        if ids.size(-2) >= 5:
            self.bank.prefetch(prefix, ids, weights)
            return
        ticket = self.slots.ticket(i, ids)
        if self.cut is not None:
            self.cut(i, ticket)
        elif not self.recording:
            self.slots.prefetch(i, ticket)

    def mixed(self, i, event):
        if i in self.bank.rates and event == "end" and i not in self.bank.pending:
            if self.cut is not None:
                self.cut(i, None)
            elif not self.recording:
                self.slots.join()

    def __call__(self, prefix, x, ids):
        i = int(prefix.split(".")[1])
        if self.slots is None:
            if self.bank.mixed:
                return self.bank.mixed.run(self.bank.slabs[i], x, ids)
            rate = self.bank.rates[i]
            return kernels.moe(
                x,
                ids,
                self.c,
                rate,
                records=self.bank.slabs[i],
                table=self.bank.tables[rate],
            )
        if ids.size(-2) >= 5:
            return self.bank.prefill(i, x, ids)
        records = addr = None
        if x.is_cuda:
            # Replay uses stable address and rate tables. A transfer can change
            # the record pointer without changing any captured kernel arguments.
            addr = self.slots.slot_addr[self.slots.layers[i]]
            if self.bank.mixed:
                records = (None, None, self.bank.rate_ids[i])
        else:
            records, ids = self.slots.cpu_records(i, ids)
        if self.bank.mixed:
            out = self.bank.mixed.run(records, x, ids, slot_addr=addr)
        else:
            rate = self.bank.rates[i]
            out = kernels.moe(
                x,
                ids,
                self.c,
                rate,
                records=records,
                slot_addr=addr,
                live=self.slots.live,
                table=self.bank.tables[rate],
            )
        if not self.recording:
            self.slots.release()
        return out


def prepare_fast(model):
    """Install the same kernels on the eager path and the captured path."""
    if getattr(model, "_fast_nano", False):
        return model
    w = model.w
    if isinstance(w.experts, ExpertBank):
        w.experts = FastBank(w.experts)
        if w.experts.slots is not None:
            w.on_route, w.on_mixer = w.experts.routed, w.experts.mixed
    if isinstance(model, M5PackedRuntime):
        linear = partial(packed_linear, proxy(w), model.dense, model.tables)
        w.linear = linear
        model.logits = lambda h: linear(h.float(), "output")
    model._fast_nano = True
    return model


class _Segments:
    """Cut capture at the exact router and at the end of the mixer.

    Each replay enqueues transfers before launching the mixer, then fences
    just before the first expert load. GDP is committed only in the last
    segment. A miss never causes an earlier layer to be rerun.
    """

    def __init__(self, bank):
        self.bank = bank
        self.parts = []
        # Segments always replay in capture order. Reuse one graph pool
        # instead of reserving an allocator segment at each of the 56 cuts.
        self.pool = torch.cuda.graph_pool_handle()

    def _begin(self):
        self.current = torch.cuda.CUDAGraph()
        self.current.capture_begin(pool=self.pool)

    def _cut(self, i, ticket):
        self.current.capture_end()
        self.parts.append((self.current, i, ticket))
        self._begin()

    def capture(self, run):
        self.bank.cut = self._cut
        self._begin()
        try:
            result = run()
        finally:
            self.current.capture_end()
            self.bank.cut = None
        self.parts.append((self.current, None, None))
        return result

    def replay(self):
        slots = self.bank.slots
        for graph, i, ticket in self.parts:
            graph.replay()
            if ticket is not None:
                slots.release()
                slots.prefetch(i, ticket)
            elif i is not None:
                slots.join()
        slots.release()


class FastDecodeEngine:
    """B=1..16. Input lookup stays outside capture, including disk-backed rows."""

    def __init__(self, model, capacity, *, capture=True):
        self.model = prepare_fast(model)
        if not 0 < capacity <= model.config.max_position_embeddings:
            raise ValueError("invalid capacity")
        self.capacity = capacity
        self.capture = capture and model.device.type == "cuda"
        self.bank = model.w.experts
        self.slots = getattr(self.bank, "slots", None)
        self.graphs = {}
        self.captures = self.replays = 0
        self.active = []

    @torch.no_grad()
    def start(self, prompts, *, seeds=None, return_hidden=False, chunk_size=512):
        b = len(prompts)
        if not 1 <= b <= 16 or any(not 0 < len(p) <= self.capacity for p in prompts):
            raise ValueError("expected 1..16 nonempty prompts within capacity")
        if seeds is None:
            seeds = range(b)
        self.active = [
            Sequence(i, len(p), Random(seed))
            for i, (p, seed) in enumerate(zip(prompts, seeds, strict=True))
        ]
        self.graphs.clear()
        model = self.model
        batch = self.state = BatchState(b, self.capacity, model.device)
        last, hidden = [], []
        for i, prompt in enumerate(prompts):
            row = batch.row(i)
            row.mixer_chunk = min(chunk_size, MIXER_CHUNK)
            pieces = []
            tokens = torch.as_tensor(prompt, dtype=torch.long)
            for start, end in prompt_spans(
                tokens.tolist(), chunk_size=prefill_window(chunk_size)
            ):
                ids = tokens[start:end]
                row.visible = end
                h = model.run_embeddings(model.embed(ids[None]), row)
                if return_hidden:
                    pieces.append(h)
            if not i:
                batch.kv = row.kv
                for k, v in row.cache.items():
                    if b == 1:
                        batch.cache[k] = v
                    else:
                        buf = batch.cache[k] = v.new_zeros((b, *v.shape[1:]))
                        buf[:1].copy_(v)
            last.append(h[:, -1:])
            if return_hidden:
                hidden.append(torch.cat(pieces, dim=1))
        batch.position = max(a.position for a in self.active)
        logits = (
            torch.cat([model.logits(h) for h in last])
            if model.device.type == "cpu"
            else model.logits(torch.cat(last))
        )[:, 0]
        return (logits, hidden) if return_hidden else logits

    @torch.no_grad()
    def compact(self, keep):
        keep = list(keep)
        if len(set(keep)) != len(keep) or any(
            i < 0 or i >= len(self.active) for i in keep
        ):
            raise ValueError("invalid survivor indices")
        if keep == list(range(len(self.active))):
            return
        self.graphs.clear()
        self.state.select(keep)
        self.active = [self.active[i] for i in keep]
        self.state.position = max((a.position for a in self.active), default=0)

    def _run(self, x):
        state = self.state.stage() if self.slots is not None else self.state
        if x.device.type == "cpu" and len(x) > 1:
            # CPU BLAS and vectorized transcendental functions both change
            # rounding with B. Hold the reference geometry fixed across finishes.
            rows = [
                self.model.run_embeddings(x[i : i + 1], state.row(i))
                for i in range(len(x))
            ]
            h = torch.cat(rows)
            logits = torch.cat([self.model.logits(row) for row in rows])
            state.position += x.size(1)
        else:
            h = self.model.run_embeddings(x, state)
            logits = self.model.logits(h)
        if state is not self.state:
            self.state.commit(state)
        return logits, h

    @torch.no_grad()
    def _capture(self, x):
        snapshot = self.state.checkpoint(x.size(1))
        static = x.clone()
        stream = torch.cuda.Stream(device=x.device)
        current = torch.cuda.current_stream(x.device)
        stream.wait_stream(current)
        if self.slots is not None:
            self.bank.recording = True
        try:
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._run(static)
                    self.state.restore(snapshot)
                if self.slots is None:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        result = self._run(static)
                else:
                    graph = _Segments(self.bank)
                    result = graph.capture(lambda: self._run(static))
                self.state.restore(snapshot)
        finally:
            current.wait_stream(stream)
            if self.slots is not None:
                self.bank.recording = False
        self.captures += 1
        return graph, static, result

    @torch.no_grad()
    def _forward(self, ids):
        """Borrow graph buffers until the next replay on this engine."""
        ids = torch.as_tensor(ids, dtype=torch.long)
        if ids.ndim != 2 or len(ids) != len(self.active) or not 1 <= ids.size(1) <= 4:
            raise ValueError("expected one to four decode columns for each live row")
        t = ids.size(1)
        if self.state.position + t > self.capacity:
            raise ValueError("decode capacity exceeded")
        x = self.model.embed(ids)
        if self.capture:
            key = (len(ids), t, kernels.serial_rows.get())
            if key not in self.graphs:
                self.graphs[key] = self._capture(x)
            graph, static, result = self.graphs[key]
            static.copy_(x)
            graph.replay()
            self.replays += 1
        else:
            result = self._run(x)
        for a in self.active:
            a.position += t
        self.state.position = max(a.position for a in self.active)
        return result

    def forward(self, ids):
        logits, hidden = self._forward(ids)
        return (logits.clone(), hidden.clone()) if self.capture else (logits, hidden)

    def step(self, tokens):
        logits = self._forward(torch.as_tensor(tokens).reshape(-1, 1))[0][:, 0]
        return logits.clone() if self.capture else logits

    def checkpoint(self, width):
        if self.state.position + width > self.capacity:
            raise ValueError("insufficient capacity")
        return self.state.checkpoint(width), [(a, a.position) for a in self.active]

    def restore(self, saved):
        state, positions = saved
        if len(positions) != len(self.active) or any(
            a is not owner for a, (owner, _) in zip(self.active, positions)
        ):
            raise ValueError("checkpoint belongs to a different batch")
        self.state.restore(state)
        for a, pos in positions:
            a.position = pos

    @torch.no_grad()
    def check_replay(self, tokens):
        """Compare identical eager and replay inputs before any timed generation."""
        ids = torch.as_tensor(tokens, dtype=torch.long).view(len(self.active), -1)
        if not 1 <= ids.size(1) <= 4:
            raise ValueError("expected one decode or verification block")
        saved = self.checkpoint(ids.size(1))
        try:
            reference = self._run(self.model.embed(ids))[0].clone()
            self.restore(saved)
            replay = self.forward(ids)[0]
            diff = (reference - replay).abs().max().item()
        finally:
            self.restore(saved)
        if diff != 0.0:
            raise ArithmeticError(f"graph changed logits (max abs {diff})")
        return diff
