"""Packed Nano inference with an exact, byte-bounded global expert cache."""

import hashlib
import json
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import ClassVar
from weakref import WeakSet

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from runtime_mlx.mistral5 import MIXED_FORMAT
from runtime_mlx.mistral5.layout import validate_books, validate_layers

from . import codecs as codec
from . import triton_kernels as kernels
from .arch import Mistral5NanoModel, clamped_relu2, fp8_round
from .disk_stores import ChunkedFileReader, DiskEmbeddingStore
from .kernels import cuda_delta
from .pack_layers import config, expert_path, load_pt, packed_matrix, raw, verify_tier
from .packed_cuda import routed


class ExpertCache:
    """Variable-length PureLRU. The two levels have exclusive ownership at rest."""

    def __init__(self, device, capacity, slots=None):
        if capacity < 0 or (slots is not None and slots < 0):
            raise ValueError("negative cache capacity")
        self.device = device
        self.capacity, self.slots = capacity, slots
        self.hot, self.cold = OrderedDict(), {}
        self.used = self.hits = self.misses = self.transferred = 0

    def _fits(self, size):
        return self.used + size <= self.capacity and (
            self.slots is None or len(self.hot) < self.slots
        )

    def seed(self, key, data):
        if self._fits(data.nbytes):
            self.hot[key] = data.to(self.device, copy=True)
            self.used += data.nbytes
        else:
            self.cold[key] = (
                data.pin_memory() if self.device.type == "cuda" else data.clone()
            )

    def access(self, key):
        if key in self.hot:
            self.hits += 1
            self.hot.move_to_end(key)
            return self.hot[key]
        self.misses += 1
        data = self.cold[key]
        self.transferred += data.nbytes
        if self.slots == 0 or data.nbytes > self.capacity:
            return data.to(self.device, non_blocking=True)
        while not self._fits(data.nbytes):
            victim = next(iter(self.hot))
            x = self.hot[victim]
            host = torch.empty_like(x, device="cpu", pin_memory=x.is_cuda)
            host.copy_(x, non_blocking=True)
            if x.is_cuda:
                x.record_stream(torch.cuda.current_stream(x.device))
            self.hot.popitem(last=False)
            self.used -= x.nbytes
            self.cold[victim] = host
        # A miss can follow a same-batch eviction. Both copies run in the same
        # transfer stream, and the pinned allocator retains the source until done.
        value = data.to(self.device, non_blocking=True)
        self.hot[key] = value
        del self.cold[key]
        self.used += value.nbytes
        return value

    def stats(self):
        return {
            "hits": self.hits,
            "misses": self.misses,
            "bytes_transferred": self.transferred,
            "resident_bytes": self.used,
            "pinned_host_bytes": sum(t.nbytes for t in self.cold.values()),
        }


class ExpertBank:
    def __init__(self, root, c, meta, tables, device, cache, verify):
        self.c, self.tables, self.device, self.cache = (
            c,
            tables,
            device,
            cache,
        )
        self.rates, self.slabs, self.pending = {}, {}, {}
        self.single_route = replace(c, top_k=1)
        self.transfer = (
            torch.cuda.Stream(device)
            if cache is not None and device.type == "cuda"
            else None
        )
        self.mixed = None
        self.rate_ids = {}
        if meta["format"] == MIXED_FORMAT:
            validate_books(tables)
            self.mixed = kernels.MixedBank(c, tables)
            sizes = [meta["expert_record_bytes"][r] for r in meta["expert_rate_table"]]
        for key, layer in meta["layers"].items():
            i = int(key)
            if self.mixed:
                rates = self.rates[i] = layer["expert_rate_ids"]
                offsets = layer["expert_offsets"]
                shape = (offsets[-1] + sizes[rates[-1]],)
            else:
                rate = self.rates[i] = layer["rate"]
                shape = (c.experts, codec.expert_bytes(c.latent, c.expert_hidden, rate))
            host = ChunkedFileReader.load(
                root / expert_path(i), torch.empty(shape, dtype=torch.uint8)
            )
            # Hash the buffer we just filled, avoiding a second read of every bank.
            if (
                verify
                and hashlib.sha256(raw(host)).hexdigest()
                != meta["files"][expert_path(i)]["sha256"]
            ):
                raise ValueError(f"SHA-256 mismatch for layer {i}")
            if self.mixed:
                self.rate_ids[i] = torch.tensor(rates, dtype=torch.uint8, device=device)
            if cache is None:
                self.slabs[i] = (
                    (
                        host.to(device),
                        torch.tensor(offsets, dtype=torch.int64, device=device),
                        self.rate_ids[i],
                    )
                    if self.mixed
                    else host.to(device)
                )
            else:
                # CUDA's caching allocator reuses blocks on the allocating
                # stream. Allocate seeds where all later replacements live.
                with (
                    torch.cuda.stream(self.transfer) if self.transfer else nullcontext()
                ):
                    for e in range(c.experts):
                        if self.mixed:
                            pos = offsets[e]
                            record = host[pos : pos + sizes[rates[e]]]
                        else:
                            record = host[e]
                        cache.seed((i, e), record)

    def close(self):
        if self.transfer is not None:
            self.transfer.synchronize()
            if self.device.type == "cuda":
                self.transfer = None
        self.mixed = None
        self.rate_ids.clear()
        self.pending.clear()
        self.slabs.clear()
        if self.cache is not None:
            self.cache.hot.clear()
            self.cache.cold.clear()
            self.cache.used = 0
            self.cache = None

    def compact(self, i, active):
        if self.mixed is None:
            return torch.stack(list(active.values()))
        offsets = []
        pos = 0
        for record in active.values():
            offsets.append(pos)
            pos += record.nbytes

        def send(values, dtype):
            return torch.tensor(
                values, dtype=dtype, pin_memory=self.transfer is not None
            ).to(self.device, non_blocking=True)

        return (
            torch.cat(list(active.values())),
            send(offsets, torch.int64),
            send([self.rates[i][e] for e in active], torch.uint8),
        )

    def prefetch(self, prefix, ids, weights):
        """The shortcut router runs before the GDP/DSA mixer, so its IDs are final."""
        i = int(prefix.split(".")[1])
        if i not in self.rates:
            return
        if ids.size(-2) >= 5:
            # Collect route IDs while the independent mixer runs.
            if self.transfer is None:
                self.pending[i] = ids, None
            else:
                ticket = torch.empty_like(ids, device="cpu", pin_memory=True)
                ticket.copy_(ids, non_blocking=True)
                self.pending[i] = (
                    ticket,
                    torch.cuda.current_stream(self.device).record_event(),
                )
            return
        # Replay in token-major order, including duplicates. A tiny cache may
        # evict a requested record before the mixer finishes. Keep the live batch
        # independent of eviction and compact it once, in the copy stream.
        sequence = ids.flatten().tolist()
        stream = self.transfer
        if stream is not None:
            stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            active = {}
            for e in sequence:
                active[e] = self.cache.access((i, e))
            records = self.compact(i, active)
            ordinal = {key: j for j, key in enumerate(active)}
            index = torch.tensor(
                [ordinal[e] for e in sequence],
                dtype=torch.long,
                pin_memory=stream is not None,
            )
            remap = index.to(self.device, non_blocking=True).view_as(ids)
            self.pending[i] = records, remap

    def prefill(self, i, x, ids):
        """Queue each missing record once, without disturbing decode addresses.

        Keep the existing hot tensors in place. A pair of byte buffers holds
        only the current and following batches of cold records. The copy stream
        waits for a batch's last reader before overwriting its buffer.
        """
        cache, stream, c = self.cache, self.transfer, self.c
        ticket, ready = self.pending.pop(i)
        if ready is not None:
            ready.synchronize()
        sorted_ids, order = ticket.flatten().sort()
        experts, counts = sorted_ids.unique_consecutive(return_counts=True)
        batches, batch = [], {}
        start = end = used = 0
        for e, count in zip(experts.tolist(), counts.tolist(), strict=True):
            key = i, e
            cold = key not in cache.hot
            record = cache.cold[key] if cold else cache.hot[key]
            size = record.nbytes if cold else 0
            if batch and (used + size > 96 << 20 or end + count - start > 4096):
                batches.append((batch, start, end, used))
                batch, start, used = {}, end, 0
            batch[e] = record
            used += size
            end += count
            cache.hits += count - int(cold)
            cache.misses += int(cold)
            cache.transferred += size
        batches.append((batch, start, end, used))
        out = x.new_empty(ids.numel(), c.latent)
        current = torch.cuda.current_stream(self.device) if stream else None
        if stream:
            stream.wait_stream(current)
            # Match the resident GEMM shape. Rotating after repeating
            # tokens changes FP32 reduction order at the FP8 boundary.
            x = kernels.expert_input(x, c, None if self.mixed else self.rates[i])
            width = max(n for _, _, _, n in batches)
            buffers = [
                torch.empty(width, dtype=torch.uint8, device=self.device)
                for _ in batches[:2]
            ]
            events = [None, None]
        for j, (batch, start, end, _) in enumerate(batches):
            rows = order[start:end]
            route = sorted_ids[start:end].view(1, -1, 1)
            addr = records = None
            if stream:
                slot = j % 2
                scratch = buffers[slot]
                with torch.cuda.stream(stream):
                    if events[slot] is not None:
                        stream.wait_event(events[slot])
                    pointers = [0] * c.experts
                    offset = 0
                    for e, data in batch.items():
                        if not data.is_cuda:
                            dst = scratch[offset : offset + data.nbytes]
                            dst.copy_(data, non_blocking=True)
                            offset += data.nbytes
                            data = batch[e] = dst
                        pointers[e] = data.data_ptr()
                    addr = torch.tensor(pointers, pin_memory=True).to(
                        self.device, non_blocking=True
                    )
                    rows = rows.pin_memory().to(self.device, non_blocking=True)
                    route = route.pin_memory().to(self.device, non_blocking=True)
                current.wait_stream(stream)
                for tensor in (addr, rows, route):
                    tensor.record_stream(current)
                if self.mixed:
                    records = (None, None, self.rate_ids[i])
            else:
                records = self.compact(i, batch)
                route = torch.searchsorted(torch.tensor(list(batch)), route)
            z = x.reshape(-1, c.latent)[rows // c.top_k].unsqueeze(0)
            if self.mixed:
                y = self.mixed.run(
                    records,
                    z,
                    route,
                    slot_addr=addr,
                    prepared=x.is_cuda,
                    block=16 if ids.numel() > 128 else 1,
                )
            else:
                rate = self.rates[i]
                y = kernels.moe(
                    z,
                    route,
                    self.single_route,
                    rate,
                    records=records,
                    slot_addr=addr,
                    table=self.tables[rate],
                    live=batch,
                    prepared=x.is_cuda,
                    block=16,
                )
            out.index_copy_(0, rows, y.reshape(-1, c.latent))
            if stream:
                events[slot] = current.record_event()
        return out.view(*ids.shape, c.latent)

    def __call__(self, prefix, x, ids):
        i = int(prefix.split(".")[1])
        if self.cache is None:
            records = self.slabs[i]
            if not self.mixed and ids.size(-2) >= 5:
                rate = self.rates[i]
                return kernels.moe(
                    x, ids, self.c, rate, records=records, table=self.tables[rate]
                )
        elif ids.size(-2) >= 5:
            return self.prefill(i, x, ids)
        else:
            records, ids = self.pending.pop(i)
            if self.transfer is not None:
                current = torch.cuda.current_stream(self.device)
                current.wait_stream(self.transfer)
                for buf in records if self.mixed else (records,):
                    buf.record_stream(current)
                ids.record_stream(current)
        if self.mixed:
            return self.mixed.run(records, x, ids)
        c, rate = self.c, self.rates[i]
        table = self.tables[rate]
        if x.is_cuda:
            fields = iter(codec.batch_parts(records, c.latent, c.expert_hidden, rate))
        else:
            active, inv = ids.unique(sorted=True, return_inverse=True)
            decoded = codec.decode_batch(
                records[active],
                c.latent,
                c.expert_hidden,
                rate,
                table=table,
                dtype=x.dtype,
            )

        def project(z, repeat):
            if c.mx_activations:
                z = fp8_round(z, 32)
            if x.is_cuda:
                return routed(z, next(fields), next(fields), table, rate, ids, repeat)
            w = next(decoded)[inv]
            z = z.view(*ids.shape[:-1], -1, 1, z.size(-1))
            return (w.float() * z.float()).sum(-1).to(x.dtype)

        first = project(x, c.top_k)
        return project(clamped_relu2(first, c.clamp, routed=True), 1)


class M5PackedRuntime(Mistral5NanoModel):
    _live: ClassVar[WeakSet] = WeakSet()

    def __init__(
        self,
        tier_dir,
        *,
        device="cuda",
        resident=None,
        preset="all",
        cache_slots=None,
        cache_bytes=None,
        verify=True,
    ):
        root = Path(tier_dir)
        device = torch.device(device)
        c = config(root)
        # Hash the bytes we actually parse. A later export may replace the
        # directory before a long evaluation writes its receipt.
        manifest = (root / "manifest.json").read_bytes()
        meta = json.loads(manifest)
        if meta.get("smoke"):
            raise ValueError("expected a complete Nano tier")
        if verify:
            verify_tier(root, meta, defer_expert_hashes=True)
        else:
            validate_layers(meta, c, c.moe_indices, codec.expert_bytes)
        if preset not in meta["presets"]:
            raise ValueError(f"unknown preset {preset}")
        if resident is None:
            resident = preset == "all" and cache_bytes is None and cache_slots is None
        if resident and (
            preset != "all" or cache_bytes is not None or cache_slots is not None
        ):
            raise ValueError("a bounded cache requires streaming mode")
        if device.type == "cuda":
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        store = DiskEmbeddingStore(root / "embed_bf16", c.dim, c.vocab_size)
        try:
            tables = {
                k: v.to(device) for k, v in load_pt(root / "codebooks.pt").items()
            }
            weights = {}
            data = load_file(root / "spine.safetensors")
            dense = {}
            for name, info in meta["spine"]["matrices"].items():
                dense[name] = packed_matrix(data, name, info, device)
            weights.update(
                {
                    k: v.to(device)
                    for k, v in data.items()
                    if not k.endswith((".codes", ".scales", ".biases"))
                }
            )
            limit = (
                meta["presets"][preset]["expert_cache_bytes"]
                if cache_bytes is None
                else cache_bytes
            )
            cache = None if resident else ExpertCache(device, limit, cache_slots)
            bank = ExpertBank(root, c, meta, tables, device, cache, verify)
            super().__init__(
                c,
                weights,
                embed_store=store,
                experts=bank,
                dtype=torch.bfloat16,
                recurrence=cuda_delta if device.type == "cuda" else None,
            )
        except Exception:
            store.close()
            raise
        self.meta, self.tables, self.dense, self.cache = meta, tables, dense, cache
        self.tier_receipt = {
            "tier_dir_name": root.name,
            "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        }
        self.w.linear = self._linear
        if cache is not None:
            self.w.on_route = bank.prefetch
        self.eval()
        self._live.add(self)

    def _linear(self, x, name):
        key = name + ".weight"
        if key not in self.dense:
            return F.linear(x, self.w[key].to(x.dtype))
        p = self.dense[key]
        return kernels.dense(
            x, p, self.tables.get(p["rate"]), head=key == "output.weight"
        )

    def logits(self, hidden):
        return self._linear(hidden.float(), "output")

    def close(self):
        self.embed_store.close()
        self.w.on_route = self.w.on_mixer = None
        self.w.linear = None
        if self.w.experts is not None:
            self.w.experts.close()
        self.w.experts = None
        self.w.base.clear()
        self.cache = None
        self.dense.clear()
        self.tables.clear()
        # Captured graphs borrow the cached rotations and bit tables.
        # Keep them until the last model sharing those constants closes.
        self._live.discard(self)
        if not self._live:
            codec._factors.cache_clear()
            kernels._offsets.cache_clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def load_tier(tier_dir, **kwargs):
    return M5PackedRuntime(tier_dir, **kwargs)
