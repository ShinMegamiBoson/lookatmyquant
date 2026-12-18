"""Packed Nano inference with an exact, byte-bounded global expert cache."""

import hashlib
import json
from collections import OrderedDict
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from . import codecs as codec
from . import packed_cuda as kernels
from .arch import Mistral5NanoModel, clamped_relu2, fp8_round
from .disk_stores import ChunkedFileReader, DiskEmbeddingStore
from .kernels import cuda_delta
from .pack_layers import config, expert_path, load_pt, packed_matrix, raw, verify_tier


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
        self.transfer = (
            torch.cuda.Stream(device)
            if cache is not None and device.type == "cuda"
            else None
        )
        for key, layer in meta["layers"].items():
            i, rate = int(key), layer["rate"]
            size = codec.expert_bytes(c.latent, c.expert_hidden, rate)
            host = ChunkedFileReader.load(
                root / expert_path(i), torch.empty(c.experts, size, dtype=torch.uint8)
            )
            # Hash the buffer we just filled, avoiding a second read of every bank.
            if (
                verify
                and hashlib.sha256(raw(host)).hexdigest()
                != meta["files"][expert_path(i)]["sha256"]
            ):
                raise ValueError(f"SHA-256 mismatch for layer {i}")
            self.rates[i] = rate
            if cache is None:
                self.slabs[i] = host.to(device)
            else:
                for e, record in enumerate(host):
                    cache.seed((i, e), record)

    def close(self):
        if self.transfer is not None:
            self.transfer.synchronize()
        self.pending.clear()
        self.slabs.clear()
        if self.cache is not None:
            self.cache.hot.clear()
            self.cache.cold.clear()
            self.cache.used = 0
            self.cache = None

    def prefetch(self, prefix, ids, weights):
        """The shortcut router runs before the GDP/DSA mixer, so its IDs are final."""
        i = int(prefix.split(".")[1])
        if i not in self.rates:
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
            keys = sorted(active)
            records = torch.stack([active[e] for e in keys])
            ordinal = {key: j for j, key in enumerate(keys)}
            index = torch.tensor(
                [ordinal[e] for e in sequence],
                dtype=torch.long,
                pin_memory=stream is not None,
            )
            remap = index.to(self.device, non_blocking=True).view_as(ids)
            self.pending[i] = records, remap

    def __call__(self, prefix, x, ids):
        i = int(prefix.split(".")[1])
        if self.cache is None:
            records = self.slabs[i]
        else:
            records, ids = self.pending.pop(i)
            if self.transfer is not None:
                current = torch.cuda.current_stream(self.device)
                current.wait_stream(self.transfer)
                records.record_stream(current)
                ids.record_stream(current)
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
                return kernels.routed(
                    z, next(fields), next(fields), table, rate, ids, repeat
                )
            w = next(decoded)[inv]
            z = z.view(*ids.shape[:-1], -1, 1, z.size(-1))
            return (w.float() * z.float()).sum(-1).to(x.dtype)

        first = project(x, c.top_k)
        return project(clamped_relu2(first, c.clamp, routed=True), 1)


class M5PackedRuntime(Mistral5NanoModel):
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
                weights.pop(name, None)
            weights.update(
                {
                    k: v.to(device)
                    for k, v in data.items()
                    if not k.endswith((".codes", ".scales"))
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

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def load_tier(tier_dir, **kwargs):
    return M5PackedRuntime(tier_dir, **kwargs)
