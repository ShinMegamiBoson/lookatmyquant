"""Shared lifecycle, cache policy, and throughput counters."""

import resource
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter

from runtime_mlx.runtime import StatePromptCache, prefill_checkpoints

from . import arch


def settings(manifest, preset, cache_mb, expand_threshold):
    mb, threshold = manifest["presets"][preset]
    if cache_mb is not None:
        mb = cache_mb
    capacity = (
        int(mb * 1_000_000) if mb is not None else sum(manifest["files"].values())
    )
    if expand_threshold is None:
        expand_threshold = manifest.get("expand_thresholds") or threshold
    return capacity, expand_threshold


class BundleExpertBank(arch.ExpertBank):
    """Only packed bytes enter the resident slabs and LRU."""

    decode_state = None

    def __init__(
        self, root, m, devices, tables, capacity, threshold, host_ram_cache, resident
    ):
        self.devices, self.tables = devices, tables
        self.reproducible = True
        self.local_tables = {}
        self.packed = {}
        # Streamed QAD scales are separate from the evictable code records.
        self.live_scales = {}
        self.rotations = {}
        self.pending_expansions = {}
        self.config = c = arch.DeepSeekV41Config(**m["config"])
        self.layers = m["layers"]
        self.stock = m["tier"] == "mxfp4"
        self.frozen_spine = root / m["frozen_spine"] if "frozen_spine" in m else None
        self.thresholds = threshold if isinstance(threshold, list) else None
        self.threshold = threshold if m["tier"] == "stacked_cond" else None
        if self.thresholds is not None:
            self.threshold = self.thresholds[0]
        self.routed = self.expanded = 0
        self.lru = self.cache_type(
            capacity, host_ram_cache=host_ram_cache, upload=self.upload
        )
        self.slabs = {}
        self.mxfp4 = {}
        # Stream the host residuals in layer order while the device loads its
        # independent base weights. Only one worker owns the LRU during setup.
        pending = []
        with ThreadPoolExecutor(max_workers=1) as loader:
            for i, layer in enumerate(self.layers):
                if layer.get("source") == "hf":
                    continue
                for part in (
                    ("base", "res") if self.threshold is not None else ("single",)
                ):
                    info = layer[part]
                    args = i, root / info["path"], info["stride"], c.n_routed_experts
                    if not resident and part == "res" and host_ram_cache:
                        pending.append(loader.submit(self.lru.register, *args))
                    elif not resident and (part == "res" or m["tier"] == "pure_lru"):
                        self.lru.register(*args)
                    else:
                        self.slabs[i, part] = self.load_slab(*args)
            for job in pending:
                job.result()

    def _fetch(self, i, e, part):
        raw = self.slabs[i, part][e] if (i, part) in self.slabs else self.lru.get(i, e)
        live = self.live_scales.get((i, part))
        if live:
            return self.decode(
                i, raw, self.layers[i][part], row_scales=[s[e] for s in live]
            )
        return self.decode(i, raw, self.layers[i][part])

    def get(self, layer_id, expert_id, expand=False):
        i, e = layer_id, expert_id
        if self.layers[i].get("source") == "hf":
            return None
        if self.threshold is None:
            return self._fetch(i, e, "single")
        base = self._fetch(i, e, "base")
        if not expand:
            return base
        res = self._fetch(i, e, "res")
        return tuple(a + b for a, b in zip(base, res))


def peak_host_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


class PromptCache(StatePromptCache):
    """DeepSeek attention, compression and token history snapshots."""


@dataclass
class _Snapshot:
    position: int
    batch: int
    cache: dict
    history: object
    hidden: object
    nbytes: int


def stream_generate(model, prompt=None, *, prompt_cache=None, checkpoint_prefix=None, **options):
    """Scope cache options to this generation, including early stream cancellation."""
    from .generation import stream_generate as generate

    stats = options.get("stats_out")
    if stats is not None:
        stats["prompt_cached_tokens"] = 0
    model._prompt_request = (prompt_cache, checkpoint_prefix, stats)
    try:
        yield from generate(model, prompt, **options)
    finally:
        model._prompt_request = None


def generation_prefill(model, ids, visual, spec):
    prompts, checkpoint, stats = getattr(model, "_prompt_request", None) or (None, None, None)
    if visual or prompts is None:
        if spec:
            return model.prefill(ids, return_hidden=True, **visual)
        return model.prefill(ids, **visual), None

    start, snap = prompts.match(ids, (model, spec))
    hidden = model.restore_state(snap) if snap is not None else None
    del snap
    if stats is not None:
        stats["prompt_cached_tokens"] = start
    for end in (*prefill_checkpoints(start, len(ids), checkpoint), len(ids)):
        result = model.prefill(ids[start:end], start_pos=start, return_hidden=spec)
        if spec:
            logits, part = result
            # The first draft consumes target states for the entire prefix.
            hidden = part if hidden is None else model.ops.cat((hidden, part), 1)
        else:
            logits = result
        if end < len(ids):
            size = model.snapshot_state(hidden, copy=False).nbytes
            prompts.store(ids[:end], size, lambda: model.snapshot_state(hidden), shared=end == checkpoint)
        start = end
    return logits, hidden


class BundleRuntime:
    def stream_generate(self, prompt=None, **options):
        return stream_generate(self, prompt, **options)

    def _state(self, cache, history, hidden, *, copy):
        size = 0

        def tensor(x):
            nonlocal size
            if x is None:
                return None
            size += x.nbytes
            return self._copy_tensor(x) if copy else x

        buffers = {}
        for name, value in cache.items():
            if isinstance(value, arch._Cache):
                # Copy the compressed/index rows, never the mutable growable wrapper.
                saved = arch._Cache(self.ops, value.limit)
                saved.data = tensor(value.data)
            elif isinstance(value, tuple):
                saved = tuple(map(tensor, value))  # unfinished compression group
            else:
                saved = tensor(value)  # sliding attention window or ring
            buffers[name] = saved
        return _Snapshot(self.position, self.batch, buffers, tensor(history), tensor(hidden), size)

    def snapshot_state(self, hidden=None, *, copy=True):
        if self._verify_tail is not None:
            raise ValueError("cannot snapshot uncommitted tokens")
        if getattr(self, "_decode_engine", None) is not None:
            self._release_decode()
        history = None
        if self.engram_hash is not None:
            history = self.engram_hash.cache[:self.batch, :self.position]
        return self._state(self.cache, history, hidden, copy=copy)

    def restore_state(self, snap):
        self.reset_cache()
        self.position, self.batch = snap.position, snap.batch
        self.cache = self._state(snap.cache, None, None, copy=True).cache
        if snap.history is not None:
            self.engram_hash.cache[:self.batch, :self.position] = snap.history
        return snap.hidden

    def setup(
        self,
        config,
        ops,
        weights,
        devices,
        expert_bank,
        embed,
        stores,
        token_map,
        tokenizer,
        kv_dtype,
    ):
        path = getattr(expert_bank, "frozen_spine", None)
        if path:
            weights = self._read_weights(path, devices) | weights
        super().setup(
            config,
            ops,
            weights,
            devices,
            expert_bank,
            embed,
            stores,
            token_map,
            tokenizer,
            kv_dtype,
        )

    def _moe(self, prefix, x, i, image_mask):
        bank = self.expert_bank
        if getattr(bank, "thresholds", None) is not None and i < self.config.n_layers:
            bank.threshold = bank.thresholds[i]
        return super()._moe(prefix, x, i, image_mask)

    def close(self):
        if hasattr(self, "_release_decode"):
            self._release_decode(discard=True)
        self.expert_bank.lru.close()
        if getattr(self, "dense_cache", None) is not None:
            self.dense_cache.clear()
        self.expert_bank.slabs.clear()
        if hasattr(self.expert_bank, "packed"):
            self.expert_bank.packed.clear()
        if hasattr(self.expert_bank, "mxfp4"):
            self.expert_bank.mxfp4.clear()
        if self.embed_store is not None:
            self.embed_store.close()
        for store in self.engram_stores.values():
            store.close()
        self.reset_cache()
        self.weights.clear()
        for attr in ("vision", "aligner", "draft_experts"):
            if hasattr(self, attr):
                setattr(self, attr, None)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def lru(self):
        return self.expert_bank.lru

    def prefill(self, ids, *, chunk_size=512, start_pos=0, **kwargs):
        ids = self.ops.host_ids(ids)
        if ids.ndim == 1:
            ids = ids[None]
        if chunk_size <= 0:
            raise ValueError("invalid prefill chunk size")
        # Limit the sparse gather and hierarchical score matrix working set.
        if "images" in kwargs or "token_types" in kwargs:
            chunk_size = ids.shape[1]
        outputs, hidden = [], []
        start = perf_counter()
        for pos in range(0, ids.shape[1], chunk_size):
            result = self(ids[:, pos : pos + chunk_size], start_pos + pos, **kwargs)
            if kwargs.get("return_hidden"):
                logits, part = result
                hidden.append(part)
            else:
                logits = result
            self.sync(logits)
            if kwargs.get("full_logits"):
                outputs.append(logits)
        self._prefill = ids.shape[0] * ids.shape[1] / (perf_counter() - start)
        self._decode = self._duration = 0
        logits = self.ops.cat(outputs, 1) if outputs else logits
        if hidden:
            return logits, self.ops.cat(hidden, 1) if len(hidden) > 1 else hidden[0]
        return logits

    def decode(self, token_ids):
        ids = self.ops.host_ids(token_ids).reshape(self.batch, -1)
        start = perf_counter()
        logits = self(ids, self.position)
        self.sync(logits)
        self._duration = getattr(self, "_duration", 0) + perf_counter() - start
        self._decode = getattr(self, "_decode", 0) + ids.shape[0] * ids.shape[1]
        return logits

    def telemetry(self):
        bank, lru = self.expert_bank, self.lru
        n = max(lru.tokens, 1)
        expanded = bank.expanded + sum(
            int(count) for count in getattr(bank, "pending_expansions", {}).values()
        )
        return {
            "prefill_tok_s": getattr(self, "_prefill", 0.0),
            "decode_tok_s": getattr(self, "_decode", 0)
            / max(1.0e-12, getattr(self, "_duration", 0)),
            "peak_host_ram_gb": peak_host_bytes() / 1.0e9,
            "cold_io_mb_per_tok": lru.cold_bytes_per_token / 1.0e6,
            "cold_ssd_mb_per_tok": lru.ssd_bytes / n / 1.0e6,
            "lru_hit_rate": lru.hit_rate,
            "lru_hits": lru.hits,
            "lru_misses": lru.misses,
            "evictions": lru.evictions,
            "cold_bytes": lru.cold_bytes,
            "expand_frac": expanded / max(bank.routed, 1),
            "engram_io_ms_per_tok": sum(
                store.io_ms for store in self.engram_stores.values()
            )
            / n,
        }
