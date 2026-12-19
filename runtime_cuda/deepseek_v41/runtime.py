"""DeepSeek bundle inference on CUDA, MPS and CPU. Shared streaming policy for MLX."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open

from deepseek_v41 import runtime as shared
from deepseek_v41.bundle import companions as resolve_companions
from deepseek_v41.bundle import open_stores, prepare
from deepseek_v41.runtime import stream_generate

from . import arch, disk_stores
from . import codecs as codes
from . import triton_kernels as fast
from .disk_stores import UnifiedExpertLRU

__all__ = [
    "CUDARuntime",
    "HFMxfp4Runtime",
    "companions",
    "load_deepseek_v41",
    "stream_generate",
]


def is_backbone(name):
    return not (
        name.startswith(("vision.", "aligner.", "image_", "mtp."))
        or name == "embed.weight"
        or ".engram.embed." in name
    )


def _drop_shard_cache(path):
    """Best effort on platforms/filesystems that implement POSIX_FADV_DONTNEED."""
    try:
        with open(path, "rb") as shard:
            os.posix_fadvise(shard.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


def _load_hf(directory, select, devices, config=None):
    """One serial shard stream per device. Copy from the mapping into final storage."""
    root = Path(directory)
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    groups = defaultdict(lambda: defaultdict(list))
    for key, shard in index.items():
        name = next(iter(arch.normalize_checkpoint({key: None})), None)
        if name and select(name):
            groups[torch.device(arch.weight_device(name, devices))][shard].append(
                (key, name)
            )

    def load_device(device):
        state, slabs, seen = {}, {}, set()
        cuda = device.type == "cuda"
        for shard, names in sorted(groups[device].items()):
            path = root / shard
            try:
                with safe_open(path, framework="pt", device="cpu") as f:
                    for key, name in names:
                        if config is None or ".ffn.experts." not in name:
                            # CPU tensors must not retain a view of the shard mapping.
                            state[name] = f.get_tensor(key).to(
                                device, copy=True, non_blocking=cuda
                            )
                            continue
                        _, layer, _, _, expert, proj, suffix = name.split(".")
                        i, e, j = int(layer), int(expert), codes.NAMES.index(proj)
                        count = config.n_routed_experts
                        if i not in slabs:
                            slabs[i] = tuple(
                                tuple(
                                    torch.empty(
                                        (count, m, n // divisor),
                                        dtype=torch.uint8,
                                        device=device,
                                    )
                                    for divisor in (2, 32)
                                )
                                for m, n, _, _ in codes.expert_layout(
                                    config.dim, config.moe_inter_dim, "mxfp4"
                                )
                            )
                        field = ("weight", "scale").index(suffix)
                        if not 0 <= e < count or (i, e, j, field) in seen:
                            raise ValueError(
                                f"invalid or duplicate expert tensor {name}"
                            )
                        target = slabs[i][j][field][e]
                        src = f.get_tensor(key)
                        if src.element_size() != 1 or src.shape != target.shape:
                            raise ValueError(f"unexpected MXFP4 layout in {name}")
                        target.copy_(src.view(torch.uint8), non_blocking=cuda)
                        del src
                        seen.add((i, e, j, field))
                    if cuda:
                        # Finish every DMA from this mapping before relinquishing it.
                        torch.cuda.current_stream(device).synchronize()
            finally:
                _drop_shard_cache(path)
        if slabs and len(seen) != len(slabs) * config.n_routed_experts * 6:
            raise ValueError("incomplete MXFP4 layer")
        return state, slabs

    if len(groups) == 1:
        return load_device(next(iter(groups)))
    state, slabs = {}, {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for weights, experts in pool.map(load_device, groups):
            state.update(weights)
            slabs.update(experts)
    return state, slabs


def hf_tensors(directory, select, devices):
    yield from _load_hf(directory, select, devices)[0].items()


def load_hf_mxfp4_slabs(directory, config, devices, select=is_backbone):
    """Return the non-expert state and layer -> ((w1,s1), (w2,s2), (w3,s3))."""
    return _load_hf(directory, select, devices, config)


def _read_weights(path, devices):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        state = {}
        keys = f.keys()
        for key in keys:
            name = next(iter(arch.normalize_checkpoint({key: None})), None)
            if name is not None:
                dev = (
                    "cpu"
                    if name == "engram_token_map"
                    else arch.weight_device(name, devices)
                )
                state[name] = f.get_tensor(key).to(dev)
        return state


class BundleExpertBank(shared.BundleExpertBank):
    cache_type = UnifiedExpertLRU
    dtype = torch.float32

    def load_slab(self, i, path, stride, count):
        src = torch.from_file(str(path), size=stride * count, dtype=torch.uint8)
        slab = src.to(self.devices[i], copy=True).reshape(count, stride)
        del src
        _drop_shard_cache(path)
        return slab

    def upload(self, i, raw):
        return raw.to(self.devices[i], non_blocking=raw.is_pinned())

    def decode(self, i, raw, info, *, row_scales=None):
        c = self.config
        blob = codes.ExpertBlob(raw, c.dim, c.moe_inter_dim, info["rate"], info["seed"])
        return codes.decode_expert_single_rate(
            blob,
            tables=self.tables_on(raw.device),
            dtype=torch.float32 if self.reproducible else self.dtype,
            reproducible=self.reproducible,
            row_scales=row_scales,
        )

    def tables_on(self, device):
        if device not in self.local_tables:
            self.local_tables[device] = {
                k: v.to(device) for k, v in self.tables.items()
            }
        return self.local_tables[device]

    def rotation(self, device, n, seed):
        key = device, n, seed
        if key not in self.rotations:
            tables = self.tables_on(device)
            b, signs = (tables[k] for k in codes.rotation_keys(n, seed))
            self.rotations[key] = (b.bfloat16() if device.type == "cuda" else b, signs)
        return self.rotations[key]

    def _packed_bank(self, i, part, ids, flags=None):
        key = i, part
        if key in self.packed:
            return self.packed[key]
        c = self.config
        info = self.layers[i][part]
        rate, seed = info["rate"], info["seed"]
        tables = self.tables_on(ids.device)
        rotations = tuple(
            self.rotation(ids.device, n, seed) for n in (c.dim, c.moe_inter_dim)
        )
        offset, projections = 0, []
        for m, n, size, scales in codes.expert_layout(c.dim, c.moe_inter_dim, rate):
            projections.append((m, n, offset, offset + size))
            offset += size + scales
        slab = self.slabs.get(key)
        records = ()
        if slab is not None:
            addresses = torch.arange(len(slab), device=ids.device, dtype=torch.int64)
            addresses.mul_(slab.stride(0)).add_(slab.data_ptr())
        elif (
            part == "res"
            and self.decode_state is not None
            and self.decode_state.streaming
        ):
            state = self.decode_state
            if state.route_boundary is not None:
                state.hit_count.add_(flags.sum())
                state.route_boundary(i, ids.masked_fill(~flags, -1))
            else:
                fast.triton_check_lru_misses(ids, flags, i, state)
            addresses = state.slot_addr[i]
        else:
            # Only a disk-backed bank needs a host decision. Transfer one compact
            # list, fetch each distinct record once, and retain references until
            # all three kernels have been enqueued, even across LRU evictions.
            wanted = ids if flags is None else ids.masked_fill(~flags, -1)
            addresses, records = self.lru.get_many(i, wanted)
            if not records:
                return None
        bank = fast.PackedBank(
            addresses,
            tables[rate].contiguous(),
            int(2 * codes.RATES[rate]),
            tuple(projections),
            rotations,
            records,
            self.live_scales.get(key, ()),
        )
        if slab is not None:
            self.packed[key] = bank
        return bank

    def forward_routed(self, i, x, ids, weights, flags):
        if self.stock:
            if (i, "single") not in self.slabs:
                return None
            c = self.config
            blob = codes.ExpertBlob(
                self.slabs[i, "single"], c.dim, c.moe_inter_dim, "mxfp4"
            )
            w1, w2, w3 = [(w, s) for w, s, _ in blob.parts()]
            return fast.triton_mxfp4_moe_forward(
                x, *w1, *w3, *w2, ids, weights, c.swiglu_limit
            )
        if flags is None:
            base, res = self._packed_bank(i, "single", ids), None
        else:
            base = self._packed_bank(i, "base", ids)
            res = self._packed_bank(i, "res", ids, flags)
            if self.decode_state is None:
                count = flags.sum()
                self.pending_expansions[x.device] = (
                    self.pending_expansions.get(x.device, 0) + count
                )
            elif not self.decode_state.streaming:
                self.decode_state.hit_count.add_(flags.sum())
        routed = (
            fast.triton_rtr_moe_decode
            if self.decode_state is not None
            else fast.triton_rtr_moe_forward
        )
        return routed(x, base, res, ids, weights, flags, self.config.swiglu_limit)

    def get(self, layer_id, expert_id, expand=False):
        i, e = layer_id, expert_id
        if self.layers[i].get("source") == "hf":
            return None
        if self.threshold is None:
            return self._fetch(i, e, "single")
        base = self._fetch(i, e, "base")
        if not expand:
            return base
        state = self.decode_state
        if state is not None and state.streaming:
            # Non-captured CPU oracle follows the same miss/skip/retry protocol.
            fast.triton_check_lru_misses(
                torch.tensor([e]), torch.tensor([True]), i, state
            )
            record = self.lru.entries[self.lru.starts[i] + e]
            if record is None:
                return base
            res = self.decode(i, record, self.layers[i]["res"])
        else:
            res = self._fetch(i, e, "res")
        return tuple(a + b for a, b in zip(base, res))


class _DraftExperts:
    """Load directly into routed slabs, avoiding a second GPU copy at startup."""

    def __init__(self, path, packed, c, device, state):
        rate = "rtr2" if packed else "mxfp4"
        self.limit = c.swiglu_limit
        self.slabs = {}
        self.banks = {}
        n = c.get_moe_config(c.n_layers)[0]
        stride = codes.expert_bytes(c.dim, c.moe_inter_dim, rate)
        parts = {}
        for j in range(c.n_mtp_layers):
            slab = torch.empty((n, stride), dtype=torch.uint8, device=device)
            self.slabs[j] = slab
            blob = codes.ExpertBlob(slab, c.dim, c.moe_inter_dim, rate)
            parts[j] = [(w, s) for w, s, _ in blob.parts()]
        seen = set()
        suffixes = ("codes", "scales") if packed else ("weight", "scale")
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for key in f.keys():  # noqa: SIM118 - safe_open is not iterable
                name = next(iter(arch.normalize_checkpoint({key: None})), None)
                if not name:
                    continue
                t = f.get_tensor(key)
                if ".ffn.experts." not in name:
                    state[name] = t.to(device)
                    continue
                _, layer, _, _, expert, proj, suffix = name.split(".")
                j, e = int(layer), int(expert)
                dst = parts[j][codes.NAMES.index(proj)][suffixes.index(suffix)][e]
                dst.view(torch.uint8).copy_(t.view(torch.uint8))
                seen.add(name)
        if len(seen) != 6 * n * c.n_mtp_layers:
            raise ValueError("incomplete DSpark expert slabs")
        if not packed:
            self.mx = parts
            return
        tables = {
            k.removeprefix("codebooks."): v
            for k, v in state.items()
            if k.startswith("codebooks.")
        }
        offset, projections = 0, []
        for rows, cols, size, scales in codes.expert_layout(
            c.dim, c.moe_inter_dim, rate
        ):
            projections.append((rows, cols, offset, offset + size))
            offset += size + scales
        rotations = []
        for width in (c.dim, c.moe_inter_dim):
            b, signs = (tables[k] for k in codes.rotation_keys(width, 0))
            rotations.append((b.bfloat16(), signs))
        for j, slab in self.slabs.items():
            addr = torch.arange(n, device=device, dtype=torch.int64)
            addr.mul_(stride).add_(slab.data_ptr())
            self.banks[j] = fast.PackedBank(
                addr,
                tables[rate],
                int(2 * codes.RATES[rate]),
                tuple(projections),
                tuple(rotations),
            )

    def __call__(self, j, x, ids, weights):
        if self.banks:
            return fast.triton_rtr_moe_decode(
                x, self.banks[j], None, ids, weights, None, self.limit
            )
        w1, w2, w3 = self.mx[j]
        return fast.triton_mxfp4_moe_forward(x, *w1, *w3, *w2, ids, weights, self.limit)


class CUDARuntime(shared.BundleRuntime, arch.DeepSeekV41Model):
    _read_weights = staticmethod(_read_weights)
    _decode_engine = None
    cuda_graph = False

    def __init__(
        self,
        directory,
        *,
        device_map="auto",
        dtype=torch.bfloat16,
        preset=None,
        cache_mb=None,
        expand_threshold=None,
        host_ram_cache=None,
        resident=False,
        token_map=None,
        tokenizer=None,
        kv_dtype="fp4",
        reproducible=False,
        engram_dir=None,
        engram_format=None,
        dspark_dir=None,
        dspark_variant=None,
        vision_dir=None,
        load_dspark=False,
        dspark_path=None,
        dspark_packed=None,
        load_vision=False,
        hf_slabs=None,
        cuda_graph=True,
    ):
        root = Path(directory)
        m = codes.read_manifest(root)
        c = arch.DeepSeekV41Config(**m["config"])
        paths, preset, host_ram_cache = prepare(
            root,
            m,
            "cuda",
            preset,
            host_ram_cache,
            engram_dir=engram_dir,
            engram_format=engram_format,
            dspark_dir=dspark_dir,
            dspark_variant=dspark_variant,
            vision_dir=vision_dir,
        )
        load_dspark = (
            load_dspark or paths.dspark_dir is not None or dspark_path is not None
        )
        load_vision = load_vision or paths.vision_dir is not None
        if isinstance(token_map, (str, Path)) and Path(token_map).suffix == ".pt":
            token_map = torch.load(token_map, map_location="cpu", weights_only=True)
        if load_dspark and dspark_path is not None:
            path = Path(dspark_path).resolve()
            m.update(
                dspark_path=str(path),
                dspark_packed=bool(dspark_packed),
                dspark_manifest=str(path.parent / "manifest.json"),
            )
            m["companion_bytes"][str(path)] = path.stat().st_size
        capacity, threshold = shared.settings(m, preset, cache_mb, expand_threshold)
        total = sum(m["files"].values())
        if not resident and m["tier"] in ("pure_lru", "stacked_cond"):
            key = "res" if m["tier"] == "stacked_cond" else "single"
            streamed = sum(
                m["files"][layer[key]["path"]] for layer in m["layers"] if key in layer
            )
            total -= max(0, streamed - capacity)
        for link, enabled in (
            ("dspark_path", load_dspark),
            ("vision_path", load_vision),
        ):
            if enabled and m.get(link):
                total += (root / m[link]).stat().st_size
        devices = arch.resolve_devices(c, device_map, total)
        if (
            not reproducible
            and dtype == torch.bfloat16
            and devices[0].type == "cuda"
            and cache_mb is None
            and preset in m["presets"]
            and m["presets"][preset][0] is None
        ):
            resident = True
        weights = _read_weights(root / m["spine"], devices)
        mxfp4 = {}
        if "hf_dir" in m:
            unchanged = {
                i for i, layer in enumerate(m["layers"]) if layer.get("source") == "hf"
            }

            def untouched(name):
                return (
                    name.startswith("layers.")
                    and ".ffn.experts." in name
                    and int(name.split(".")[1]) in unchanged
                )

            if hf_slabs is not None:
                if hf_slabs.keys() != unchanged or any(
                    pairs[0][0].device != devices[i] for i, pairs in hf_slabs.items()
                ):
                    raise ValueError("incompatible partial-swap layers or devices")
                # close() clears the local mapping, never the caller's frozen slabs.
                mxfp4 = hf_slabs.copy()
            elif (
                devices[0].type == "cuda"
                and not reproducible
                and dtype == torch.bfloat16
            ):
                _, mxfp4 = load_hf_mxfp4_slabs(
                    root / m["hf_dir"], c, devices, untouched
                )
            else:
                weights.update(hf_tensors(root / m["hf_dir"], untouched, devices))
        fused_draft = (
            cuda_graph
            and not reproducible
            and dtype == torch.bfloat16
            and fast.available(devices[0])
        )
        if load_dspark and m.get("dspark_path") and not fused_draft:
            companion = root / m["dspark_path"]
            weights.update(_read_weights(companion, devices))
            if m.get("dspark_packed"):
                draft = json.loads((root / m["dspark_manifest"]).read_text())
                m["dense"].update(draft["dense"])
        cached = weights.pop("engram_token_map", None)
        if token_map is None:
            token_map = cached
        tables = {
            k.split(".", 1)[1]: v
            for k, v in weights.items()
            if k.startswith("codebooks.")
        }
        bank = BundleExpertBank(
            root, m, devices, tables, capacity, threshold, host_ram_cache, resident
        )
        bank.mxfp4 = mxfp4
        embed, stores = open_stores(paths, m, c, disk_stores)
        super().__init__(
            c,
            weights,
            device_map=(devices[0], devices[-1]),
            dtype=dtype,
            expert_bank=bank,
            embed_store=embed,
            engram_stores=stores,
            token_map=token_map,
            tokenizer=tokenizer,
            kv_dtype=kv_dtype,
            reproducible=reproducible,
        )
        self.directory, self.manifest, self.dense = root, m, m["dense"]
        # QAD reuses immutable BF16 rows across steps and validation. Normal
        # inference releases them immediately to preserve the tier's budget.
        self.dense_cache = None
        self.preset = preset
        self.tokenizer = tokenizer
        self.has_drafter = bool(load_dspark and m.get("dspark_path"))
        self.cuda_graph = cuda_graph and self.ops.triton
        bank.dtype, bank.reproducible = dtype, reproducible
        if fused_draft and load_dspark and m.get("dspark_path"):
            self.attach_dspark(root / m["dspark_path"], m.get("dspark_packed", False))
        if load_vision and m.get("vision_path"):
            self.load_vision(root / m["vision_path"])

    def attach_dspark(self, path, packed=False):
        self._release_decode(discard=True)
        self.has_drafter = True
        if self.ops.triton:
            self.draft_experts = _DraftExperts(
                path, packed, self.config, self.devices[-1], self.weights
            )
        else:
            state = _read_weights(path, self.devices)
            self.weights.update(state)
            if packed:
                spec = json.loads((Path(path).parent / "manifest.json").read_text())
                self.dense.update(spec["dense"])
                self.expert_bank.tables.update(
                    {
                        k.removeprefix("codebooks."): v
                        for k, v in state.items()
                        if k.startswith("codebooks.")
                    }
                )
                self.expert_bank.local_tables.clear()

    def _release_decode(self, discard=False):
        if self._decode_engine is not None:
            self._decode_engine.close(discard=discard)
            self._decode_engine = None

    def reset_cache(self):
        self._release_decode(discard=True)
        super().reset_cache()

    @staticmethod
    def _copy_tensor(x):
        return x.detach().clone(memory_format=torch.contiguous_format)

    def select_batch(self, lanes):
        self._release_decode()
        super().select_batch(lanes)

    def forward(self, input_ids, start_pos=0, **kwargs):
        self._release_decode(discard=not start_pos)
        return super().forward(input_ids, start_pos, **kwargs)

    @torch.inference_mode()
    def _stream_ids(self, ids, count, temperature, top_p, seed, verify_k, visual, top_k=0):
        spec = (
            self.has_drafter
            and count > 2
            and len(ids) + count + self.config.dspark_block_size
            < self.config.max_seq_len
        )
        logits, hidden = shared.generation_prefill(self, ids, visual, spec)
        yield from self._generate_prefilled(
            logits,
            hidden,
            count,
            temperature,
            top_p,
            seed,
            top_k=top_k,
            verify_k=min(verify_k, self.config.dspark_block_size),
        )

    def _spec_engine(self, start, verify_k, strict_parity):
        from .cuda_graph import FastSpecEngine

        engine = self._decode_engine
        if (
            not isinstance(engine, FastSpecEngine)
            or engine.width != arch.verification_width(self.config, verify_k)
            or engine.strict_parity != strict_parity
        ):
            self._release_decode()
            FastSpecEngine(
                self, draft_start=start, verify_k=verify_k, strict_parity=strict_parity
            )
        return self._decode_engine

    def forward_spec(
        self,
        input_ids,
        main_hidden,
        start_pos=0,
        *,
        verify_k=None,
        strict_parity=False,
        **kwargs,
    ):
        if (
            start_pos
            and self.cuda_graph
            and self.batch == 1
            and hasattr(self, "draft_experts")
            and main_hidden.size(1) <= arch.verification_width(self.config, verify_k)
            and self.position + self.config.dspark_block_size < self.config.max_seq_len
        ):
            return self._spec_engine(start_pos, verify_k, strict_parity).forward_spec(
                input_ids, main_hidden, start_pos, **kwargs
            )
        self._release_decode()
        return super().forward_spec(input_ids, main_hidden, start_pos, **kwargs)

    def verify_block(self, ids, *, strict_parity=False):
        if (
            self.cuda_graph
            and self.ops.triton
            and self.batch == 1
            and 1 < ids.size(1) <= self.config.dspark_block_size + 1
            and self.position + self.config.dspark_block_size < self.config.max_seq_len
        ):
            return self._spec_engine(
                self.position, ids.size(1) - 1, strict_parity
            ).verify_block(ids)
        return super().verify_block(ids)

    def commit_verified(self, count):
        if getattr(self._decode_engine, "pending", False):
            return self._decode_engine.commit_verified(count)
        return super().commit_verified(count)

    def decode(self, token_ids):
        if (
            self.cuda_graph
            and self.ops.triton
            and self.ops.fast_bf16
            and self.dense_cache is None
            and self.batch
            and not hasattr(self.expert_bank, "train_routed")
            and torch.as_tensor(token_ids).numel() == self.batch
        ):
            if getattr(self._decode_engine, "width", 1) != 1:
                self._release_decode()
            if self._decode_engine is None:
                from .cuda_graph import FastDecodeEngine

                self._decode_engine = FastDecodeEngine(self)
            return self._decode_engine.decode(token_ids)
        return super().decode(token_ids)

    def _expert(self, prefix, x, weights=None, matrices=None):
        if (
            matrices is None
            or self.ops.repro
            or self.expert_bank.stock
            or x.dtype != torch.bfloat16
        ):
            return super()._expert(prefix, x, weights, matrices)
        # Keep the three large products in BF16. Reductions and router
        # scaling still use the architecture's FP32 activation arithmetic.
        linear = torch.nn.functional.linear
        gate = linear(x, matrices[0]).float()
        up = linear(x, matrices[2]).float()
        limit = self.config.swiglu_limit
        if limit > 0:
            gate, up = gate.clamp_max(limit), up.clamp(-limit, limit)
        v = gate * self.ops.sigmoid(gate) * up
        if weights is not None:
            v = v * weights
        return linear(v.to(x.dtype), matrices[1])

    @torch.no_grad()
    def _dense_unit(self, name, start, count):
        cache = self.dense_cache
        if cache is not None and (name, start) in cache:
            return cache[name, start]
        spec = self.dense[name]
        n = spec["shape"][-1]
        bits = self.weights[name + ".codes"][start : start + count]
        tables = self.expert_bank.tables_on(bits.device)
        unit = torch.empty((len(bits), n), dtype=torch.bfloat16, device=bits.device)
        chunk = max(1, (1 << 22) // n)
        for offset in range(0, len(bits), chunk):
            data = bits[offset : offset + chunk]
            unit[offset : offset + chunk] = codes._decode_rows(
                data,
                torch.ones(len(data), device=bits.device),
                n,
                spec["rate"],
                0,
                tables[spec["rate"]],
                tables,
                reproducible=False,
                dtype=unit.dtype,
            )
        if cache is not None:
            cache[name, start] = unit
        return unit

    def _packed_dense_args(self, name, x):
        if self.dense_cache is not None or torch.is_grad_enabled():
            return None
        rate = self.dense[name]["rate"]
        bank = self.expert_bank
        return (
            self.weights[name + ".codes"],
            self.weights[name + ".scales"],
            bank.tables_on(x.device)[rate],
            rate,
            *bank.rotation(x.device, x.shape[-1], 0),
        )

    def _linear(self, name, x):
        if not self.ops.triton or name not in self.dense:
            if (
                self.ops.triton
                and getattr(self.expert_bank, "decode_state", None) is not None
                and x.dtype == torch.bfloat16
                and name + ".scale" in self.weights
                and not name.endswith(".wo_a")
            ):
                weight = self.weights[name + ".weight"]
                if weight.shape[-1] == x.shape[-1]:
                    return fast.triton_fp8_linear(
                        x,
                        weight,
                        self.weights[name + ".scale"],
                        quantize_input=True,
                        decode=True,
                    )
            if fast.serial_rows.get() and x.numel() > x.size(-1):
                linear = super()._linear
                rows = x.reshape(-1, x.size(-1))
                return torch.cat(
                    [linear(name, row) for row in rows.split(1)], 0
                ).reshape(*x.shape[:-1], -1)
            return super()._linear(name, x)
        packed = self._packed_dense_args(name, x)
        if packed is not None:
            return fast.triton_dense_packed_linear(
                x, *packed, decode=self.expert_bank.decode_state is not None
            )
        # Keep QAD training and cached validation on the same BF16 rows.
        m, n = self.dense[name]["shape"]
        chunk = max(1, (1 << 22) // n) if name == "head" else m
        a = x.bfloat16()
        parts = [
            torch.nn.functional.linear(a, self._dense_unit(name, start, chunk))
            for start in range(0, m, chunk)
        ]
        y = parts[0] if len(parts) == 1 else torch.cat(parts, -1)
        return (y.float() * self.weights[name + ".scales"].float()).to(x.dtype)

    def _grouped_projection(self, name, x):
        if not self.ops.triton or name not in self.dense:
            if fast.serial_rows.get() and x.size(1) > 1:
                project = super()._grouped_projection
                return torch.cat([project(name, row) for row in x.split(1, 1)], 1)
            return super()._grouped_projection(name, x)
        c = self.config
        packed = self._packed_dense_args(name, x)
        if packed is not None:
            return fast.triton_dense_packed_grouped(
                x,
                *packed,
                c.o_groups,
                c.o_lora_rank,
                decode=self.expert_bank.decode_state is not None,
            )
        w = self._dense_unit(name, 0, c.o_groups * c.o_lora_rank)
        y = torch.einsum("blgd,grd->blgr", x, w.view(c.o_groups, c.o_lora_rank, -1))
        gain = self.weights[name + ".scales"].float().view(y.shape[-2:])
        return (y.float() * gain).to(x.dtype)

    def decode_dense(self, name, rows):
        p = self.dense[name]
        tables = self.expert_bank.tables_on(self.weights[name + ".codes"].device)
        return codes.decode_dense_matrix(
            {
                **p,
                "codes": self.weights[name + ".codes"][rows],
                "scales": self.weights[name + ".scales"][rows],
            },
            tables[p["rate"]],
            tables,
            reproducible=self.ops.repro,
        )

    def sync(self, logits):
        if logits.is_cuda:
            torch.cuda.synchronize(logits.device)
        elif logits.device.type == "mps":
            torch.mps.synchronize()

    def telemetry(self):
        decode = {}
        if self._decode_engine is not None:
            engine = self._decode_engine
            engine.flush_stats()
            if engine.layerwise:
                decode = {
                    "gpu_slot_hits": self.lru.hits,
                    "gpu_slot_misses": self.lru.misses,
                    "decode_retries": engine.retries,
                    "decode_fallbacks": engine.fallbacks,
                }
            elif engine.streaming:
                counts = [s.attempts.tolist() for s in engine.states.values()]
                decode = {
                    "gpu_slot_hits": sum(pair[0] for pair in counts),
                    "gpu_slot_misses": sum(pair[1] for pair in counts),
                    "decode_retries": engine.retries,
                    "decode_fallbacks": engine.fallbacks,
                }
        return dict(
            super().telemetry(),
            **decode,
            peak_vram_gb=sum(
                torch.cuda.max_memory_allocated(d)
                for d in set(self.devices)
                if d.type == "cuda"
            )
            / 1.0e9,
        )


class _HFExperts(arch.ExpertBank):
    """None delegates the projection to DeepSeekCore._linear on original bytes."""

    stock = True
    tables_on = BundleExpertBank.tables_on
    rotation = BundleExpertBank.rotation

    def __init__(self, slabs):
        self.tables, self.local_tables, self.rotations = {}, {}, {}
        self.lru, self.slabs = UnifiedExpertLRU(0), slabs
        self.mxfp4 = slabs

    def get(self, layer_id, expert_id, expand=False):
        return None


class HFMxfp4Runtime(CUDARuntime):
    """Use the HF shards directly, excluding all disk-backed tables and sidecars."""

    def __init__(
        self,
        hf_dir,
        shared_dir=None,
        *,
        device_map="auto",
        dtype=torch.bfloat16,
        token_map=None,
        tokenizer=None,
        kv_dtype="fp4",
        reproducible=False,
        cuda_graph=True,
        load_dspark=False,
        dspark_path=None,
        dspark_packed=False,
    ):
        root = Path(hf_dir)
        shared = Path(shared_dir) if shared_dir else root.parents[1] / "shared"
        config = arch.DeepSeekV41Config.from_hf_config(root / "config.json")
        devices = arch.resolve_devices(config, device_map)
        state, slabs = load_hf_mxfp4_slabs(root, config, devices)
        links = {
            "embed_path": "embed_bf16/embed.bin",
            "engram_repo": "engram_fp8",
            "engram_format": "fp8",
        }
        embed, stores = companions(shared, links, config)
        arch.DeepSeekV41Model.__init__(
            self,
            config,
            state,
            device_map=(devices[0], devices[-1]),
            dtype=dtype,
            expert_bank=_HFExperts(slabs),
            embed_store=embed,
            engram_stores=stores,
            token_map=token_map,
            tokenizer=tokenizer,
            kv_dtype=kv_dtype,
            reproducible=reproducible,
        )
        self.directory, self.dense = root, {}
        self.tokenizer, self.has_drafter = tokenizer, load_dspark
        self.cuda_graph, self.dense_cache = cuda_graph, None
        if load_dspark:
            file = (
                "dspark_rtr2/dspark_rtr2.safetensors"
                if dspark_packed
                else "dspark_raw/dspark.safetensors"
            )
            self.attach_dspark(dspark_path or shared / file, dspark_packed)


def load_deepseek_v41(source, **options):
    """Open a tier from disk, the release catalog or Hugging Face."""
    from deepseek_v41.bundle import open_runtime

    return open_runtime(CUDARuntime, source, **options)


def companions(root, manifest, config, **options):
    """Open the embedding and Engram stores using this backend's row decoder."""
    paths = resolve_companions(root, {**manifest, "config": vars(config)}, **options)
    return open_stores(paths, manifest, config, disk_stores)
