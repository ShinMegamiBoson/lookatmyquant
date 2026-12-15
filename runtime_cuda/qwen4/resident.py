"""Optional, all-or-nothing placement of split Qwen4 experts for fused CUDA inference."""
from __future__ import annotations

import os
import sys
import weakref
from pathlib import Path

import numpy as np
import torch

from .codec import ID_TO_FMT, is_rtr_fmt, rtr_wpr, unpack_signs_np
from .triton_kernels import probe_cuda_uva

_CHUNK_BYTES = 256 << 20


def _available_host_bytes():
    """Limit Linux MemAvailable by the container's remaining memory, when constrained."""
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            available = int(line.split()[1]) * 1024
            break
    else:
        raise ValueError("host memory availability unknown")
    root = Path("/sys/fs/cgroup")
    for limit, usage in (("memory.max", "memory.current"),
                         ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes")):
        if (root / limit).exists():
            value = (root / limit).read_text().strip()
            if value != "max":
                available = min(available, int(value) - int((root / usage).read_text()))
    return available


def _aligned(size):
    return (size + 255) // 256 * 256


def _chunk_sizes(sizes):
    """Pack aligned slabs in order. Account for pinned allocator power-of-two rounding."""
    used = 0
    for size in sizes:
        if used and used + size > _CHUNK_BYTES:
            yield 1 << (used - 1).bit_length()
            used = 0
        used += _aligned(size)
    if used:
        yield 1 << (used - 1).bit_length()


class _PinnedArena:
    def __init__(self, chunks):
        self.chunks = iter(chunks)
        self.remaining = torch.empty(0, dtype=torch.uint8, device="cpu")

    def stack(self, arrays):
        size = len(arrays) * arrays[0].nbytes
        if size > self.remaining.numel():
            capacity = next(self.chunks, 0)
            if size > capacity:
                raise ValueError("cold slab exceeds planned pinned storage")
            page = torch.empty(capacity, dtype=torch.uint8, device="cpu", pin_memory=True)
            # Oversized slabs have a dedicated chunk. Do not consume its rounding slack
            # with the next slab or the remaining allocations will diverge from the plan.
            self.remaining = page[:size] if size > _CHUNK_BYTES else page
        buf = self.remaining[:size]
        self.remaining = self.remaining[_aligned(size):]
        result = buf.view(torch.from_numpy(arrays[0]).dtype).view(len(arrays), *arrays[0].shape)
        output = result.numpy()
        for dst, src in zip(output, arrays):
            np.copyto(dst, src, casting="no")
        return result


def _groups(index, side):
    groups = {}
    for e, entry in index.items():
        groups.setdefault(entry[side + "_fmt"], []).append(e)
    return groups


def _slab_sizes(mlp, index, max_slabs):
    """Check coverage and packed row sizes before reading a layer or pinning any pages."""
    from .model import _can_use_dense_stage

    for side, m, n, formats, slots, hot in (
        ("gu", 2 * mlp.I, mlp.H, mlp.gu_fmt, mlp.gu_slot, mlp.gu_slabs),
        ("dn", mlp.H, mlp.I, mlp.dn_fmt, mlp.dn_slot, mlp.dn_slabs),
    ):
        groups = _groups(index, side)
        if (set(index) != set(np.flatnonzero(slots < 0))
                or max(len(hot), len(groups)) > max_slabs
                or not all(_can_use_dense_stage(f, n, mlp.device) for f in (*hot, *groups))):
            raise ValueError(f"unsupported {side} layout in layer {mlp.layer_idx}")
        for fmt, experts in groups.items():
            words = rtr_wpr(n, fmt) if is_rtr_fmt(fmt) else n * int(fmt[2:]) // 32
            sizes = {"codes": 0, "scales": 0}
            for e in experts:
                if ID_TO_FMT[int(formats[e])] != fmt:
                    raise ValueError("cold expert format disagrees with router index")
                parts = {p["name"]: p for p in index[e]["parts"] if p["side"] == side}
                # Fused kernels address rows by model dimensions, independent of tensor shape.
                if (parts["codes"]["nbytes"] != 4 * words * m
                        or parts["scales"]["nbytes"] != np.dtype(parts["scales"]["dtype"]).itemsize * m):
                    raise ValueError("cold expert row size disagrees with model dimensions")
                for name in sizes:
                    sizes[name] += parts[name]["nbytes"]
            yield from sizes.values()


def _plan(mlps, store, free, host_limit, max_slabs):
    # Allow a GiB for the KV cache and capture, plus expanded signs, four routing
    # maps per side (hot and cold, each with format and slot) and two masks.
    overhead = sum(m.E * (3 * m.I + m.H + 10) * 4 for m in mlps)
    available = free - (1 << 30) - overhead
    if available < 0:
        raise ValueError("insufficient free GPU memory for routing and decode")
    budget = min(store.max_cache_bytes, available)
    pinned, host_sizes = set(), []
    gpu_bytes = scratch = 0
    for mlp in mlps:
        index = store.layer_index(mlp.layer_idx)
        sizes = list(_slab_sizes(mlp, index, max_slabs))
        span = max((e["offset"] + e["nbytes"] for e in index.values()), default=0)
        scratch = max(scratch, span)
        if gpu_bytes + sum(sizes) <= budget:
            gpu_bytes += sum(sizes)
        else:
            pinned.add(mlp.layer_idx)
            host_sizes.extend(sizes)

    chunks = list(_chunk_sizes(host_sizes))
    if sum(chunks) > host_limit:
        raise ValueError(f"need {sum(chunks)} pinned bytes, limit is {host_limit}")
    # One layer read plus one stacking buffer. Check before even probing mapped host access.
    if sum(chunks) + 2 * scratch + (1 << 30) > _available_host_bytes():
        raise ValueError("insufficient available host memory")
    return pinned, chunks, gpu_bytes


class _SplitMoESide:
    """Hot and cold kernels write disjoint rows. A slab ID of -1 skips that pair."""
    def __init__(self, parts, m):
        self.parts, self.m = parts, m

    def __call__(self, x, eids, x_div, x_raw=None):
        y = torch.empty(eids.numel(), self.m, dtype=torch.float32, device=x.device)
        for part in self.parts:
            part(x, eids, x_div, out=y)
        return y


def _build_side(mlp, cold, arena, side, hot, luts, formats, slots, m, n):
    from ..inkling.gemv import MoESideGEMV

    dev = mlp.router_w.device
    parts = []
    rotated = np.zeros(mlp.E, dtype=bool)
    signs_out = None
    signs_in = torch.ones((mlp.E, n), device=dev, dtype=torch.float32) if side == "dn" else None

    def stack(arrays):
        if arena is not None:
            return arena.stack(arrays)
        return torch.from_numpy(np.stack(arrays)).to(dev)

    def add_part(slabs, of, loc):
        for _, codes, scales, lut in slabs:
            mapped = (arena is not None and codes.device.type == "cpu" and codes.is_pinned() and scales.is_pinned())
            if lut.device != dev or codes.device != scales.device or (codes.device != dev and not mapped):
                raise ValueError("expert tensors are on incompatible devices")
        if slabs:
            parts.append(MoESideGEMV(slabs, torch.from_numpy(of).to(dev), torch.from_numpy(loc).to(dev), m, n))

    def set_output(eids, signs):
        nonlocal signs_out
        if signs is not None:
            if signs_out is None:
                signs_out = torch.ones((mlp.E, m), device=dev, dtype=torch.float32)
            signs_out[eids] = signs
            rotated[eids] = True

    hot_of = np.full(mlp.E, -1, np.int32)
    hot_mats = []
    for j, (fmt, slab) in enumerate(hot.items()):
        eids = [e for e in range(mlp.E) if slots[e] >= 0 and ID_TO_FMT[int(formats[e])] == fmt]
        hot_of[eids] = j
        rows = torch.as_tensor(slots[eids], device=dev, dtype=torch.long)
        if "s_out" in slab:
            set_output(eids, slab["s_out"].index_select(0, rows))
        if signs_in is not None:
            signs_in[eids] = slab["s_in"].index_select(0, rows)
        hot_mats.append((fmt, slab["codes"].view(torch.int32), slab["scales"], luts[fmt]))
    add_part(hot_mats, hot_of, slots.astype(np.int32))

    cold_of = np.full(mlp.E, -1, np.int32)
    cold_loc = np.zeros(mlp.E, np.int32)
    cold_mats = []
    for j, (fmt, eids) in enumerate(_groups(cold, side).items()):
        records = [cold[e][side] for e in eids]
        cold_of[eids] = j
        cold_loc[eids] = np.arange(len(eids))
        codes = stack([r["codes"] for r in records]).view(torch.int32)
        scales = stack([r["scales"] for r in records])
        cold_mats.append((fmt, codes, scales, luts[fmt]))
        selected = [e for e in eids if "s_out_bits" in cold[e][side]]
        if selected:
            bits = np.stack([cold[e][side]["s_out_bits"] for e in selected])
            set_output(selected, mlp._output_signs(side, fmt, bits, m))
        if signs_in is not None:
            bits = np.stack([r["s_in_bits"] for r in records])
            signs_in[eids] = torch.as_tensor(unpack_signs_np(bits, n), device=dev, dtype=torch.float32)
    add_part(cold_mats, cold_of, cold_loc)
    mask = torch.from_numpy(rotated).to(dev) if rotated.any() and not rotated.all() else None
    return _SplitMoESide(parts, m), signs_out, signs_in, mask


def _build_layer(mlp, cold, arena):
    gu = _build_side(mlp, cold, arena, "gu", mlp.gu_slabs, mlp.gu_luts, mlp.gu_fmt, mlp.gu_slot, 2 * mlp.I, mlp.H)
    dn = _build_side(mlp, cold, arena, "dn", mlp.dn_slabs, mlp.dn_luts, mlp.dn_fmt, mlp.dn_slot, mlp.H, mlp.I)
    return gu, dn


def load_resident(model):
    """Build every side before publishing any. Failure leaves the original split path usable."""
    from ..inkling.gemv import MoESideGEMV

    store = model.cold_store
    mlps = [layer.mlp for layer in model.layers if layer.mlp.is_split]
    if not mlps:
        return
    device = mlps[0].router_w.device
    try:
        if any(mlp.router_w.device != device for mlp in mlps):
            raise ValueError("resident experts require all layers on one device")
        host_limit = int(os.getenv("LAMQ_QWEN4_PINNED_EXPERT_MB", "0")) << 20
        with torch.cuda.device(device):
            free, _ = torch.cuda.mem_get_info(device)
            pinned, chunks, gpu_bytes = _plan(mlps, store, free, host_limit, MoESideGEMV.MAX_SLABS)
            if chunks and not probe_cuda_uva(device):
                raise ValueError("device cannot map pinned host memory")
            arena = _PinnedArena(chunks) if chunks else None
            staged = []
            for mlp in mlps:
                target = arena if mlp.layer_idx in pinned else None
                staged.append(store.read_layer(mlp.layer_idx, lambda cold: _build_layer(mlp, cold, target)))
            # Leave only the unused budget for individual reads during backward or inspection.
            store.max_cache_bytes -= gpu_bytes
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, MemoryError, AssertionError) as exc:
        print(f"[qwen4] keeping split experts on disk: {exc}", file=sys.stderr)
        return
    finally:
        store.clear_cache()  # release the shared pool's layer-sized read buffer

    if chunks:
        # Triton reads pinned tensors directly, outside the pinned allocator's stream tracking.
        weakref.finalize(model, torch.cuda.synchronize, device)
    for mlp, (gu, dn) in zip(mlps, staged):
        mlp._gu_side, mlp._gu_s_out_all, _, mlp._gu_out_mask = gu
        mlp._dn_side, mlp._dn_s_out_all, mlp._dn_s_in_all, mlp._dn_out_mask = dn
        mlp._gu_has_nv = mlp._dn_has_nv = False
        mlp._fast_moe = True
    print(f"[qwen4] resident experts: {gpu_bytes / 2**30:.2f} GiB GPU, "
          f"{sum(chunks) / 2**30:.2f} GiB pinned host", file=sys.stderr)
