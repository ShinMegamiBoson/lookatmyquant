"""Memory-and-disk flash split + Stage-2 L18 flash memory runtime for Inkling-2-Mini (MLX).

Supports `inkling2-split-v1` (hot/cold expert split + mmap int8 input embeddings) and
`inkling2-split-v2` (adds trained flash-aware routers + mmap L18 1M-slot QuantSilentPKM and
data-adaptive EmpiricalBayesKLTree memory taps).

Files read from a split model directory (keyed by `split.json`):
  - `split.json`: kept/cold expert map, page offsets, `embed_int8.bin` metadata, optional `l18` config
  - `layer_XX_packed.safetensors`: quantized attention + sign vectors + resident kept expert slabs
  - `layer_XX_cold.bin`: page-aligned cold experts read on demand via `pread` through an LRU cache
  - `embed_int8.bin`: memory-mapped `[vocab, hidden]` symmetric int8 + float16 row scales
  - `l18_memory_flash.bin` + `l18_memory_ram.safetensors` (v2): memory-mapped L18 int4+fp16 PKM & oblique tree
"""
from __future__ import annotations

import hashlib
import json
import mmap
import os
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from ..automaton_common import mlx_router_assignments
from .fast_kernels import short_conv4_res_fused
from .format_metadata import CUSTOM_RTR_FORMATS, FMT_PARAMS, ID_TO_FMT, NVFP4_FID, embedded_lut_format, rtr_wpr
from .kernels import (
    nvfp4_luts_mx,
    nvfp4_matvec,
    rht_apply_in,
    rht_apply_out,
    rotate_trellis_output,
    sum_expert_outputs,
    trellis_dense_matmul,
    trellis_matvec,
)

TOK_MSG_USER = 200000
TOK_MSG_MODEL = 200001
TOK_MSG_SYSTEM = 200002
TOK_CONTENT_TEXT = 200004
TOK_CONTENT_THINK = 200008
TOK_END_MSG = 200010

# `<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>`
DEFAULT_EFFORT0_MARKER_IDS: tuple[int, ...] = (
    200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010,
)


def _normalize_router_mode(raw: str | None) -> str:
    val = (raw or "auto").strip().lower()
    if val in ("auto", ""):
        return "auto"
    if val in ("he", "high", "high_effort", "fast", "flash"):
        return "he"
    if val in ("effort0", "effort_0", "none", "0", "instant"):
        return "effort0"
    raise ValueError(f"unknown LAMQ_SPLIT_ROUTER_MODE={raw!r}; expected auto, he, or effort0")


def _load_safetensors_subset(path: Path, keys: list[str]) -> dict[str, mx.array]:
    """Read only `keys` from a `.safetensors` file when `safetensors` is installed, else fall back to `mx.load`."""
    try:
        from safetensors import safe_open

        out: dict[str, mx.array] = {}
        with safe_open(str(path), framework="numpy") as f:
            for k in keys:
                out[k] = mx.array(f.get_tensor(k))
        return out
    except Exception:
        full = mx.load(str(path))
        return {k: full[k] for k in keys}


def load_packed_arrays(packed_dir: Path, stem: str) -> dict[str, np.ndarray]:
    """Load packed shard arrays from `<stem>.safetensors` (preferred) or `<stem>.npz`."""
    st_path = packed_dir / f"{stem}.safetensors"
    if st_path.exists():
        return {k: np.array(v) for k, v in mx.load(str(st_path)).items()}
    with np.load(packed_dir / f"{stem}.npz") as npz:
        return {k: npz[k] for k in npz.files}


def load_luts(packed_dir: Path, stem: str = "luts") -> dict[str, mx.array]:
    """Load quantization lookup tables, preferring safetensors over NPZ."""
    st_path = packed_dir / f"{stem}.safetensors"
    if st_path.exists():
        return dict(mx.load(str(st_path)))
    with np.load(packed_dir / f"{stem}.npz") as npz:
        return {k: mx.array(npz[k]) for k in npz.files}


def load_layer_luts(packed_dir: Path, layer_idx: int, arrays: dict) -> dict[str, mx.array]:
    """Tables local to a layer. Embedded tables take precedence over its sidecar."""
    stem = f"layer_{layer_idx:02d}_luts"
    tables = {}
    if any((packed_dir / f"{stem}.{ext}").is_file() for ext in ("safetensors", "npz")):
        tables = load_luts(packed_dir, stem)
    for key in arrays:
        fmt = embedded_lut_format(key)
        if fmt is not None:
            tables[fmt] = mx.array(arrays[key])
    return tables


@dataclass
class SideArrays:
    fid: int
    codes: mx.array
    scales: mx.array
    outer: mx.array | None = None


@dataclass
class ColdEntry:
    gu: SideArrays
    dn: SideArrays
    nbytes: int

    @property
    def resident_bytes(self) -> int:
        # The NVFP4 outer scales come from JSON, outside the file record.
        return self.nbytes + sum(s.outer.nbytes for s in (self.gu, self.dn) if s.outer is not None)


class SplitStore:
    """Cross-layer expert cache and flash telemetry for both split versions."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.manifest: dict[str, Any] = json.loads((self.directory / "split.json").read_text())
        env_mb = os.environ.get("LAMQ_SPLIT_CACHE_MB")
        self.cache_limit: int = int(env_mb) * 1_000_000 if env_mb else int(self.manifest["cache_bytes"])
        env_bias = os.environ.get("LAMQ_SPLIT_ROUTER_BIAS")
        self.router_bias_delta: float = float(env_bias) if env_bias else 0.0
        self.dual_routers: dict[str, Any] | None = self.manifest.get("dual_routers")
        self.router_mode_override: str = _normalize_router_mode(os.environ.get("LAMQ_SPLIT_ROUTER_MODE"))
        self.active_router_mode: str = "he"
        self.page: int = int(self.manifest.get("page", 16384))

        # Keep legacy MLX-only installs independent of the Qwen4 package.
        self.pool = None
        if self.manifest.get("unified_lru"):
            from runtime_cuda.qwen4.unified_lru import UnifiedCrossLayerLRUPool

            capacity = sum(len(layer["experts"]) for layer in self.manifest["layers"])
            self.pool = UnifiedCrossLayerLRUPool(self.cache_limit, max(1, capacity))
        else:
            self._cache: OrderedDict[tuple[int, int], ColdEntry] = OrderedDict()
            self._cache_bytes = self._cache_peak_bytes = 0

        self.stats: dict[str, float | int] = {
            "calls": 0,
            "kept": 0,
            "cached": 0,
            "reads": 0,
            "bytes_read": 0,
            "read_seconds": 0.0,
            "l18_bytes_read": 0,
            "l18_seconds": 0.0,
            "router_switches": 0,
        }

        self._fds: list[int] = []
        use_nocache = os.environ.get("LAMQ_SPLIT_NOCACHE", "1") != "0"
        for layer in self.manifest["layers"]:
            fd = os.open(str(self.directory / layer["cold_file"]), os.O_RDONLY)
            self._fds.append(fd)
            if use_nocache and self.pool is not None:
                self.pool.set_nocache(fd)
            elif use_nocache:
                try:
                    import fcntl

                    fcntl.fcntl(fd, getattr(fcntl, "F_NOCACHE", 48), 1)
                    fcntl.fcntl(fd, getattr(fcntl, "F_RDAHEAD", 45), 0)
                except OSError:
                    pass

    @property
    def cache_bytes(self) -> int:
        return self.pool.cur_bytes if self.pool is not None else self._cache_bytes

    @property
    def cache_peak_bytes(self) -> int:
        return self.pool.peak_bytes if self.pool is not None else self._cache_peak_bytes

    @property
    def cache(self) -> dict[tuple[int, int], ColdEntry]:
        return self.pool.snapshot() if self.pool is not None else self._cache

    def close(self) -> None:
        for fd in getattr(self, "_fds", ()):
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds = []
        if getattr(self, "pool", None) is not None:
            self.pool.clear()

    def __del__(self) -> None:
        self.close()

    def reset_stats(self) -> None:
        if self.pool is not None:
            self.pool.reset_stats()
        for k in self.stats:
            self.stats[k] = 0.0 if isinstance(self.stats[k], float) else 0

    def clear_cache(self) -> None:
        if self.pool is not None:
            self.pool.clear()
        else:
            self._cache.clear()
            self._cache_bytes = 0

    def detect_router_mode(self, input_ids: list[int] | np.ndarray | mx.array) -> str:
        """Select `"effort0"` for `reasoning_effort=0` prompts or `"he"` otherwise (respecting `LAMQ_SPLIT_ROUTER_MODE`)."""
        if self.dual_routers is None:
            return "he"
        if self.router_mode_override in ("he", "effort0"):
            return self.router_mode_override
        ids_arr = (
            np.array(input_ids, dtype=np.int64).reshape(-1)
            if isinstance(input_ids, mx.array)
            else np.asarray(input_ids, dtype=np.int64).reshape(-1)
        )
        ids = [int(x) for x in ids_arr.tolist()]
        # Restrict scan to the system header before the first user turn so user text cannot spoof mode selection.
        try:
            scan_end = ids.index(TOK_MSG_USER)
        except ValueError:
            scan_end = len(ids)
        prefix = ids[:scan_end]
        marker = [int(x) for x in self.dual_routers.get("effort0_marker_ids", DEFAULT_EFFORT0_MARKER_IDS)]
        m_len = len(marker)
        if m_len > 0 and len(prefix) >= m_len:
            first = marker[0]
            for i in range(len(prefix) - m_len + 1):
                if prefix[i] == first and prefix[i : i + m_len] == marker:
                    return "effort0"
        return "he"

    def bypass_l18_for_mode(self, mode: str) -> bool:
        return bool(
            self.dual_routers is not None
            and mode == "effort0"
            and self.dual_routers.get("bypass_l18_on_effort0", True)
        )

    def load_routers_for_mode(self, mode: str, num_layers: int) -> dict[str, mx.array]:
        assert self.dual_routers is not None
        fname = (
            str(self.dual_routers["effort0_file"])
            if mode == "effort0"
            else str(self.dual_routers.get("he_file", "steering.safetensors"))
        )
        keys: list[str] = []
        for l in range(num_layers):
            keys.append(f"model.layers.{l}.mlp.gate.weight")
            keys.append(f"model.layers.{l}.mlp.gate.e_score_correction_bias")
        return _load_safetensors_subset(self.directory / fname, keys)

    def lookup_cached(self, layer: int, eid: int) -> ColdEntry | None:
        if self.pool is not None:
            return self.pool.lookup(layer, eid)
        key = (layer, eid)
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
        return hit

    def _read_cold_entry(self, layer: int, eid: int) -> ColdEntry:
        info = self.manifest["layers"][layer]["experts"][eid]
        length = int(info["len"])

        def load(mv: memoryview) -> ColdEntry:
            def side(s: dict[str, Any], base: int) -> SideArrays:
                cb, sb, fid = int(s["codes"]), int(s["scales"]), int(s["fid"])
                # mx.array copies these views before the next read reuses the buffer.
                codes = mx.array(np.frombuffer(mv[base:base + cb], dtype="<u4"))
                dtype = np.uint8 if fid == NVFP4_FID else "<f2"
                scales = mx.array(np.frombuffer(mv[base + cb:base + cb + sb], dtype=dtype))
                outer = mx.array([float(s["outer"])], dtype=mx.float32) if fid == NVFP4_FID else None
                return SideArrays(fid, codes, scales, outer)

            gu = info["gu"]
            return ColdEntry(side(gu, 0), side(info["dn"], int(gu["codes"]) + int(gu["scales"])), length)

        fd, offset = self._fds[layer], int(info["off"])
        if self.pool is not None:
            entry = self.pool.read(fd, offset, length, load)
            self.stats["read_seconds"] = self.pool.read_seconds
        else:
            started = time.perf_counter()
            raw = os.pread(fd, length, offset)
            if len(raw) != length:
                raise OSError(f"short pread for layer {layer} expert {eid}: got {len(raw)} of {length}")
            self.stats["read_seconds"] += time.perf_counter() - started
            entry = load(memoryview(raw))
        self.stats["reads"] += 1
        self.stats["bytes_read"] += length
        return entry

    def _load_miss(self, layer: int, eid: int, admit: bool, pinned: set[int] | None = None) -> ColdEntry:
        entry = self._read_cold_entry(layer, eid)
        if self.pool is not None:
            if admit or self.cache_bytes + entry.resident_bytes <= self.cache_limit:
                self.pool.insert(layer, eid, entry, entry.resident_bytes)
            return entry

        # Legacy splits charge on-disk bytes and protect only the supplied siblings.
        if entry.nbytes > self.cache_limit or (not admit and self.cache_bytes + entry.nbytes > self.cache_limit):
            return entry
        while self._cache_bytes + entry.nbytes > self.cache_limit:
            victim = next((k for k in self._cache if not pinned or k[0] != layer or k[1] not in pinned), None)
            if victim is None:
                return entry
            self._cache_bytes -= self._cache.pop(victim).nbytes
        self._cache[layer, eid] = entry
        self._cache_bytes += entry.nbytes
        self._cache_peak_bytes = max(self._cache_peak_bytes, self._cache_bytes)
        return entry

    def fetch(self, layer: int, eid: int, *, admit_to_cache: bool = True, pinned: set[int] | None = None) -> tuple[ColdEntry, bool]:
        if self.pool is not None:
            self.pool.begin_token_layer()
            for sibling in pinned or ():
                self.pool.pin(layer, sibling)
        hit = self.lookup_cached(layer, eid)
        if hit is not None:
            return hit, True
        return self._load_miss(layer, eid, admit_to_cache, pinned), False

    def get_expert(self, layer: int, eid: int) -> ColdEntry:
        """Fetch a cold expert outside a batched layer visit."""
        return self.fetch(layer, eid)[0]

    def _probe_layer(self, layer: int, eids: list[int]):
        """Promote all resident siblings before any miss can evict them."""
        if self.pool is not None:
            self.pool.begin_token_layer()
        experts = self.manifest["layers"][layer]["experts"]
        cold, missing = [], []
        for eid in eids:
            self.stats["calls"] += 1
            if experts[eid]["kept"]:
                self.stats["kept"] += 1
            elif (hit := self.lookup_cached(layer, eid)) is not None:
                self.stats["cached"] += 1
                cold.append((eid, hit))
            else:
                missing.append(eid)
        missing.sort(key=lambda eid: experts[eid]["off"])
        return cold, missing

    def fetch_layer(self, layer: int, eids: list[int]) -> list[tuple[int, ColdEntry]]:
        """Read a decode batch in file order and return its cold experts."""
        cold, missing = self._probe_layer(layer, eids)
        pinned = set(eids) if self.pool is None else None
        for eid in missing:
            cold.append((eid, self._load_miss(layer, eid, True, pinned)))
        return cold


def repack_inkling_to_unified_lru_split(src_dir: Path, dst_dir: Path, *, cache_bytes: int | None = None) -> Path:
    """Move kept rows into the page-aligned cold files without requantization."""
    from runtime_cuda.qwen4.unified_lru import copy_split_assets

    src, dst = Path(src_dir), Path(dst_dir)
    doc = json.loads((src / "split.json").read_text())
    if doc["format"] not in ("inkling2-split-v1", "inkling2-split-v2"):
        raise ValueError("expected an Inkling v1 or v2 split")
    page = int(doc.get("page", 16384))
    if page <= 0 or page & (page - 1) or (cache_bytes is not None and cache_bytes < 0):
        raise ValueError("invalid page or cache size")
    layers = doc["layers"]
    stems = [f"layer_{i:02d}_packed" for i in doc.get("layer_ids", range(len(layers)))]
    replaced = {"split.json", *(layer["cold_file"] for layer in layers)}
    replaced.update(stem + ext for stem in stems for ext in (".safetensors", ".npz"))
    copy_split_assets(src, dst, replaced)
    moved = total = count = 0
    for layer, stem in zip(layers, stems, strict=True):
        arrays = load_packed_arrays(src, stem)
        filename = layer["cold_file"]
        with (src / filename).open("rb") as old, (dst / filename).open("wb") as out:
            for expert in layer["experts"]:
                out.write(bytes(-out.tell() % page))
                offset = out.tell()
                if expert["kept"]:
                    for side in ("gu", "dn"):
                        info = expert[side]
                        fid, loc = int(info["fid"]), int(info["loc"])
                        fmt = "nvfp4" if fid == NVFP4_FID else ID_TO_FMT[fid]
                        prefix = f"{side}_{fmt}_"
                        record = {"fid": fid}
                        for name in ("codes", "scales"):
                            value = arrays[prefix + name][loc]
                            out.write(memoryview(value))
                            record[name] = value.nbytes
                            moved += value.nbytes
                        if fid == NVFP4_FID:
                            outer = arrays[prefix + "outer"][loc]
                            record["outer"] = float(outer.item())
                            moved += outer.nbytes
                        expert[side] = record
                else:
                    old.seek(expert["off"])
                    blob = old.read(expert["len"])
                    if len(blob) != expert["len"]:
                        raise EOFError(f"short expert record in {filename}")
                    out.write(blob)
                size = out.tell() - offset
                expert.update(kept=False, off=offset, len=size)
                total += size
                count += 1
        layer.update(kept=[], hot_k=0)
        fixed = {k: v for k, v in arrays.items() if not (
            k.startswith(("gu_", "dn_")) and k.endswith(("_codes", "_scales", "_outer", "_map"))
        )}
        if (src / (stem + ".safetensors")).exists():
            mx.save_safetensors(str(dst / (stem + ".safetensors")), {k: mx.array(v) for k, v in fixed.items()})
        else:
            np.savez(dst / (stem + ".npz"), **fixed)
        del arrays, fixed
    budget = int(doc["cache_bytes"]) + int(doc.get("kept_bytes", moved))
    doc.update(unified_lru=True, hot_k=0, kept_experts=0, kept_bytes=0, cold_experts=count,
               cold_bytes=total, page=page, cache_bytes=budget if cache_bytes is None else cache_bytes)
    # The source placement report includes obsolete per-file and peak sizes.
    doc.pop("budget_proof", None)
    doc.pop("static_budget_bytes", None)
    if "sha256" in doc:
        for filename in replaced.intersection(doc["sha256"]):
            if filename != "split.json" and (dst / filename).is_file():
                with (dst / filename).open("rb") as f:
                    digest = hashlib.sha256()
                    while chunk := f.read(1024 * 1024):
                        digest.update(chunk)
                    doc["sha256"][filename] = digest.hexdigest()
    (dst / "split.json").write_text(json.dumps(doc, indent=2))
    return dst


class SplitInt8Embed:
    """Memory-mapped symmetric int8 + float16 row-scaled embedding table + embed RMSNorm."""

    def __init__(self, directory: Path, embed_info: dict[str, Any], embed_norm_w: mx.array, eps: float):
        self.rows = int(embed_info["rows"])
        self.dim = int(embed_info["dim"])
        self.scales_offset = int(embed_info["scales_offset"])
        path = directory / embed_info["file"]
        self._f = open(path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self._q = np.frombuffer(self._mm, dtype=np.int8, count=self.rows * self.dim, offset=0).reshape(self.rows, self.dim)
        self._scales = np.frombuffer(self._mm, dtype="<f2", count=self.rows, offset=self.scales_offset)
        self.embed_norm_w = embed_norm_w.astype(mx.float32)
        self.eps = float(eps)

    def close(self) -> None:
        self._q = None
        self._scales = None
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_f", None) is not None:
            self._f.close()
            self._f = None

    def __del__(self) -> None:
        self.close()

    def __call__(self, input_ids: list[int] | np.ndarray | mx.array) -> mx.array:
        ids = np.array(input_ids, dtype=np.int64).reshape(-1) if isinstance(input_ids, mx.array) else np.asarray(input_ids, dtype=np.int64).reshape(-1)
        x = self._q[ids].astype(np.float32) * self._scales[ids].astype(np.float32)[:, None]
        return mx.fast.rms_norm(mx.array(x)[None, :, :], self.embed_norm_w, self.eps)


class SplitPackedMoE:
    """MoE layer serving hot experts from resident RAM slabs and cold experts from `SplitStore`."""

    def __init__(
        self,
        layer_idx: int,
        arrays: dict[str, np.ndarray],
        luts: dict[str, mx.array],
        router_w: mx.array,
        router_bias: mx.array,
        cfg: Any,
        store: SplitStore,
    ):
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.store = store
        self.experts: list[dict[str, Any]] = store.manifest["layers"][layer_idx]["experts"]
        self.set_router(router_w, router_bias, apply_bias_delta=True)

        self.gu_signs_in = mx.array(arrays["gu_signs_in"]).astype(mx.float32)
        self.dn_signs_in = mx.array(arrays["dn_signs_in"]).astype(mx.float32)
        self.gu_signs_out = mx.array(arrays["gu_signs_out"], mx.float32) if "gu_signs_out" in arrays else None
        self.dn_signs_out = mx.array(arrays["dn_signs_out"], mx.float32) if "dn_signs_out" in arrays else None

        self.luts: dict[int, mx.array] = {}
        self.gu_slabs: dict[int, SideArrays] = {}
        self.dn_slabs: dict[int, SideArrays] = {}

        has_kept = any(e["kept"] for e in self.experts)
        for fid, name in ID_TO_FMT.items():
            if name in luts:
                self.luts[fid] = luts[name]
            if not has_kept:
                continue
            if f"gu_{name}_codes" in arrays and f"gu_{name}_scales" in arrays:
                self.gu_slabs[fid] = SideArrays(
                    fid=fid,
                    codes=mx.array(arrays[f"gu_{name}_codes"]),
                    scales=mx.array(arrays[f"gu_{name}_scales"]),
                )
            if f"dn_{name}_codes" in arrays and f"dn_{name}_scales" in arrays:
                self.dn_slabs[fid] = SideArrays(
                    fid=fid,
                    codes=mx.array(arrays[f"dn_{name}_codes"]),
                    scales=mx.array(arrays[f"dn_{name}_scales"]),
                )

        for prefix, target in (("gu", self.gu_slabs), ("dn", self.dn_slabs)):
            ck = f"{prefix}_nvfp4_codes"
            if has_kept and ck in arrays:
                c_u32 = np.ascontiguousarray(arrays[ck]).view("<u4")
                target[NVFP4_FID] = SideArrays(
                    fid=NVFP4_FID,
                    codes=mx.array(c_u32),
                    scales=mx.array(np.ascontiguousarray(arrays[f"{prefix}_nvfp4_scales"], dtype=np.uint8)),
                    outer=mx.array(np.ascontiguousarray(arrays[f"{prefix}_nvfp4_outer"], dtype=np.float32)),
                )

        e2m1, e4m3 = nvfp4_luts_mx()
        self.e2m1_lut = luts.get("nvfp4_e2m1", e2m1).astype(mx.float32)
        self.e4m3_lut = luts.get("nvfp4_e4m3", e4m3).astype(mx.float32)

    def set_router(self, router_w: mx.array, router_bias: mx.array, *, apply_bias_delta: bool = True) -> None:
        self.router_w = router_w.astype(mx.float32)
        bias = router_bias.astype(mx.float32)
        if apply_bias_delta and self.store.router_bias_delta != 0.0:
            bonus = np.array([self.store.router_bias_delta if e["kept"] else 0.0 for e in self.experts], dtype=np.float32)
            bias = bias + mx.array(bonus)
        self.router_bias = bias

    def _kept_side(self, slabs: dict[int, SideArrays], side_info: dict[str, Any]) -> SideArrays:
        fid = int(side_info["fid"])
        loc = int(side_info["loc"])
        s = slabs[fid]
        return SideArrays(
            fid=fid,
            codes=s.codes[loc],
            scales=s.scales[loc],
            outer=s.outer[loc : loc + 1] if s.outer is not None else None,
        )

    def _project_side(self, side: SideArrays, x_raw: mx.array, x_rot: mx.array, m: int, n: int,
                      ids: mx.array | None = None, x_div: int = 1) -> mx.array:
        if side.fid == NVFP4_FID:
            if ids is None:
                ids = mx.zeros((x_raw.shape[0],), dtype=mx.uint32)
            return nvfp4_matvec(
                x_raw, side.codes, side.scales, side.outer, ids, m, n, x_div=x_div,
                e2m1_lut=self.e2m1_lut, e4m3_lut=self.e4m3_lut,
            )
        fmt = ID_TO_FMT[side.fid]
        k, g, entries, mult = FMT_PARAMS[fmt]
        if fmt in CUSTOM_RTR_FORMATS:
            # Cold records are flat byte ranges. Check the per-row stride before Metal reads them.
            if side.codes.nbytes != side.scales.size * rtr_wpr(n, fmt) * 4:
                raise ValueError(f"Invalid {fmt} packed row length for {n} columns")
            k = fmt
        params = (m, n, k, g, entries, mult)
        lut = self.luts[side.fid]
        if ids is None:
            return trellis_dense_matmul(x_rot, side.codes, side.scales, lut, *params)
        return trellis_matvec(x_rot, side.codes, side.scales, lut, ids, *params, x_div=x_div)

    def _run_expert(self, gu: SideArrays, dn: SideArrays, x_raw: mx.array, x_rot: mx.array, weights: list[float]) -> mx.array:
        H = self.cfg.hidden_size
        I = self.cfg.intermediate_size
        y_gu = self._project_side(gu, x_raw, x_rot, 2 * I, H)
        if self.gu_signs_out is not None and gu.fid != NVFP4_FID:
            y_gu = rht_apply_out(y_gu, self.gu_signs_out)
        g_part = y_gu[:, :I]
        u_part = y_gu[:, I:]
        g_cap = float(self.cfg.mlp_gate_softcap)
        u_cap = float(self.cfg.mlp_up_softcap)
        act = (mx.tanh(g_part / g_cap) * g_cap) * mx.sigmoid(g_part) * (mx.tanh(u_part / u_cap) * u_cap)
        act_rot = rht_apply_in(act, self.dn_signs_in)
        y_dn = self._project_side(dn, act, act_rot, H, I)
        if len(weights) == 1:
            return y_dn * float(weights[0])
        return y_dn * mx.array(np.asarray(weights, dtype=np.float32)[:, None])

    def _run_kept_batch_decode(
        self,
        eids: list[int],
        weights: list[float],
        cached_cold: list[tuple[int, ColdEntry]],
        flat: mx.array,
        x_rot: mx.array,
    ) -> mx.array:
        H = self.cfg.hidden_size
        I = self.cfg.intermediate_size
        m_kc = len(eids)

        def _side_batch(slabs: dict[int, SideArrays], key: str, cold_sides: list[tuple[int, SideArrays]], x_r: mx.array, x_rt: mx.array, m: int, n: int, x_div: int) -> mx.array:
            total = None
            for fid, slab in slabs.items():
                ids = [0xFFFFFFFF] * m_kc
                any_hit = False
                for i, e in enumerate(eids):
                    info = self.experts[e]
                    if info["kept"] and int(info[key]["fid"]) == fid:
                        ids[i] = int(info[key]["loc"])
                        any_hit = True
                if not any_hit:
                    continue
                eids_u32 = mx.array(np.asarray(ids, dtype=np.uint32))
                y = self._project_side(slab, x_r, x_rt, m, n, eids_u32, x_div)
                total = y if total is None else (total + y)
            for eid, s in cold_sides:
                ids = [0 if e == eid else 0xFFFFFFFF for e in eids]
                eids_u32 = mx.array(np.asarray(ids, dtype=np.uint32))
                y = self._project_side(s, x_r, x_rt, m, n, eids_u32, x_div)
                total = y if total is None else (total + y)
            assert total is not None
            return total

        y_gu = _side_batch(self.gu_slabs, "gu", [(e, ent.gu) for e, ent in cached_cold], flat, x_rot, 2 * I, H, m_kc)
        if self.gu_signs_out is not None:
            native = [int(self.experts[e]["gu"]["fid"]) == NVFP4_FID for e in eids]
            if not all(native):
                mask = mx.array(native)[:, None] if any(native) else None
                y_gu = rotate_trellis_output(y_gu, self.gu_signs_out, mask)
        g_part = y_gu[:, :I]
        u_part = y_gu[:, I:]
        g_cap = float(self.cfg.mlp_gate_softcap)
        u_cap = float(self.cfg.mlp_up_softcap)
        act = (mx.tanh(g_part / g_cap) * g_cap) * mx.sigmoid(g_part) * (mx.tanh(u_part / u_cap) * u_cap)
        act_rot = rht_apply_in(act, self.dn_signs_in)
        y_dn = _side_batch(self.dn_slabs, "dn", [(e, ent.dn) for e, ent in cached_cold], act, act_rot, H, I, 1)
        w_mx = mx.array(np.asarray(weights, dtype=np.float32)[:, None])
        if self.dn_signs_out is not None:
            native = [int(self.experts[e]["dn"]["fid"]) == NVFP4_FID for e in eids]
            if not all(native):
                mask = mx.array(native).reshape(1, m_kc, 1) if any(native) else None
                return sum_expert_outputs(y_dn[None], w_mx.reshape(1, m_kc), self.dn_signs_out, mask)
        return mx.sum(y_dn * w_mx, axis=0, keepdims=True)

    def _forward_flat(self, flat: mx.array, x_rot_pre: mx.array | None = None) -> mx.array:
        N, H = int(flat.shape[0]), int(flat.shape[1])
        k_top = int(self.cfg.num_experts_per_tok)

        scores = mx.sigmoid(flat @ self.router_w.T)
        biased = scores + self.router_bias[None, :]
        idx_top = mx.argpartition(-biased, kth=k_top - 1, axis=-1)[:, :k_top]
        if (routes := mlx_router_assignments.get()) is not None:
            routes[self].append(idx_top)
        w_raw = mx.take_along_axis(scores, idx_top, axis=-1)
        w_norm = (w_raw / (mx.sum(w_raw, axis=-1, keepdims=True) + 1e-20)) * float(self.cfg.route_scale)

        mx.eval(idx_top, w_norm)
        eids = np.array(idx_top.reshape(-1), dtype=np.int32).tolist()
        w_host = np.array(w_norm.reshape(-1), dtype=np.float32).tolist()

        x_rot = x_rot_pre.astype(mx.float32) if x_rot_pre is not None else rht_apply_in(flat, self.gu_signs_in)

        unified = self.store.pool is not None
        if N == 1:
            if unified or self.dn_signs_out is not None:
                # Keep the router's reduction order independent of cache residency.
                cold = self.store.fetch_layer(self.layer_idx, eids)
                return self._run_kept_batch_decode(eids, w_host, cold, flat, x_rot)

            # Legacy unrotated splits batch the resident subset, then stream misses individually.
            cached, missing = self.store._probe_layer(self.layer_idx, eids)
            weights = dict(zip(eids, w_host, strict=True))
            needed = set(eids)
            resident = [e for e in eids if e not in missing]
            acc = None
            if resident:
                acc = self._run_kept_batch_decode(resident, [weights[e] for e in resident], cached, flat, x_rot)
            for e in missing:
                entry = self.store._load_miss(self.layer_idx, e, True, needed)
                contrib = self._run_expert(entry.gu, entry.dn, flat, x_rot, [weights[e]])
                acc = contrib if acc is None else (acc + contrib)
            assert acc is not None
            return acc

        if unified:
            self.store.pool.begin_token_layer()
        # Prefill (`N > 1`): group by expert so every cold expert is read from disk at most once per visit.
        mx.eval(flat, x_rot)
        groups: dict[int, tuple[list[int], list[float]]] = {}
        for i, (e, w) in enumerate(zip(eids, w_host)):
            t = i // k_top
            if e in groups:
                groups[e][0].append(t)
                groups[e][1].append(w)
            else:
                groups[e] = ([t], [w])

        kept_eids: list[int] = []
        cached_entries: dict[int, ColdEntry] = {}
        uncached_eids: list[int] = []

        for e, (toks, _ws) in groups.items():
            m = len(toks)
            self.store.stats["calls"] = int(self.store.stats["calls"]) + m
            if self.experts[e]["kept"]:
                self.store.stats["kept"] = int(self.store.stats["kept"]) + m
                kept_eids.append(e)
            else:
                hit = self.store.lookup_cached(self.layer_idx, e)
                if hit is not None:
                    self.store.stats["cached"] = int(self.store.stats["cached"]) + m
                    cached_entries[e] = hit
                else:
                    self.store.stats["cached"] = int(self.store.stats["cached"]) + (m - 1)
                    uncached_eids.append(e)

        if unified:
            ordered = sorted(groups)
            pinned_cached = None
        else:
            uncached_eids.sort(key=lambda e: int(self.experts[e].get("off", 0)))
            ordered = [*kept_eids, *cached_entries, *uncached_eids]
            pinned_cached = set(cached_entries)
        is_loop = self.cfg.loop_start <= self.layer_idx < self.cfg.loop_end
        sums: dict[bool, mx.array] = {}  # keyed by whether the sum needs the down rotation
        for dispatched, e in enumerate(ordered, 1):
            toks, ws = groups[e]
            info = self.experts[e]
            if info["kept"]:
                gu = self._kept_side(self.gu_slabs, info["gu"])
                dn = self._kept_side(self.dn_slabs, info["dn"])
            else:
                entry = cached_entries.get(e)
                if entry is None:
                    admit = (is_loop and len(toks) >= 3) or (toks[-1] == N - 1)
                    entry = self.store._load_miss(self.layer_idx, e, admit, pinned_cached)
                gu, dn = entry.gu, entry.dn
            idx = mx.array(np.asarray(toks, dtype=np.int32))
            contrib = self._run_expert(gu, dn, flat[idx], x_rot[idx], ws)
            rotate = self.dn_signs_out is not None and dn.fid != NVFP4_FID
            if rotate not in sums:
                sums[rotate] = mx.zeros((N, H), dtype=mx.float32)
            sums[rotate] = sums[rotate].at[idx].add(contrib)
            if dispatched % 8 == 0:
                mx.eval(*sums.values())

        if True in sums:
            trellis = rht_apply_out(sums[True], self.dn_signs_out)
            acc_out = trellis + sums[False] if False in sums else trellis
        else:
            acc_out = sums[False]
        mx.eval(acc_out)
        return acc_out

    def __call__(self, hidden_states: mx.array) -> mx.array:
        B, T, H = hidden_states.shape
        out = self._forward_flat(hidden_states.reshape(B * T, H).astype(mx.float32))
        return out.reshape(B, T, H)

    def forward_fast_fused_prerot(
        self,
        h_mlp_f16: mx.array,
        x_rot_gu_f16: mx.array,
        residual: mx.array,
        post_mlp_conv_w: mx.array,
        cache: Any,
        cache_slot: int,
        T: int,
        tree_lag: mx.array | None = None,
    ) -> mx.array:
        mlp_out = self._forward_flat(h_mlp_f16.astype(mx.float32), x_rot_pre=x_rot_gu_f16)
        prev = cache.get_conv_prev(cache_slot, 3, self.cfg.hidden_size)
        out, new_prev = short_conv4_res_fused(
            prev, mlp_out, post_mlp_conv_w, T, self.cfg.hidden_size, residual=residual, tree_lag=tree_lag,
        )
        cache.set_conv_after(cache_slot, 3, prev, mlp_out.reshape(1, T, self.cfg.hidden_size), new_prev)
        return out


class L18State:
    """Causal per-conversation phase and prompt-anchor state for Stage-2 L18 flash memory."""

    def __init__(self, hidden_size: int):
        self.hidden_size = int(hidden_size)
        self.seen_model: bool = False
        self.in_thinking: bool = False
        self.prompt_h_sum: np.ndarray = np.zeros((self.hidden_size,), dtype=np.float64)
        self.prompt_h_count: int = 0
        self.cached_prompt_e: np.ndarray | None = None

    def clone(self) -> "L18State":
        c = L18State(self.hidden_size)
        c.seen_model = self.seen_model
        c.in_thinking = self.in_thinking
        c.prompt_h_sum = self.prompt_h_sum.copy()
        c.prompt_h_count = self.prompt_h_count
        c.cached_prompt_e = None if self.cached_prompt_e is None else self.cached_prompt_e.copy()
        return c


class L18FlashMemory:
    """OS-mmap Stage-2 L18 memory tap: 1M-slot QuantSilentPKM + data-adaptive EmpiricalBayesKLTree."""

    def __init__(self, directory: Path, l18_cfg: dict[str, Any], hidden_size: int, store: SplitStore | None = None):
        self.cfg = l18_cfg
        self.layer_idx = int(l18_cfg["layer_idx"])
        self.hidden_size = int(hidden_size)
        self.store = store
        self.special_set = set(int(x) for x in l18_cfg["special_ids"])

        raw_ram = mx.load(str(directory / l18_cfg["ram_file"]))
        self.ram: dict[str, np.ndarray] = {
            k: np.array(v.astype(mx.float32) if v.dtype == mx.float16 else v) for k, v in raw_ram.items()
        }

        self._f = open(directory / l18_cfg["flash_file"], "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)

        pkm = l18_cfg["pkm"]
        self.sub_k = int(pkm["sub_k"])
        self.n_heads = int(pkm["n_heads"])
        self.key_dim = int(pkm["key_dim"])
        self.top_k = int(pkm["top_k"])
        self.emb_dim = int(pkm["emb_dim"])
        self.pkm_margin = float(pkm["silence_margin"])
        self.pkm_u8 = np.frombuffer(
            self._mm, dtype=np.uint8, count=int(pkm["packed_bytes"]), offset=int(pkm["offset"])
        ).reshape(int(pkm["num_rows"]), self.emb_dim // 2)
        self.pkm_s16 = np.frombuffer(
            self._mm, dtype="<f2", count=int(pkm["num_rows"]), offset=int(pkm["offset"]) + int(pkm["packed_bytes"])
        )
        self.k1_n = self._rms_norm(self.ram["pkm.k1"])
        self.k2_n = self._rms_norm(self.ram["pkm.k2"])

        tree = l18_cfg["tree"]
        self.rank = int(tree["rank"])
        self.tree_margin = float(tree["silence_margin"])
        self.n_sub = 2 * self.rank + 1
        self.tree_info = tree["trees"]
        self.tree_u8: list[np.ndarray] = []
        self.tree_s16: list[np.ndarray] = []
        for ts in self.tree_info:
            nl = int(ts["num_leaves"])
            u8 = np.frombuffer(
                self._mm, dtype=np.uint8, count=int(ts["packed_bytes"]), offset=int(ts["offset"])
            ).reshape(nl, self.n_sub, self.hidden_size // 2)
            s16 = np.frombuffer(
                self._mm, dtype="<f2", count=nl * self.n_sub, offset=int(ts["offset"]) + int(ts["packed_bytes"])
            ).reshape(nl, self.n_sub)
            self.tree_u8.append(u8)
            self.tree_s16.append(s16)

    def close(self) -> None:
        self.pkm_u8 = None
        self.pkm_s16 = None
        self.tree_u8 = []
        self.tree_s16 = []
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_f", None) is not None:
            self._f.close()
            self._f = None

    def __del__(self) -> None:
        self.close()

    @staticmethod
    def _rms_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps))

    def _unpack_pkm_rows(self, indices: np.ndarray) -> np.ndarray:
        flat = indices.reshape(-1)
        u8 = self.pkm_u8[flat]
        lo = (u8 & 0x0F).astype(np.int16) - 8
        hi = ((u8 >> 4) & 0x0F).astype(np.int16) - 8
        q = np.empty((flat.shape[0], self.emb_dim), dtype=np.float32)
        q[:, 0::2] = lo
        q[:, 1::2] = hi
        s = self.pkm_s16[flat].astype(np.float32)[:, None]
        out = np.where(s > 0.0, q * s, 0.0)
        return out.reshape(*indices.shape, self.emb_dim)

    def _pkm_lookup(self, h_in: np.ndarray, q_w: np.ndarray) -> tuple[np.ndarray, int]:
        T = h_in.shape[0]
        q_raw = (self._rms_norm(h_in) @ q_w.T).reshape(T, self.n_heads, 2, self.key_dim)
        q1 = self._rms_norm(q_raw[:, :, 0, :])
        q2 = self._rms_norm(q_raw[:, :, 1, :])
        inv_s = 1.0 / np.sqrt(float(self.key_dim))
        s1 = np.einsum("thd,hkd->thk", q1, self.k1_n) * inv_s
        s2 = np.einsum("thd,hkd->thk", q2, self.k2_n) * inv_s

        k_sub = min(self.top_k, self.sub_k)
        i1 = np.argpartition(-s1, k_sub - 1, axis=-1)[..., :k_sub]
        v1 = np.take_along_axis(s1, i1, axis=-1)
        o1 = np.argsort(-v1, axis=-1, kind="stable")
        i1 = np.take_along_axis(i1, o1, axis=-1)
        v1 = np.take_along_axis(v1, o1, axis=-1)

        i2 = np.argpartition(-s2, k_sub - 1, axis=-1)[..., :k_sub]
        v2 = np.take_along_axis(s2, i2, axis=-1)
        o2 = np.argsort(-v2, axis=-1, kind="stable")
        i2 = np.take_along_axis(i2, o2, axis=-1)
        v2 = np.take_along_axis(v2, o2, axis=-1)

        comb_s = (v1[..., :, None] + v2[..., None, :]).reshape(T, self.n_heads, k_sub * k_sub)
        comb_i = (i1[..., :, None] * self.sub_k + i2[..., None, :]).reshape(T, self.n_heads, k_sub * k_sub)
        sel = np.argpartition(-comb_s, k_sub - 1, axis=-1)[..., :k_sub]
        top_s = np.take_along_axis(comb_s, sel, axis=-1)
        top_i = np.take_along_axis(comb_i, sel, axis=-1)
        o3 = np.argsort(-top_s, axis=-1, kind="stable")
        top_s = np.take_along_axis(top_s, o3, axis=-1)
        top_i = np.take_along_axis(top_i, o3, axis=-1)

        logits = top_s * 4.0
        logits = logits - logits.max(axis=-1, keepdims=True)
        ex = np.exp(logits)
        probs = ex / ex.sum(axis=-1, keepdims=True)
        vals = self._unpack_pkm_rows(top_i)
        nbytes = int(T * self.n_heads * k_sub * (self.emb_dim // 2 + 2))
        return (vals * probs[..., None]).sum(axis=-2).mean(axis=-2), nbytes

    def _route_tree(self, ti: int, z: np.ndarray) -> np.ndarray:
        is_int = self.ram[f"tree.{ti}.is_internal"].astype(bool)
        lc = self.ram[f"tree.{ti}.left_child"]
        rc = self.ram[f"tree.{ti}.right_child"]
        nw = self.ram[f"tree.{ti}.node_w"]
        nb = self.ram[f"tree.{ti}.node_b"]
        ntl = self.ram[f"tree.{ti}.node_to_leaf"]
        idx = np.zeros((z.shape[0],), dtype=np.int32)
        for _ in range(int(self.tree_info[ti]["max_depth"])):
            cur_int = is_int[idx]
            go_r = (z * nw[idx]).sum(axis=-1) > nb[idx]
            nxt = np.where(go_r, rc[idx], lc[idx])
            idx = np.where(cur_int, nxt, idx)
        return ntl[idx]

    def _apply_tree_leaf(self, ti: int, leaf_ids: np.ndarray, h_norm: np.ndarray, active_mask: np.ndarray) -> tuple[np.ndarray, int]:
        T = h_norm.shape[0]
        out = np.zeros((T, self.hidden_size), dtype=np.float32)
        nbytes = 0
        leaf_bytes = self.n_sub * (self.hidden_size // 2 + 2)
        for t in range(T):
            if not active_mask[t]:
                continue
            c = int(leaf_ids[t])
            u8 = self.tree_u8[ti][c]
            lo = (u8 & 0x0F).astype(np.int16) - 8
            hi = ((u8 >> 4) & 0x0F).astype(np.int16) - 8
            q = np.empty((self.n_sub, self.hidden_size), dtype=np.float32)
            q[:, 0::2] = lo
            q[:, 1::2] = hi
            s = self.tree_s16[ti][c].astype(np.float32)[:, None]
            rows = np.where(s > 0.0, q * s, 0.0)
            A = rows[: self.rank]
            B = rows[self.rank : 2 * self.rank]
            b = rows[2 * self.rank]
            z = A @ h_norm[t]
            out[t] = (B.T @ z) + b
            nbytes += leaf_bytes
        return out, nbytes

    def apply_np(self, h_np: np.ndarray, input_ids: list[int], state: L18State, *,
                 candidates: list[L18State] | None = None, parents: tuple[int, ...] | None = None) -> np.ndarray:
        t0 = time.perf_counter()
        T = int(h_np.shape[0])
        tok_mask = np.zeros((T, 1), dtype=np.float32)
        prompt_spans: list[tuple[int, int, np.ndarray]] = []
        base = state
        think_mask = np.zeros((T, 1), dtype=np.float32)
        bytes_read = 0

        for j, tid in enumerate(input_ids):
            if candidates is not None:
                # Fork from the causal parent. Only the accepted tip becomes persistent.
                parent = parents[j] if parents is not None else len(candidates) - 1
                state = (base if parent < 0 else candidates[parent]).clone()
                candidates.append(state)
            is_spec = tid in self.special_set
            tok_mask[j, 0] = 0.0 if is_spec else 1.0
            if not state.seen_model:
                if tid == TOK_MSG_MODEL:
                    state.seen_model = True
                    if state.prompt_h_count > 0:
                        h_p = (state.prompt_h_sum / float(state.prompt_h_count)).astype(np.float32)[None, :]
                        ep, nb = self._pkm_lookup(h_p, self.ram["pkm.w_q_prompt"])
                        state.cached_prompt_e = ep[0]
                        bytes_read += nb
                    else:
                        state.cached_prompt_e = np.zeros((self.emb_dim,), dtype=np.float32)
                elif not is_spec:
                    state.prompt_h_sum += h_np[j].astype(np.float64)
                    state.prompt_h_count += 1
            else:
                if tid == TOK_MSG_USER:
                    state.seen_model = False
                    state.in_thinking = False
                    state.prompt_h_sum[:] = 0.0
                    state.prompt_h_count = 0
                    state.cached_prompt_e = None
                else:
                    if tid == TOK_CONTENT_THINK:
                        state.in_thinking = True
                    elif tid in (TOK_END_MSG, TOK_CONTENT_TEXT):
                        state.in_thinking = False
                    if state.in_thinking and not is_spec:
                        think_mask[j, 0] = 1.0
            if state.seen_model and state.cached_prompt_e is not None:
                anchor = state.cached_prompt_e
                if prompt_spans and prompt_spans[-1][2] is anchor:
                    prompt_spans[-1] = (prompt_spans[-1][0], j + 1, anchor)
                else:
                    prompt_spans.append((j, j + 1, anchor))

        def _scalar(key: str) -> float:
            return float(np.asarray(self.ram[key], dtype=np.float32).reshape(-1)[0])

        h = h_np.astype(np.float32)
        e_raw, nb_pkm = self._pkm_lookup(h, self.ram["pkm.w_q"])
        bytes_read += nb_pkm
        e = e_raw * tok_mask
        gt_q = self._rms_norm(h @ self.ram["pkm.w_gate_tok"].T)
        gt_k = self._rms_norm(e)
        g_tok = (gt_q * gt_k).sum(axis=-1, keepdims=True) / np.sqrt(float(self.emb_dim)) + _scalar("pkm.tok_gate_bias")
        m_p = self.pkm_margin
        alpha_t = np.maximum(np.tanh(g_tok) - m_p, 0.0) / max(1e-4, 1.0 - m_p)
        alpha_t = alpha_t * tok_mask
        ts = float(np.clip(_scalar("pkm.think_scale"), 0.0, 2.0))
        alpha_t = alpha_t * (1.0 + think_mask * (ts - 1.0))

        v = e @ self.ram["pkm.w_v"].T
        gamma = _scalar("pkm.film_scale") * np.tanh(e @ self.ram["pkm.w_gamma"].T)
        delta = (alpha_t * _scalar("pkm.out_scale")) * (v + gamma * h)

        for start, end, anchor in prompt_spans:
            e_p = anchor[None, :]
            gp_q = self._rms_norm(h[start:end] @ self.ram["pkm.w_gate_prompt"].T)
            gp_k = self._rms_norm(e_p)
            g_pr = (gp_q * gp_k).sum(axis=-1, keepdims=True) / np.sqrt(float(self.emb_dim)) + _scalar("pkm.prompt_gate_bias")
            alpha_p = np.maximum(np.tanh(g_pr) - m_p, 0.0) / max(1e-4, 1.0 - m_p)
            alpha_p = alpha_p * tok_mask[start:end]
            vp = e_p @ self.ram["pkm.w_v_prompt"].T
            gp = _scalar("pkm.prompt_film_scale") * np.tanh(e_p @ self.ram["pkm.w_gamma_prompt"].T)
            delta[start:end] += (alpha_p * _scalar("pkm.prompt_out_scale")) * (vp + gp * h[start:end])

        h1 = h + delta

        h1_norm = self._rms_norm(h1)
        g_logit = (h1_norm @ self.ram["tree.w_gate_w"].T) + _scalar("tree.w_gate_b")
        m_t = self.tree_margin
        alpha_g = np.maximum(np.tanh(g_logit) - m_t, 0.0) / max(1e-4, 1.0 - m_t)
        alpha_g = alpha_g * tok_mask
        active_mask = alpha_g[:, 0] > 0.0

        out = h1
        if bool(active_mask.any()):
            z_route = h1 @ self.ram["tree.route_proj"]
            tree_scales = self.ram["tree.tree_scales"]
            delta_tot = np.zeros_like(h1)
            for ti in range(len(self.tree_info)):
                leaf_ids = self._route_tree(ti, z_route)
                eb_w = self.ram[f"tree.{ti}.eb_shrink"][leaf_ids][:, None]
                d_t, nb_t = self._apply_tree_leaf(ti, leaf_ids, h1_norm, active_mask)
                bytes_read += nb_t
                delta_tot += (float(tree_scales[ti]) * eb_w) * d_t
            out = h1 + alpha_g * delta_tot

        if self.store is not None:
            self.store.stats["l18_bytes_read"] = int(self.store.stats["l18_bytes_read"]) + bytes_read
            self.store.stats["l18_seconds"] = float(self.store.stats["l18_seconds"]) + (time.perf_counter() - t0)
        return out

    def __call__(self, h: mx.array, input_ids: list[int] | np.ndarray | mx.array, cache: Any, *, tree_spec=None) -> mx.array:
        ids_arr = np.array(input_ids, dtype=np.int64).reshape(-1) if isinstance(input_ids, mx.array) else np.asarray(input_ids, dtype=np.int64).reshape(-1)
        ids = [int(x) for x in ids_arr.tolist()]
        if getattr(cache, "l18_state", None) is None:
            cache.l18_state = L18State(self.hidden_size)
        is_3d = h.ndim == 3
        h2 = h[0] if is_3d else h
        mx.eval(h2)
        patched = self.apply_np(
            np.array(h2.astype(mx.float32)), ids, cache.l18_state,
            candidates=cache._spec_l18 if getattr(cache, "_spec_recording", False) else None,
            parents=tree_spec["parents"] if tree_spec is not None else None,
        )
        out = mx.array(patched).astype(h.dtype)
        return out[None, :, :] if is_3d else out
