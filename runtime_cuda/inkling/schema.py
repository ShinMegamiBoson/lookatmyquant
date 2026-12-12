"""What a packed Inkling-2-Mini directory may contain, checked before loading.

The runtime refuses a file that uses anything it does not implement - an unknown format id, tensor, lookup table,
manifest format or model option - instead of silently skipping it. When upstream (`runtime_mlx/inkling/`) adds a
format, files using it fail here with a message naming what is new, which is the cue to port it (see SYNC.md).

    python -m runtime_cuda.inkling.schema models/Inkling-2-Mini-LookAtMyQuant-11.2GB
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from ..format_metadata import E2M1, EXPERT_FIDS, FMT_ID, FMT_PARAMS, NVFP4_FID, e4m3_table_np, embedded_lut_format
from .artifacts import open_packed, packed_path

LM_FMTS = ("lm4", "lm5", "lm6", "lm8")
LINEAR_FMTS = set(FMT_PARAMS) | set(LM_FMTS)
LINEAR_NAMES = {
    "self_attn.q_proj.linear", "self_attn.k_proj.linear", "self_attn.v_proj.linear", "self_attn.o_proj.linear",
    "self_attn.o_proj.gate_proj", "self_attn.relative_position_bias.linear",
}
LUT_NAMES = set(FMT_PARAMS) | {"nvfp4_e2m1", "nvfp4_e4m3"}
MANIFEST_FORMATS = re.compile(r"^inkling2-packed-v1(-[a-z0-9]+)*$")


class UnsupportedPackedFile(ValueError):
    """The packed file uses something this runtime does not implement."""


def _packed_keys(path: Path) -> list[str]:
    with open_packed(path) as arrays:
        return list(arrays)


def _layer_key_ok(key: str) -> bool:
    m = re.fullmatch(r"lin_(\w+?)_(codes|scales|signs_in|signs_out|levels)", key)
    if m:
        return True
    if embedded_lut_format(key) is not None:
        return True
    if key in ("gu_signs_in", "dn_signs_in", "gu_signs_out", "dn_signs_out",
               "gu_map", "dn_map", "gu_rg_map", "dn_rg_map"):
        return True
    m = re.fullmatch(r"(gu|dn)_(\w+)_(codes|scales|outer)", key)
    if m:
        fmt, part = m.group(2), m.group(3)
        return (fmt in FMT_PARAMS and part != "outer") or fmt == "nvfp4"
    return False


def check_layer(path: Path, meta: dict, arrays=None, *, deep: bool = True) -> list[str]:
    """Check layer metadata and, when the packed arrays are open, the expert maps."""
    name = path.name
    keys = list(arrays) if arrays is not None else _packed_keys(path)
    unknown = [k for k in keys if not _layer_key_ok(k)]
    if unknown:
        raise UnsupportedPackedFile(f"{name}: unknown tensors {unknown[:6]}")
    for lname, lm in meta.get("linears", {}).items():
        if lname not in LINEAR_NAMES:
            raise UnsupportedPackedFile(f"{name}: unknown linear {lname!r}")
        if lm.get("fmt") not in LINEAR_FMTS:
            raise UnsupportedPackedFile(f"{name}: linear {lname} uses unknown format {lm.get('fmt')!r}")
    missing = sorted(LINEAR_NAMES - set(meta.get("linears", {})))
    if missing:
        raise UnsupportedPackedFile(f"{name}: missing linears {missing}")
    for side in ("gu", "dn"):
        fmts = set(meta.get("experts", {}).get(side, {}))
        bad = fmts - set(FMT_PARAMS) - {"nvfp4"}
        if bad:
            raise UnsupportedPackedFile(f"{name}: experts ({side}) use unknown formats {sorted(bad)}")
        if arrays is not None and deep:
            legacy, grouped = f"{side}_map", f"{side}_rg_map"
            if (legacy in keys) == (grouped in keys):
                raise UnsupportedPackedFile(f"{name}: expected exactly one {side} expert map")
            key = grouped if grouped in keys else legacy
            emap = np.asarray(arrays[key])
            if emap.ndim != (3 if key == grouped else 2) or emap.shape[-1] != 2 or not emap.size:
                raise UnsupportedPackedFile(f"{name}: invalid shape for {key}: {emap.shape}")
            pairs = emap.reshape(-1, 2)
            for fid in np.unique(pairs[:, 0]).tolist():
                if fid not in EXPERT_FIDS:
                    raise UnsupportedPackedFile(f"{name}: {side} experts use unknown format id {fid}")
                if key == grouped and fid == NVFP4_FID:
                    raise UnsupportedPackedFile(f"{name}: row-group NVFP4 experts are unsupported")
                fmt = EXPERT_FIDS[fid]
                codes = f"{side}_{fmt}_codes"
                if codes not in keys:
                    raise UnsupportedPackedFile(f"{name}: {key} references missing {codes}")
                shape = arrays.shape(codes) if hasattr(arrays, "shape") else arrays[codes].shape
                locs = pairs[pairs[:, 0] == fid, 1]
                if locs.max() >= shape[0] or locs.min() < 0:
                    raise UnsupportedPackedFile(f"{name}: {side} {fmt} index outside the slab")
    return keys


def check_buckets(path: Path, meta: list[dict]) -> None:
    keys = set(_packed_keys(path))
    for bm in meta:
        if bm["opt"] not in LINEAR_FMTS:
            raise UnsupportedPackedFile(f"{path.name}: bucket {bm['kb']} uses unknown format {bm['opt']!r}")
    allowed = {"order"} | {f"b{bm['kb']}_{p}" for bm in meta for p in ("codes", "scales", "signs_in", "levels")}
    unknown = sorted(keys - allowed)
    if unknown:
        raise UnsupportedPackedFile(f"{path.name}: unknown tensors {unknown[:6]}")


def check_config(cfg_path: Path) -> int:
    raw = json.loads(cfg_path.read_text())
    tc = raw.get("text_config", raw)
    if tc.get("n_shared_experts", 0):
        raise UnsupportedPackedFile(f"config: n_shared_experts={tc['n_shared_experts']} is not implemented")
    if tc.get("loop_config", {}).get("is_varloop", False):
        raise UnsupportedPackedFile("config: loop_config.is_varloop is not implemented")
    n = tc.get("num_hidden_layers")
    if type(n) is not int or n < 1:
        raise UnsupportedPackedFile("config: num_hidden_layers must be a positive integer")
    local = set(tc.get("local_layer_ids", []))
    types = tc.get("layer_types") or ["hybrid" if (i + 1) % 6 == 0 else "hybrid_sliding" for i in range(n)]  # transformers' default
    if {i for i, t in enumerate(types) if t.endswith("sliding")} != local:  # the runtimes read local_layer_ids
        raise UnsupportedPackedFile(f"config: local_layer_ids {sorted(local)} disagree with layer_types {types} "
                                    "(transformers reads layer_types, runtime_mlx local_layer_ids)")
    if tc.get("rel_extent") != tc.get("sliding_window_size"):  # runtime_mlx uses rel_extent for every layer,
        # transformers uses sliding_window_size for sliding layers; the released files set both to 1024
        raise UnsupportedPackedFile(f"config: rel_extent={tc.get('rel_extent')} != sliding_window_size={tc.get('sliding_window_size')} "
                                    "(runtime_mlx and transformers define sliding layers' bias range differently)")
    for swa, full in (("swa_num_attention_heads", "num_attention_heads"), ("swa_num_key_value_heads", "num_key_value_heads"), ("swa_head_dim", "head_dim")):
        if swa in tc and tc[swa] != tc[full]:  # the runtime gives sliding layers the full layers' head shape
            raise UnsupportedPackedFile(f"config: {swa}={tc[swa]} differs from {full}={tc[full]}, which is not implemented")
    return n


def validate_packed_dir(packed_dir: str | Path, deep: bool = True) -> dict:
    """Raises UnsupportedPackedFile on anything unknown. `deep` also opens each layer's expert maps (cheap: two
    small arrays a layer). Returns a summary of the formats the file uses."""
    d = Path(packed_dir)
    n_layers = check_config(d / "config.json")
    layer_stems = [f"layer_{index:02d}" for index in range(n_layers)]
    expected = {packed_path(d, f"{stem}_packed").name for stem in layer_stems}
    expected.update(f"{stem}_meta.json" for stem in layer_stems)
    actual = {path.name for path in d.glob("layer_*_meta.json") if path.is_file()}
    for suffix in (".safetensors", ".npz"):
        actual.update(packed_path(d, path.stem).name for path in d.glob(f"layer_*_packed{suffix}") if path.is_file())
    if expected != actual:
        raise UnsupportedPackedFile(
            f"invalid layer files: missing {sorted(expected - actual)}, unexpected {sorted(actual - expected)}"
        )
    man = d / "manifest.json"
    if man.exists():
        fmt = json.loads(man.read_text()).get("format", "")
        if not MANIFEST_FORMATS.match(fmt):
            raise UnsupportedPackedFile(f"manifest: unknown format {fmt!r}")
        ids = json.loads(man.read_text()).get("fmt_ids", {})
        known = FMT_ID
        for k, v in ids.items():
            if known.get(k, v) != v:
                raise UnsupportedPackedFile(f"manifest: format {k} has id {v}, this runtime expects {known[k]}")
            if k not in known:
                raise UnsupportedPackedFile(f"manifest: unknown format {k!r} (id {v})")
    lut_path = packed_path(d, "luts")
    with open_packed(lut_path) as tables:
        unknown = set(tables) - LUT_NAMES
        if unknown:
            raise UnsupportedPackedFile(f"{lut_path.name}: unknown tables {sorted(unknown)}")
        for key, standard in (("nvfp4_e2m1", E2M1), ("nvfp4_e4m3", e4m3_table_np())):
            if key in tables and not np.array_equal(tables[key].reshape(-1), standard):
                raise UnsupportedPackedFile(f"{lut_path.name}: {key} differs from the standard table")
    used: dict[str, int] = {}
    safe_shards = int(lut_path.suffix == ".safetensors")
    for stem in layer_stems:
        p = packed_path(d, f"{stem}_packed")
        overrides = packed_path(d, f"{stem}_luts")
        safe_shards += (p.suffix == ".safetensors") + (overrides.suffix == ".safetensors")
        if overrides.is_file():
            unknown = set(_packed_keys(overrides)) - FMT_PARAMS.keys()
            if unknown:
                raise UnsupportedPackedFile(f"{overrides.name}: unknown tables {sorted(unknown)}")
        meta = json.loads((d / f"{stem}_meta.json").read_text())
        with open_packed(p) as arrays:
            keys = check_layer(p, meta, arrays, deep=deep)
            if overrides.is_file() or any(embedded_lut_format(key) is not None for key in keys):
                used["layer_luts"] = used.get("layer_luts", 0) + 1
            for side in ("gu", "dn"):
                if f"{side}_signs_out" in arrays:
                    used["experts:out_rot"] = used.get("experts:out_rot", 0) + 1
                counts = meta.get("experts", {}).get(side, {}).copy()
                for fmt in EXPERT_FIDS.values():
                    codes = f"{side}_{fmt}_codes"
                    if fmt not in counts and codes in arrays:
                        counts[fmt] = arrays.shape(codes)[0]
                for f, count in counts.items():
                    used[f"experts:{f}"] = used.get(f"experts:{f}", 0) + count
        for lm in meta["linears"].values():
            used[lm["fmt"]] = used.get(lm["fmt"], 0) + 1
    for kind in ("embed", "head"):
        meta = json.loads((d / f"{kind}_meta.json").read_text())
        bucket_path = packed_path(d, f"{kind}_packed")
        safe_shards += bucket_path.suffix == ".safetensors"
        check_buckets(bucket_path, meta)
        for bm in meta:
            used[f"{kind}:{bm['opt']}"] = used.get(f"{kind}:{bm['opt']}", 0) + 1
    if safe_shards:
        used["packed:safetensors"] = safe_shards
    return used


if __name__ == "__main__":
    import sys

    for path in sys.argv[1:]:
        print(path, json.dumps(validate_packed_dir(path), sort_keys=True))
