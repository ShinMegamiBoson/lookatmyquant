"""Numerical wire-compatibility tests for packed and split Inkling on Apple Metal."""
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")

from runtime_mlx.inkling import fast_kernels as fk
from runtime_mlx.inkling.model import (
    Inkling2Cache, Inkling2Config, PackedEmbed, PackedLinear, PackedLMHead, PackedMoE,
)
from runtime_mlx.inkling.split import SplitPackedMoE, SplitStore
from runtime_cuda.tests.inkling_v080_fixture import (
    DENSE_FORMATS, GU_FORMATS, WIRE_ID, LatinTokenizer, linear_case, moe_case, vocab_case,
)


def test_standalone_mlx_format_metadata(tmp_path):
    """Load a copy of the MLX package with no runtime_cuda available to Python."""
    from runtime_cuda import format_metadata

    shutil.copytree(Path(__file__).parent, tmp_path / "runtime_mlx",
                    ignore=shutil.ignore_patterns("__pycache__", "test_*.py"))
    script = """
import json
import sys
sys.modules['runtime_cuda'] = None
from runtime_mlx.inkling import fast_kernels, format_metadata as meta, model, split
assert model.ID_TO_FMT is split.ID_TO_FMT is meta.ID_TO_FMT
assert fast_kernels.FMT_ID is meta.FMT_ID
print(json.dumps([meta.ID_TO_FMT, meta.FMT_ID, meta.NVFP4_FID, meta.EXPERT_FIDS, meta.FMT_PARAMS]))
"""
    proc = subprocess.run([sys.executable, "-B", "-c", script], cwd=tmp_path,
                          env={**os.environ, "PYTHONPATH": str(tmp_path)}, check=True,
                          text=True, capture_output=True)
    names = ("ID_TO_FMT", "FMT_ID", "NVFP4_FID", "EXPERT_FIDS", "FMT_PARAMS")
    assert json.loads(proc.stdout) == json.loads(json.dumps([getattr(format_metadata, k) for k in names]))


def test_decoder_layer_resolves_file_and_embedded_tables(tmp_path):
    from runtime_mlx.inkling.model import PackedDecoderLayer
    from runtime_mlx.inkling.split import load_luts, load_packed_arrays
    from runtime_mlx.test_inkling import build_mini_packed_dir

    build_mini_packed_dir(tmp_path)
    cfg = Inkling2Config.from_json(tmp_path / "config.json")
    steering = mx.load(str(tmp_path / "steering.safetensors"))
    tables = load_luts(tmp_path)
    expected = PackedDecoderLayer(0, cfg, tmp_path, tables, None, steering)
    x = mx.array(np.random.default_rng(42).normal(size=(1, 8, cfg.hidden_size)), mx.float32)

    # Relative-position and value projections each need a different layer-local table.
    # The incorrect global and sidecar entries make both precedence rules observable.
    globals_ = {**tables, "ht2": mx.zeros_like(tables["ht2"]), "rtr4": mx.zeros_like(tables["rtr4"])}
    mx.save_safetensors(str(tmp_path / "luts.safetensors"), globals_)
    arrays = load_packed_arrays(tmp_path, "layer_00_packed")
    mx.save_safetensors(str(tmp_path / "layer_00_packed.safetensors"), {
        **{k: mx.array(v) for k, v in arrays.items()}, "luts.rtr4": tables["rtr4"],
    })
    np.savez(tmp_path / "layer_00_luts.npz", ht2=np.array(tables["ht2"]), rtr4=np.array(globals_["rtr4"]))
    actual = PackedDecoderLayer(0, cfg, tmp_path, load_luts(tmp_path), None, steering)
    for name in ("rel_lin", "v_lin", "moe"):
        want = np.array(getattr(expected, name)(x))
        assert np.any(want)
        np.testing.assert_array_equal(getattr(actual, name)(x), want)


def _assert_close(actual, expected, tolerance):
    actual = np.asarray(actual, dtype=np.float32)
    assert actual.shape == expected.shape
    worst = np.max(np.abs(actual - expected))
    assert worst < tolerance, f"maximum absolute difference {worst:.7g} >= {tolerance}"


@lru_cache(maxsize=1)
def _uses_reduced_matmul_precision():
    # MLX can use TensorFloat-32 for float32 matrix products on Metal. This exact
    # value loses its low bit in TF32. MLX_ENABLE_TF32=0 requests full FP32.
    value = 1 + 2**-13
    matrix = mx.array(np.full((2, 8, 7), value, np.float32))
    result = (mx.ones((8, 8)) @ matrix)[0, 0, 0].item()
    assert result in (8, 8 * value)
    if os.environ.get("MLX_ENABLE_TF32") == "0":
        assert result == 8 * value
    return result == 8


def _rotation_tolerance(half_tolerance=5e-3):
    return half_tolerance if _uses_reduced_matmul_precision() else 1e-4


def _luts(case_luts):
    return {name: mx.array(table) for name, table in case_luts.items()}


@pytest.mark.parametrize("fmt", DENSE_FORMATS)
@pytest.mark.parametrize("out_rot", [False, True])
def test_linear_matches_pack_time_weights(fmt, out_rot):
    meta, arrays, luts, x, y = linear_case(fmt, out_rot=out_rot)
    linear = PackedLinear(meta, arrays, _luts(luts))
    for tokens in (1, 8, 33):
        _assert_close(linear(mx.array(x[:tokens])), y[:tokens], _rotation_tolerance())


@pytest.mark.parametrize("width,extension", [(128, "npz"), (128, "safetensors"),
                                             (2304, "npz"), (2304, "safetensors")])
def test_vocabulary_buckets_match_dense_weights(tmp_path, width, extension):
    tables, norm, weights, keep = vocab_case(tmp_path, width, extension)
    tables = _luts(tables)
    embed = PackedEmbed(tmp_path, tables, mx.array(norm), 1e-6)
    assert embed._fast == (width == 2304)
    ids = np.random.default_rng(42).permutation(len(weights)).astype(np.int32)
    rows = weights[ids]
    expected = rows * norm / np.sqrt(np.mean(rows**2, axis=-1, keepdims=True) + 1e-6)
    _assert_close(embed(mx.array(ids)), expected[None], 1e-4 if embed._fast else _rotation_tolerance())
    x = np.random.default_rng(51).normal(0, .35, (1, 33, width)).astype(np.float32)
    cap = 3.75
    logits = cap * np.tanh((x @ weights.T) / cap)
    for codec in ("full", "latin"):
        head = PackedLMHead(tmp_path, tables, fk.build_fast_luts(tables), cap, width,
                            codec=codec, tokenizer=LatinTokenizer())
        assert head._fast == (width == 2304)
        kept = keep if codec == "latin" else np.ones_like(keep)
        for t in (1, 8, 33):
            actual = np.asarray(head(mx.array(x[:, :t])))
            _assert_close(actual[..., kept], logits[:, :t, kept], 5e-3 if head._fast else _rotation_tolerance())
            assert np.isneginf(actual[..., ~kept]).all()


def test_lm4_lm5_only_head_uses_release_size_matmul(tmp_path):
    width = 2304
    tables, _, weights, _ = vocab_case(tmp_path, width, formats=("lm4", "lm5"))
    luts = _luts(tables)
    head = PackedLMHead(tmp_path, luts, fk.build_fast_luts(luts), 3., width)
    assert head._fast
    x = np.random.default_rng(16).normal(0, .35, (1, 33, width)).astype(np.float32)
    expected = 3 * np.tanh((x @ weights.T) / 3)
    for t in (1, 8, 33):
        _assert_close(head(mx.array(x[:, :t])), expected[:, :t], 5e-3)


def _packed(case, fast):
    h = len(case.arrays["gu_signs_in"])
    cfg = Inkling2Config(hidden_size=h, intermediate_size=len(case.arrays["dn_signs_in"]),
                         n_routed_experts=len(case.router), num_experts_per_tok=case.top_k,
                         route_scale=1.)
    luts = _luts(case.luts)
    return cfg, PackedMoE(case.arrays, luts, fk.build_fast_luts(luts) if fast else None,
                          mx.array(case.router), mx.array(case.bias), cfg)


@pytest.mark.parametrize("fast", [False, True], ids=["fallback", "fast-2304"])
@pytest.mark.parametrize("out_rot", [False, True])
def test_eight_trellis_slabs_and_native_nvfp4(fast, out_rot):
    case = moe_case(h=2304 if fast else 128, i=1152 if fast else 128,
                    experts=128 if fast else 18, out_rot=out_rot)
    gu = set(case.arrays["gu_map"][:, 0])
    dn = set(case.arrays["dn_map"][:, 0])
    assert len(gu) == len(dn) == 9 and 7 in gu & dn
    assert gu | dn == set(range(14))
    cfg, moe = _packed(case, fast)
    assert moe._fast == fast
    if fast:
        # The unified kernels already own the payloads. The model must release
        # the per-format fallback copies when constructing a release-size layer.
        assert not getattr(moe, "gu_slabs", None) and not getattr(moe, "dn_slabs", None)
        assert getattr(moe, "gu_nvfp4", None) is None and getattr(moe, "dn_nvfp4", None) is None
    for t in (1, 8, 33):
        x = mx.array(case.x[:t][None])
        expected = case.reference(t)
        _assert_close(moe(x), expected[None], 1e-3 if fast else _rotation_tolerance(1e-3))
        if fast:
            # The decoder normally enters via this path. Zero conv/residual leaves
            # just the documented skip coefficient on the raw MoE output.
            cache = Inkling2Cache(cfg)
            fused = moe.forward_fast_fused(x, mx.zeros((t, cfg.hidden_size)),
                                           mx.zeros((4, cfg.hidden_size)), cache, 0, t)
            _assert_close(fused, expected / np.sqrt(5), 1e-3)


@pytest.mark.parametrize("side", ["gu", "dn"])
def test_one_sided_rotation(side, monkeypatch):
    from runtime_mlx.inkling import kernels, model

    case = moe_case()
    del case.arrays["dn_signs_out" if side == "gu" else "gu_signs_out"]
    _, moe = _packed(case, False)
    shapes = []
    rotate_out = kernels.rht_apply_out

    def trace(y, signs):
        shapes.append(y.shape)
        return rotate_out(y, signs)

    monkeypatch.setattr(kernels, "rht_apply_out", trace)
    monkeypatch.setattr(model, "rht_apply_out", trace)
    _assert_close(moe(mx.array(case.x[:8][None])), case.reference(8)[None], _rotation_tolerance(1e-3))
    assert shapes == ([(8, 128)] if side == "dn" else [(8 * case.top_k, 256)])


def test_legacy_all_eight_ids_without_output_signs():
    case = moe_case(legacy=True, out_rot=False)
    assert set(case.arrays["gu_map"][:, 0]) == set(range(8))
    _, moe = _packed(case, False)
    _assert_close(moe(mx.array(case.x[None])), case.reference(33)[None], _rotation_tolerance(1e-3))


def _write_split(directory, case, version):
    """Keep one slot of each format, serialize the other slot in gu-then-dn order."""
    resident = {k: v for k, v in case.arrays.items() if "_signs_" in k}
    records = []
    hot_slots = {}
    with (directory / "experts.bin").open("wb") as stream:
        for eid in range(len(case.router)):
            kept = eid % 2 == 0
            record = {"kept": kept}
            start = stream.tell()
            for side in ("gu", "dn"):
                fmt, matrix = case.expert_weights[side][eid]
                fid, loc = case.arrays[f"{side}_map"][eid].tolist()
                if kept:
                    old_slots = hot_slots.setdefault((side, fmt), [])
                    if loc not in old_slots:
                        old_slots.append(loc)
                    record[side] = {"fid": fid, "loc": old_slots.index(loc)}
                else:
                    codes, scales = matrix.arrays["codes"], matrix.arrays["scales"]
                    record[side] = {"fid": fid, "codes": codes.nbytes, "scales": scales.nbytes}
                    if fmt == "nvfp4":
                        record[side]["outer"] = float(matrix.arrays["outer"])
                    stream.write(codes.tobytes())
                    stream.write(scales.tobytes())
            if not kept:
                record.update(off=start, len=stream.tell() - start)
            records.append(record)
    for (side, fmt), slots in hot_slots.items():
        prefix = f"{side}_{fmt}_"
        for key in case.arrays:
            if key.startswith(prefix):
                resident[key] = case.arrays[key][slots]
    manifest = {"format": f"inkling2-split-v{version}", "cache_bytes": 4_000_000,
                "layers": [{"cold_file": "experts.bin", "experts": records}]}
    (directory / "split.json").write_text(json.dumps(manifest))
    return resident


@pytest.mark.parametrize("version,out_rot,legacy", [(1, False, True), (2, False, False), (2, True, False)])
def test_split_mixed_kept_cached_and_pread(tmp_path, version, out_rot, legacy):
    case = moe_case(legacy=legacy, out_rot=out_rot)
    resident = _write_split(tmp_path, case, version)
    store = SplitStore(tmp_path)
    cfg = Inkling2Config(hidden_size=128, intermediate_size=128, n_routed_experts=len(case.router),
                         num_experts_per_tok=case.top_k, route_scale=1.)
    try:
        split = SplitPackedMoE(0, resident, _luts(case.luts), mx.array(case.router),
                               mx.array(case.bias), cfg, store)
        for t in (1, 8, 33):
            store.clear_cache()
            store.reset_stats()
            inputs = mx.array(case.x[None, :t])
            expected = case.reference(t)[None]
            _assert_close(split(inputs), expected, _rotation_tolerance(1e-3))
            assert store.stats["kept"] > 0 and store.stats["bytes_read"] > 0
            reads = store.stats["reads"]
            _assert_close(split(inputs), expected, _rotation_tolerance(1e-3))
            assert store.stats["cached"] > 0
            if t == 1:
                assert store.stats["reads"] == reads
    finally:
        store.close()


def test_inkling_wire_ids_reuse_canonical_metal_compute_and_planner():
    case = moe_case()
    raw = mx.array(case.x[:8], mx.float16)
    fast_luts = fk.build_fast_luts(_luts(case.luts))
    compute = fk._make_unified_moe_kernel
    planner = fk._make_moe_plan_only_kernel
    last_misses = None
    for layout in (("nvfp4", "rtr1p5", "rtr4"), GU_FORMATS):
        # Pass actual on-disk Inkling IDs, not generated IDs from the Metal backend.
        maps = mx.array([WIRE_ID[layout[e % len(layout)]] for e in range(18)], mx.uint32)
        slabs = [(WIRE_ID[fmt], mx.array(case.arrays[f"gu_{fmt}_codes"]),
                  mx.array(case.arrays[f"gu_{fmt}_scales"]), None, None)
                 for fmt in layout if fmt != "nvfp4"]
        nv = tuple(mx.array(case.arrays[f"gu_nvfp4_{k}"]) for k in ("codes", "scales", "outer"))
        side = fk.UnifiedMoESide(slabs, maps, mx.zeros(18, mx.uint32), 256, 128,
                                 fast_luts, (nv[0].view(mx.uint32), *nv[1:]))
        assert set(side.fids) == {WIRE_ID[fmt] for fmt in GU_FORMATS}
        for t in (1, 8):
            expert = np.arange(t * 8) % len(layout)
            y = side(raw[:t], mx.array(expert, mx.uint32), x_div=8, x_raw_f16=raw[:t])
            want = np.vstack([case.expert_weights["gu"][GU_FORMATS.index(layout[e])][1]
                              .project(case.x[row // 8:row // 8 + 1]) for row, e in enumerate(expert)])
            _assert_close(y, want, 1e-3)
        misses = (compute.cache_info().misses, planner.cache_info().misses)
        if last_misses is not None:
            assert misses == last_misses
        last_misses = misses
