"""Cross-layer eviction, payload lifetime and full split-runtime parity on tiny real models."""

from __future__ import annotations

import ctypes
import hashlib
import json
import random
import shutil
import weakref
from collections import OrderedDict

import numpy as np
import pytest

from runtime_cuda.qwen4 import (
    UnifiedCrossLayerLRUPool,
    repack_qwen4_to_unified_lru_split,
    unified_lru,
)
from runtime_cuda.qwen4.codec import ColdExpertBlobStore


@pytest.fixture(autouse=True)
def cache_defaults(monkeypatch):
    for name in ("LAMQ_SPLIT_CACHE_MB", "LAMQ_QWEN4_COLD_CACHE_MB", "LAMQ_SPLIT_ROUTER_BIAS"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("native", [True, False])
def test_lru_against_ordered_dict(native, monkeypatch):
    if native and not (shutil.which('cc') or shutil.which('clang')):
        pytest.skip('native index requires a C compiler')
    if not native:
        monkeypatch.setattr(unified_lru, "_native_library", lambda: None)
    pool = UnifiedCrossLayerLRUPool(129, 11)
    assert pool.using_native_c is native
    rng = random.Random(7291)
    expected = OrderedDict()
    sizes = {(layer, e): rng.randint(1, 24) for layer in range(7) for e in range(9)}
    hits = misses = evictions = peak = 0
    for i in range(5000):
        if i % 4 == 0:
            layer = rng.randrange(7)
            pinned = set()
            pool.begin_token_layer()
        key = layer, rng.randrange(9)
        size = sizes[key]
        if key in expected:
            hits += 1
            expected.move_to_end(key)
        else:
            misses += 1
            while sum(expected.values()) + size > pool.max_bytes or len(expected) == pool.max_slots:
                victim = next(k for k in expected if k not in pinned)
                del expected[victim]
                evictions += 1
            expected[key] = size
        pinned.add(key)
        assert pool.get_or_load(*key, lambda mv, n=size: n, nbytes=size) == size
        peak = max(peak, sum(expected.values()))
        assert pool.snapshot() == expected
        assert pool.cur_bytes == sum(expected.values())
        assert (pool.calls, pool.hits, pool.misses, pool.evictions) == (i + 1, hits, misses, evictions)
    assert pool.peak_bytes == peak
    pool.reset_stats()
    assert pool.cur_bytes == pool.peak_bytes == sum(expected.values())
    assert pool.calls == pool.hits == pool.misses == pool.evictions == 0
    pool.clear()
    assert pool.cur_bytes == 0 and not pool.snapshot()


def test_cross_layer_promotion_and_pinned_siblings():
    pool = UnifiedCrossLayerLRUPool(8, 2)
    assert pool.insert(0, 1, "a", 4)
    assert pool.insert(1, 1, "b", 4)
    pool.begin_token_layer()
    assert pool.lookup(0, 1) == "a"
    assert pool.insert(0, 2, "c", 4)
    assert pool.lookup(1, 1) is None
    assert not pool.insert(0, 3, "d", 4)
    assert not pool.insert(0, 4, "large", 9)
    assert pool.snapshot() == {(0, 1): "a", (0, 2): "c"}
    pool.begin_token_layer()
    assert pool.insert(2, 0, "large", 8)
    assert pool.evictions == 3
    assert pool.cur_bytes == 8


@pytest.mark.parametrize("native", [True, False])
def test_aligned_exact_reads_and_loader_failure(tmp_path, monkeypatch, native):
    if native and not (shutil.which('cc') or shutil.which('clang')):
        pytest.skip('native index requires a C compiler')
    if not native:
        monkeypatch.setattr(unified_lru, "_native_library", lambda: None)
    path = tmp_path / "data"
    path.write_bytes(bytes(range(128)))
    addresses = []

    def build(mv):
        addresses.append(ctypes.addressof(ctypes.c_char.from_buffer(mv)))
        return bytes(mv)

    with path.open("rb") as f:
        pool = UnifiedCrossLayerLRUPool(32, 2, source=lambda layer, e: (f.fileno(), e, 16))
        pool.set_nocache(f.fileno())
        first = pool.get_or_load(0, 0, build)
        assert first is pool.get_or_load(0, 0, build)
        assert pool.get_or_load(1, 1, build) == bytes(range(1, 17))
        assert first == bytes(range(16))
        assert addresses[0] % 16384 == 0 and addresses == [addresses[0]] * 2
        with pytest.raises(OSError):
            pool.get_or_load(1, 120, build)
        with pytest.raises(ZeroDivisionError):
            pool.get_or_load(1, 3, lambda mv: 1 / 0)
        assert pool.bytes_read == 48
        assert pool.cur_bytes == 32 and pool.evictions == 0
        assert pool.get_or_load(1, 3, build) == bytes(range(3, 19))


def test_device_payload_release_raw_api_and_overrides(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    (tmp_path / "experts.bin").write_bytes(bytes(range(32)))
    parts = [{"side": "gu", "name": "codes", "dtype": "uint8", "shape": [16], "nbytes": 16}]
    index = {
        str(e): {"parts": parts, "gu_fmt": "lm4", "dn_fmt": "lm4", "nbytes": 16, "offset": 16 * e}
        for e in range(2)
    }
    layers = [{"experts": {"cold_file": "experts.bin", "cold_index": index}}]
    store = ColdExpertBlobStore(tmp_path, layers, 16)
    builds = 0

    def builder(raw):
        nonlocal builds
        builds += 1
        return torch.tensor(raw["gu"]["codes"])

    try:
        store.begin_layer_access()
        first = store.get_expert_device(0, 0, builder)
        assert store.get_expert_device(0, 0, builder) is first and builds == 1
        victim = weakref.ref(first)
        del first
        store.begin_layer_access()
        second = store.get_expert_device(0, 1, builder)
        assert victim() is None
        assert builds == 2 and (store.hits, store.misses, store.bytes_read) == (1, 2, 32)
        store.begin_layer_access()
        raw = store.get_expert_raw(0, 1)
        assert store.get_expert_raw(0, 1) is raw
        store.begin_layer_access()
        store.get_expert_raw(0, 0)
        assert raw["gu"]["codes"].tolist() == second.tolist() == list(range(16, 32))
        assert store.stats()["evictions"] == 3 and store.cur_bytes == 16
        store.reset_stats()
        assert store.bytes_read == store.hits == store.misses == 0
        store.clear_cache()
        assert store.cur_bytes == 0
    finally:
        store.close()
    monkeypatch.setenv("LAMQ_QWEN4_COLD_CACHE_MB", "2")
    assert ColdExpertBlobStore(tmp_path, [], 4096).max_cache_bytes == 2 * 1024**2
    monkeypatch.setenv("LAMQ_SPLIT_CACHE_MB", "0")
    assert ColdExpertBlobStore(tmp_path, [], 4096).max_cache_bytes == 0


@pytest.fixture(scope="module")
def qwen_dirs(tmp_path_factory):
    pytest.importorskip("torch")
    from test_qwen4_runtime import _make_mini_qwen4_fixture

    root = tmp_path_factory.mktemp("qwen")
    packed, split, _ = _make_mini_qwen4_fixture(root)
    return (
        split,
        repack_qwen4_to_unified_lru_split(packed, root / "packed-lru", cold_cache_mb=1),
        repack_qwen4_to_unified_lru_split(split, root / "split-lru", cold_cache_mb=1),
    )


def test_qwen_unrotated_experts_and_layer_tables(tmp_path):
    torch = pytest.importorskip("torch")
    from test_qwen4_runtime import _make_mini_qwen4_fixture

    from runtime_cuda.qwen4 import Qwen4CUDAModel

    whole, split, _ = _make_mini_qwen4_fixture(tmp_path, v4_layout=True)
    tokens = torch.tensor([[10, 42, 7]])
    for src in (whole, split):
        dst = repack_qwen4_to_unified_lru_split(src, tmp_path / (src.name + "-lru"))
        before = json.loads((src / "layer_00_meta.json").read_text())["experts"]
        after = json.loads((dst / "layer_00_meta.json").read_text())["experts"]
        for side in ("gu", "dn"):
            for fmt, info in before[side + "_formats"].items():
                assert after[side + "_formats"][fmt] == {**info, "count": 0}
        assert all(part["name"] != "s_out_bits" for e in after["cold_index"].values() for part in e["parts"])
        original = Qwen4CUDAModel(src, device="cpu")
        try:
            expected = original.forward(tokens)
        finally:
            original.close()
        converted = Qwen4CUDAModel(dst, device="cpu")
        try:
            cache = converted.make_cache()
            cache.automaton_routes = {}
            torch.testing.assert_close(converted.forward(tokens, cache=cache), expected, atol=0, rtol=0)
            assert set(cache.automaton_routes) == set(range(len(converted.layers)))
            assert all(ids.numel() == converted.config.num_experts_per_tok for ids in cache.automaton_routes.values())
            if src == split:
                converted.set_router_mode("balanced")
        finally:
            converted.close()


def test_legacy_split_budget_and_dense_bfloat16(qwen_dirs, tmp_path):
    import torch
    from safetensors.torch import load_file, save_file

    # Stage 5/6 split manifests omit num_layers. Only the config has it.
    src = shutil.copytree(qwen_dirs[0], tmp_path / "legacy")
    doc = json.loads((src / "manifest.json").read_text())
    del doc["num_layers"]
    doc["default_cold_cache_bytes"] = 8192
    (src / "manifest.json").write_text(json.dumps(doc))
    shard = "layer_00_packed.safetensors"
    sentinel = torch.tensor([1.625, -0.125, 3.125], dtype=torch.bfloat16)
    save_file({**load_file(src / shard), "lin.aux.dense": sentinel}, src / shard)
    dst = repack_qwen4_to_unified_lru_split(src, tmp_path / "converted", page_bytes=16384)
    manifest = json.loads((dst / "manifest.json").read_text())
    assert manifest["num_layers"] == 4
    assert manifest["router_modes"] == doc["router_modes"]
    assert torch.equal(load_file(dst / shard)["lin.aux.dense"].view(torch.int16), sentinel.view(torch.int16))
    moved = 0
    for meta in dst.glob("layer_*_meta.json"):
        index = json.loads(meta.read_text())["experts"]["cold_index"]
        assert all(x["offset"] % 16384 == 0 for x in index.values())
        moved += sum(index[str(e)]["nbytes"] for e in range(4))
    assert manifest["default_cold_cache_bytes"] == 8192 + moved
    assert ColdExpertBlobStore.from_manifest(dst, [], manifest, 0).max_cache_bytes == 0


def test_legacy_cache_budget_change(qwen_dirs):
    src = qwen_dirs[0]
    meta = json.loads((src / "layer_00_meta.json").read_text())
    size = meta["experts"]["cold_index"]["4"]["nbytes"]
    store = ColdExpertBlobStore.from_manifest(src, [meta], {}, 0)
    try:
        for _ in range(2):
            store.get_expert_raw(0, 4)
        assert store.cur_bytes == 0 and store.misses == 2
        store.max_cache_bytes = size
        entry = store.get_expert_raw(0, 4)
        assert store.get_expert_raw(0, 4) is entry
        assert store.cur_bytes == size and store.misses == 3 and store.hits == 1
        store.max_cache_bytes = 0
        assert store.cur_bytes == 0
    finally:
        store.close()


def test_qwen_decoder_observes_cached_experts(qwen_dirs):
    from dataclasses import replace
    from types import SimpleNamespace

    from runtime_cuda.qwen4 import Qwen4CUDAModel, stream_qwen4_cuda
    from runtime_mlx.decode_automata import resolve_automaton_profile

    profile = resolve_automaton_profile("auto", model_family="qwen4")
    profile = replace(profile, loop_detector=replace(profile.loop_detector, router_tap_stride=1))
    pieces = [chr(i) for i in range(256)]
    pieces[128:131] = ["<think>", "</think>", "<|im_end|>"]
    tokenizer = SimpleNamespace(vocab={piece: i for i, piece in enumerate(pieces)}, eos_token_id=130)
    model = Qwen4CUDAModel(qwen_dirs[2], device="cpu")

    def decode():
        stats = {}
        chunks = stream_qwen4_cuda(
            model, [129, 32, 65], tokenizer=tokenizer, automaton_profile=profile,
            prefill_chunk=2, max_tokens=3, eos_ids={130}, stats_out=stats,
        )
        tokens = [token for chunk in chunks for token in chunk]
        assert stats["automaton"]["router_drift"]["taps"] > 0
        return tokens, model.cold_store.misses

    try:
        first = decode()
        assert decode() == first
    finally:
        model.close()


def test_pin_resident_sibling_before_first_miss(qwen_dirs):
    directory = qwen_dirs[2]
    meta = json.loads((directory / "layer_00_meta.json").read_text())
    index = meta["experts"]["cold_index"]
    store = ColdExpertBlobStore(directory, [meta], sum(index[str(i)]["nbytes"] for i in (0, 1)))
    try:

        def build(raw):
            return object()

        store.begin_layer_access()
        first = store.get_expert_device(0, 0, build)
        store.get_expert_device(0, 1, build)
        store.begin_layer_access(0, [2, 0])
        store.get_expert_device(0, 2, build)
        assert store.get_expert_device(0, 0, build) is first
        assert store.hits == 1 and store.misses == 3
    finally:
        store.close()


def test_qwen_repacking_and_clustered_reads(qwen_dirs):
    original, packed, unified = qwen_dirs
    from safetensors.numpy import load_file

    def metas(path):
        return [json.loads(x.read_text()) for x in sorted(path.glob("layer_*_meta.json"))]

    for path in (packed, unified):
        doc = json.loads((path / "manifest.json").read_text())
        assert doc["unified_lru"] and doc["hot_k"] == 0 and doc["default_cold_cache_bytes"] == 1024**2
        for li, meta in enumerate(metas(path)):
            exp = meta["experts"]
            assert exp["hot_count"] == 0 and exp["cold_count"] == len(exp["cold_index"]) == 8
            assert all(e["offset"] % 4096 == 0 for e in exp["cold_index"].values())
            shard = load_file(path / f"layer_{li:02d}_packed.safetensors")
            assert all((shard[f"exp.{side}.hot_slot"] == -1).all() for side in ("gu", "dn"))
            assert (packed / exp["cold_file"]).read_bytes() == (unified / exp["cold_file"]).read_bytes()

    # Equal routed-weight budgets: the static split spends part of it on 0..3.
    old, new = metas(original), metas(unified)
    moved = sum(m["experts"]["cold_index"][str(e)]["nbytes"] for m in new for e in range(4))
    baseline = ColdExpertBlobStore(original, old, max_cache_bytes=8192)
    pool = ColdExpertBlobStore(unified, new, max_cache_bytes=8192 + moved)
    try:
        for _ in range(2):
            for layer in range(len(new)):
                baseline.begin_layer_access()
                pool.begin_layer_access()
                for e in (4, 5):
                    reference = baseline.get_expert_raw(layer, e)
                    actual = pool.get_expert_raw(layer, e)
                    for side in ("gu", "dn"):
                        for name, value in reference[side].items():
                            np.testing.assert_array_equal(value, actual[side][name])
        assert 0 < pool.bytes_read < baseline.bytes_read
        assert pool.misses == 2 * len(new)
    finally:
        baseline.close()
        pool.close()


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_qwen_exact_logits_and_warm_device_hits(qwen_dirs, backend):
    if backend == "mlx":
        mx = pytest.importorskip("mlx.core")
        from runtime_mlx.qwen4 import Qwen4MLXModel as Model

        def logits(model, ids, cache):
            return np.array(model(mx.array([ids]), cache=cache), dtype=np.float32)

        kwargs, tensor = {}, mx.array
    else:
        import torch

        from runtime_cuda.qwen4 import Qwen4CUDAModel as Model

        def logits(model, ids, cache):
            return model.forward(torch.tensor([ids]), cache=cache).float().numpy()

        kwargs, tensor = {"device": "cpu"}, torch.Tensor

    expected = []
    for i, path in enumerate(qwen_dirs):
        model = Model(path, **kwargs)
        try:
            if i:
                assert model.cold_store.max_cache_bytes == 1024**2
                assert all(not layer.mlp.gu_slabs and not layer.mlp.dn_slabs for layer in model.layers)
            for run in range(2):
                cache = model.make_cache(1) if backend == "torch" else model.make_cache()
                outputs = [logits(model, tokens, cache) for tokens in ([10, 42, 7, 2, 19, 88], [101], [5])]
                if not i and not run:
                    expected = outputs
                for actual, reference in zip(outputs, expected, strict=True):
                    assert np.max(np.abs(actual - reference)) == 0.0
                if not run:
                    misses = model.cold_store.misses
                    payloads = model.cold_store.pool.snapshot()
                    kind = tensor if i else np.ndarray
                    assert misses > 0 and payloads
                    assert all(isinstance(p["gu"]["codes"], kind) for p in payloads.values())
                    used = sum(v.nbytes for p in payloads.values() for side in ("gu", "dn") for v in p[side].values())
                    assert model.cold_store.cur_bytes == used
                    if i:
                        assert used > model.cold_store.bytes_read  # Expanded rotation signs occupy device memory.
                else:
                    assert model.cold_store.misses == misses
                    assert all(payloads[k] is v for k, v in model.cold_store.pool.snapshot().items())
        finally:
            model.close()


def _inkling_split(src, version):
    """Turn the six-layer integration fixture into a mixed split independently of the converter."""
    from safetensors.numpy import save_file

    from runtime_mlx.inkling.format_metadata import ID_TO_FMT
    from runtime_mlx.test_inkling import build_mini_packed_dir

    build_mini_packed_dir(src)
    rng = np.random.default_rng(140)
    emb = rng.integers(-80, 80, (512, 256), dtype=np.int8)
    (src / "embed_int8.bin").write_bytes(emb.tobytes() + np.full(512, 0.01, dtype="<f2").tobytes())
    doc = {
        "format": f"inkling2-split-v{version}",
        "page": 16384,
        "cache_bytes": 160000,
        "embed": {"file": "embed_int8.bin", "rows": 512, "dim": 256, "scales_offset": emb.nbytes},
        "kept_experts": 24,
        "cold_experts": 24,
        "kept_bytes": 0,
        "cold_bytes": 0,
        "layers": [],
    }
    if version == 2:
        doc["dual_routers"] = {"he_file": "steering.safetensors", "effort0_file": "routers_effort0.safetensors"}
        (src / "routers_effort0.safetensors").write_bytes((src / "steering.safetensors").read_bytes())
        (src / "l18_memory_flash.bin").write_bytes(b"sidecar")
        save_file({"scale": np.ones(1, dtype=np.float32)}, src / "l18_memory_ram.safetensors")
    expected = {}
    for li in range(6):
        stem = f"layer_{li:02d}"
        shard = src / (stem + "_packed.npz")
        with np.load(shard) as f:
            arrays = dict(f)
        fixed = {k: v for k, v in arrays.items() if k.startswith("lin_") or k.endswith("_signs_in")}
        layer = {"cold_file": f"{stem}_cold.bin", "kept": [0, 2, 4, 6], "experts": []}
        with (src / layer["cold_file"]).open("wb") as cold:
            for eid in range(8):
                kept = eid in layer["kept"]
                entry = {"kept": kept}
                record = bytearray()
                for side in ("gu", "dn"):
                    fid, loc = map(int, arrays[side + "_map"][eid])
                    prefix = f"{side}_{ID_TO_FMT[fid]}_"
                    entry[side] = {"fid": fid}
                    for part in ("codes", "scales"):
                        name = prefix + part
                        row = arrays[name][loc]
                        record.extend(row.tobytes())
                        if kept:
                            fixed[name] = row[None]
                            entry[side]["loc"] = 0
                        else:
                            entry[side][part] = row.nbytes
                expected[li, eid] = bytes(record)
                if kept:
                    doc["kept_bytes"] += len(record)
                else:
                    cold.write(bytes(-cold.tell() % doc["page"]))
                    entry.update(off=cold.tell(), len=len(record))
                    cold.write(record)
                    doc["cold_bytes"] += len(record)
                layer["experts"].append(entry)
        doc["layers"].append(layer)
        if version == 2:
            shard.unlink()
            save_file(fixed, shard.with_suffix(".safetensors"))
        else:
            np.savez(shard, **fixed)
    (src / "split.json").write_text(json.dumps(doc))
    return doc, expected


@pytest.mark.parametrize("version", [1, 2])
def test_inkling_split_exact_logits_and_clustered_reads(tmp_path, version):
    pytest.importorskip("mlx.core")
    from runtime_mlx.inkling.model import Inkling2LoopPackedMLX
    from runtime_mlx.inkling.split import repack_inkling_to_unified_lru_split

    src = tmp_path / "static"
    src.mkdir()
    old, expected = _inkling_split(src, version)
    dst = repack_inkling_to_unified_lru_split(src, tmp_path / "unified")
    doc = json.loads((dst / "split.json").read_text())
    assert doc["hot_k"] == doc["kept_bytes"] == doc["kept_experts"] == 0 and doc["unified_lru"]
    assert doc["cache_bytes"] == old["cache_bytes"] + old["kept_bytes"]
    assert doc["cold_bytes"] == sum(map(len, expected.values()))
    assert doc["cold_experts"] == len(expected)
    assert doc.get("dual_routers") == old.get("dual_routers")
    for asset in src.iterdir():
        if asset.name != "split.json" and not asset.name.startswith("layer_"):
            assert (dst / asset.name).read_bytes() == asset.read_bytes()
    for li, layer in enumerate(doc["layers"]):
        assert not layer["kept"]
        with (dst / layer["cold_file"]).open("rb") as f:
            for eid, entry in enumerate(layer["experts"]):
                assert not entry["kept"] and entry["off"] % doc["page"] == 0
                f.seek(entry["off"])
                assert f.read(entry["len"]) == expected[li, eid]

    original, unified = (Inkling2LoopPackedMLX(path) for path in (src, dst))
    try:
        for _ in range(2):
            caches = [m.make_cache() for m in (original, unified)]
            for ids in ([5, 19, 42, 128, 301, 7, 255], [12], [400], [88]):
                ref, actual = [
                    np.array(model.forward_all_logits(ids, cache=cache)[0], dtype=np.float32)
                    for model, cache in zip((original, unified), caches, strict=True)
                ]
                assert np.isfinite(actual).all() and np.any(actual != 0)
                assert np.max(np.abs(actual - ref)) == 0.0
        assert original.split.stats["kept"] > 0 and unified.split.stats["kept"] == 0
        for store in (original.split, unified.split):
            store.clear_cache()
            store.reset_stats()
            for _ in range(2):
                for layer in range(6):
                    for eid in (1, 3):
                        store.fetch(layer, eid, pinned={1, 3})
            assert store.cache_bytes <= store.cache_peak_bytes <= store.cache_limit
        before, after = (m.split.stats["bytes_read"] for m in (original, unified))
        assert 0 < after < before
        assert unified.split.stats["reads"] == 12
    finally:
        for model in (original, unified):
            model.split.close()
            model.embed.close()


def test_inkling_nvfp4_outer_scales_and_byte_limit(tmp_path):
    pytest.importorskip("mlx.core")
    from runtime_mlx.inkling.split import (
        SplitStore,
        repack_inkling_to_unified_lru_split,
    )

    src = tmp_path / "static"
    src.mkdir()
    filename = "layer_00_cold.bin"
    (src / filename).touch()
    slab = {"gu_signs_in": np.ones(8, dtype=np.int8)}
    for side, scale in (("gu", 0.125), ("dn", 0.75)):
        slab[side + "_nvfp4_codes"] = np.arange(16, dtype=np.uint8)[None]
        slab[side + "_nvfp4_scales"] = np.arange(4, dtype=np.uint8)[None]
        slab[side + "_nvfp4_outer"] = np.array([scale], dtype=np.float32)
    np.savez(src / "layer_00_packed.npz", **slab)
    side = {"fid": 7, "loc": 0}
    doc = {
        "format": "inkling2-split-v2",
        "cache_bytes": 0,
        "page": 4096,
        "sha256": {filename: hashlib.sha256(b"").hexdigest()},
        "layers": [{"cold_file": filename, "experts": [{"kept": True, "gu": side, "dn": side}]}],
    }
    (src / "split.json").write_text(json.dumps(doc))
    dst = repack_inkling_to_unified_lru_split(src, tmp_path / "unified", cache_bytes=48)
    store = SplitStore(dst)
    try:
        entry = store.get_expert(0, 0)
        assert entry is store.get_expert(0, 0)
        assert entry.gu.outer.item() == 0.125 and entry.dn.outer.item() == 0.75
        assert store.cache_bytes == store.cache_limit == 48
        assert store.stats["bytes_read"] == 40
        assert store.manifest["sha256"][filename] == hashlib.sha256((dst / filename).read_bytes()).hexdigest()
    finally:
        store.close()


@pytest.mark.parametrize("device", [True, False])
def test_scheduled_reads_share_the_cache(tmp_path, device):
    """cached_expert / read_expert / insert_expert behave like get_expert_device, with the read on another thread."""
    from concurrent.futures import ThreadPoolExecutor

    (tmp_path / "experts.bin").write_bytes(bytes(range(48)))
    parts = [{"side": "gu", "name": "codes", "dtype": "uint8", "shape": [16], "nbytes": 16}]
    index = {
        str(e): {"parts": parts, "gu_fmt": "lm4", "dn_fmt": "lm4", "nbytes": 16, "offset": 16 * e}
        for e in range(3)
    }
    layers = [{"experts": {"cold_file": "experts.bin", "cold_index": index}}]
    store = ColdExpertBlobStore(tmp_path, layers, 32, cache_device=device)
    builds = 0

    def builder(raw):
        nonlocal builds
        builds += 1
        return {"gu": {"codes": np.array(raw["gu"]["codes"])}, "dn": {}}

    try:
        store.begin_layer_access()
        assert store.cached_expert(0, 1, builder) is None
        with ThreadPoolExecutor(2) as pool:
            parsed = pool.submit(store.read_expert, 0, 1).result()
        built = store.insert_expert(0, 1, parsed, builder)
        assert built["gu"]["codes"].tolist() == list(range(16, 32))
        assert store.bytes_read == 16 and store.misses == 1
        hit = store.cached_expert(0, 1, builder)
        if device:
            assert hit is built and builds == 1
        else:
            assert hit["gu"]["codes"].tolist() == list(range(16, 32)) and builds == 2
        assert store.hits == 1
        assert store.get_expert_device(0, 1, builder)["gu"]["codes"].tolist() == list(range(16, 32))
        assert store.bytes_read == 16  # served from the cache filled by insert_expert
    finally:
        store.close()
