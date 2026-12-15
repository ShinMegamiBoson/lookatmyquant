"""Split expert placement, cache isolation and fused routing on the miniature Qwen4 pack."""
from contextlib import nullcontext
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch

from runtime_cuda.qwen4 import model, resident
from runtime_cuda.qwen4.codec import ID_TO_FMT, repack_qwen4_to_unified_lru_split
from tests.test_qwen4_runtime import _make_mini_qwen4_fixture


@pytest.fixture(scope="module")
def packs(tmp_path_factory):
    root = tmp_path_factory.mktemp("qwen4_resident")
    whole, split, _ = _make_mini_qwen4_fixture(root, periodic=True, expert_formats=("rtr3", "rtr2p5"))
    return split, repack_qwen4_to_unified_lru_split(whole, root / "unified")


@pytest.fixture(autouse=True)
def defaults(monkeypatch):
    for key in ("LAMQ_QWEN4_COLD_EXPERTS", "LAMQ_QWEN4_PINNED_EXPERT_MB",
                "LAMQ_SPLIT_CACHE_MB", "LAMQ_QWEN4_COLD_CACHE_MB"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(params=[0, 1], ids=["hot-and-cold", "all-cold"])
def cpu(packs, request, monkeypatch):
    monkeypatch.setenv("LAMQ_QWEN4_COLD_EXPERTS", "resident")
    target = model.Qwen4CUDAModel(packs[request.param], device="cpu", cold_cache_mb=8)
    try:
        assert not target._graph_safe_experts
        assert target.cold_store.bytes_read == 0
        yield target
    finally:
        target.close()


def test_layer_read_owns_no_cache_entries(cpu):
    store = cpu.cold_store
    index = store.layer_index(0)
    data = store.read_layer(0, lambda records: {
        e: cpu.layers[0].mlp._build_cold_expert(raw) for e, raw in records.items()
    })
    assert set(data) == set(index)
    assert store.bytes_read == max(r["offset"] + r["nbytes"] for r in index.values())
    assert store.cur_bytes == store.hits == store.misses == 0
    store.read_layer(1, lambda records: None)  # reuse the borrowed scratch buffer
    for e, slab in data.items():
        expected = cpu.layers[0].mlp._build_cold_expert(store.get_expert_raw(0, e))
        for side in ("gu", "dn"):
            for key, tensor in slab[side].items():
                torch.testing.assert_close(tensor, expected[side][key])


class _Side:
    MAX_SLABS = 8

    def __init__(self, slabs, of, loc, m, n):
        self.slabs, self.of, self.loc = slabs, of, loc


@pytest.fixture
def placement(monkeypatch, cpu):
    # Run the real loader on CPU, replacing only the CUDA allocator queries and kernel constructor.
    monkeypatch.setitem(sys.modules, "runtime_cuda.inkling.gemv", SimpleNamespace(MoESideGEMV=_Side))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (4 << 30, 8 << 30))
    monkeypatch.setattr(resident, "_available_host_bytes", lambda: 4 << 30)
    monkeypatch.setattr(model, "_can_use_dense_stage", lambda fmt, n, device: fmt != "nvfp4r")
    return cpu


def test_resident_mapping_and_rotations(placement):
    store = placement.cold_store
    before = store.max_cache_bytes
    resident.load_resident(placement)
    used = 0
    for layer in placement.layers:
        mlp = layer.mlp
        assert mlp._fast_moe
        for e in range(mlp.E):
            cold = mlp.gu_slot[e] < 0
            if cold:
                saved = mlp._build_cold_expert(store.get_expert_raw(layer.layer_idx, e))
            for side in ("gu", "dn"):
                fmt = ID_TO_FMT[int(getattr(mlp, side + "_fmt")[e])]
                slot = 0 if cold else getattr(mlp, side + "_slot")[e]
                ref = saved[side] if cold else getattr(mlp, side + "_slabs")[fmt]
                parts = getattr(mlp, "_" + side + "_side").parts
                part, = [p for p in parts if p.of[e] >= 0]
                actual, codes, scales, table = part.slabs[part.of[e]]
                assert actual == fmt and table is getattr(mlp, side + "_luts")[fmt]
                torch.testing.assert_close(codes[part.loc[e]], ref["codes"][slot].view(torch.int32))
                torch.testing.assert_close(scales[part.loc[e]], ref["scales"][slot])
                if cold:
                    used += codes[0].nbytes + scales[0].nbytes
                torch.testing.assert_close(getattr(mlp, "_" + side + "_s_out_all")[e], ref["s_out"][slot])
                if side == "dn":
                    torch.testing.assert_close(mlp._dn_s_in_all[e], ref["s_in"][slot])
    assert store.max_cache_bytes == before - used


@pytest.mark.parametrize("failure", ["limit", "host", "gpu", "uva", "layout", "device", "allocation"])
def test_failures_leave_disk_path_intact(placement, monkeypatch, failure):
    store = placement.cold_store
    store.max_cache_bytes = 0
    if failure != "limit":
        monkeypatch.setenv("LAMQ_QWEN4_PINNED_EXPERT_MB", "16")
    if failure == "host":
        monkeypatch.setattr(resident, "_available_host_bytes", lambda: 0)
    elif failure == "gpu":
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1, 8 << 30))
    elif failure == "layout":
        monkeypatch.setattr(model, "_can_use_dense_stage", lambda *args: False)
    elif failure == "device":
        monkeypatch.setattr(placement.layers[-1].mlp, "router_w", torch.empty(0, device="meta"))
    probes = []
    monkeypatch.setattr(resident, "probe_cuda_uva", lambda device: probes.append(device) or failure != "uva")
    if failure == "allocation":
        def stack(self, arrays):
            if store.bytes_read > first:
                raise RuntimeError("pin allocation failed")
            return torch.from_numpy(np.stack(arrays))

        first = max(r["offset"] + r["nbytes"] for r in store.layer_index(0).values())
        monkeypatch.setattr(resident._PinnedArena, "stack", stack)
    resident.load_resident(placement)
    assert bool(probes) == (failure in ("uva", "allocation"))
    if failure == "allocation":
        assert store.bytes_read > first
    else:
        assert store.bytes_read == 0
    assert not any(layer.mlp._fast_moe for layer in placement.layers)
    assert store.max_cache_bytes == 0
    assert store.get_expert_raw(0, next(iter(store.layer_index(0))))["gu"]["codes"].size


def test_pinned_capacity_includes_padding_and_allocator_rounding():
    mib = 1 << 20
    assert list(resident._chunk_sizes([1, 256, 1])) == [1024]
    assert list(resident._chunk_sizes([200 * mib, 57 * mib, 300 * mib])) == [256 * mib, 64 * mib, 512 * mib]


@pytest.mark.skipif(not torch.cuda.is_available() or not model.HAS_TRITON, reason="needs CUDA and Triton")
@pytest.mark.parametrize("pinned", [False, True])
@torch.inference_mode()
def test_resident_graph_switch_and_no_disk_reads(packs, monkeypatch, pinned):
    device = torch.device("cuda", torch.cuda.device_count() - 1)
    if pinned and not resident.probe_cuda_uva(device):
        pytest.skip("mapped host memory unavailable")
    monkeypatch.setenv("LAMQ_QWEN4_COLD_EXPERTS", "resident")
    monkeypatch.setenv("LAMQ_QWEN4_PINNED_EXPERT_MB", "16" if pinned else "0")
    target = model.Qwen4CUDAModel(packs[0], device=device, cold_cache_mb=0 if pinned else 16)
    try:
        assert target._graph_safe_experts
        mlp = target.layers[0].mlp
        pointer = mlp.router_w.data_ptr()
        cold = mlp._gu_side.parts[-1].ptrs[0]
        assert cold.is_pinned() if pinned else cold.device == device
        # Exercise every hot and cold row before comparing graph and eager execution.
        indices = torch.arange(mlp.E, device=device).reshape(-1, 2)
        weights = torch.full_like(indices, 0.5, dtype=torch.bfloat16)
        x = torch.randn(len(indices), mlp.H, device=device, dtype=torch.bfloat16)
        fused = mlp._routed(x, indices, weights)
        monkeypatch.setattr(mlp, "_fast_moe", False)
        ref = mlp._routed(x, indices, weights)
        mlp._fast_moe = True
        torch.testing.assert_close(fused, ref, rtol=0.02, atol=0.01)
        target.cold_store.reset_stats()
        cache, eager = target.make_cache(), target.make_cache()
        for mode in ("stock", "sweetspot", "stock"):
            target.set_router_mode(mode)
            assert target.layers[0].mlp.router_w.data_ptr() == pointer
            ids = torch.tensor([[42]], device=device)
            expected = target.forward(ids, cache=eager, use_cuda_graph=False)
            actual = target.forward(ids, cache=cache)
            torch.testing.assert_close(actual, expected)
        assert cache._cg_map and not target.cold_store.bytes_read
    finally:
        target.close()


def test_pinned_arena_obeys_exact_plan(monkeypatch):
    monkeypatch.setattr(resident, "_CHUNK_BYTES", 1024)
    arrays = [np.arange(n, dtype=np.int32) for n in (300, 100, 200, 2)]
    chunks = list(resident._chunk_sizes(a.nbytes for a in arrays))
    allocations = []
    empty = torch.empty

    def allocate(size, *, device, dtype, pin_memory=False):
        if size:
            assert device == "cpu" and pin_memory
            allocations.append(size)
        return empty(size, dtype=dtype, device=device)

    monkeypatch.setattr(torch, "empty", allocate)
    arena = resident._PinnedArena(chunks)
    tensors = [arena.stack([a]) for a in arrays]
    assert allocations == chunks
    for tensor, array in zip(tensors, arrays):
        np.testing.assert_array_equal(tensor[0].numpy(), array)


def test_mixed_layer_plan_preflights_full_host_reservation(placement):
    store = placement.cold_store
    mlps = [layer.mlp for layer in placement.layers]
    first = sum(resident._slab_sizes(mlps[0], store.layer_index(0), 8))
    store.max_cache_bytes = first
    pinned, chunks, used = resident._plan(mlps, store, 4 << 30, 16 << 20, 8)
    assert used == first
    assert pinned == set(range(1, len(mlps)))
    with pytest.raises(ValueError, match="pinned bytes"):
        resident._plan(mlps, store, 4 << 30, sum(chunks) - 1, 8)
    assert store.bytes_read == 0
