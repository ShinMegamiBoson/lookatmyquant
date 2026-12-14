"""Periodic MoE routing, v0.6.0 numerical parity, and Triton's actual on-device cache."""

import random

import pytest
import torch

from runtime_cuda.format_metadata import (
    _CANONICAL_PERIODIC_SLABS,
    PERIODIC_RTR_KSEQ,
    rtr_wpr,
)


@pytest.fixture
def gemv():
    pytest.importorskip("triton")
    from runtime_cuda.inkling import gemv
    return gemv


@pytest.fixture
def cpu_gemv(gemv, monkeypatch):
    from runtime_cuda.inkling.tuning import Tuning
    monkeypatch.setattr(gemv, "tuning_for", lambda device: Tuning())
    return gemv


def _slabs(formats, m, n, gen):
    slabs = []
    for fmt in formats:
        words = n * int(fmt[2:]) // 32 if fmt.startswith("lm") else rtr_wpr(n, fmt)
        codes = torch.randint(-(2**31), 2**31, (2, m, words), dtype=torch.int32, device=gen.device, generator=gen)
        scales = torch.rand((2, m), dtype=torch.float16, device=gen.device, generator=gen)
        entries = 1 << int(fmt[2:]) if fmt.startswith("lm") else 4096
        lut = torch.randn(entries, device=gen.device, generator=gen)
        slabs.append((fmt, codes, scales, lut))
    return slabs


def _legacy_side(gemv, monkeypatch, *args, **kwargs):
    # Exercise the original dense 0..NSLAB-1 slot assignment with the production kernel.
    with monkeypatch.context() as legacy:
        legacy.setattr(gemv, "_CANONICAL_PERIODIC_SLABS", ())
        return gemv.MoESideGEMV(*args, **kwargs)


@pytest.mark.parametrize("formats", [("rtr4", "rtr5"), ("rtr1", "rtr3"), ("lm6", "rtr2"), ("rtr4", "rtr4")])
def test_noncanonical_and_duplicate_slabs_keep_packed_order(cpu_gemv, formats):
    slabs = _slabs(formats, 3, 128, torch.Generator().manual_seed(1))
    old = torch.tensor([1, 0, 1], dtype=torch.int32)
    side = cpu_gemv.MoESideGEMV(slabs, old, torch.tensor([1, 1, 0]), 3, 128)
    assert side.nslab == len(slabs)
    assert torch.equal(side.slab_of, old)
    for i, (_, codes, scales, lut) in enumerate(slabs):
        assert all(got is want for got, want in zip(side.ptrs[3*i:3*i+3], (codes, scales, lut)))


def test_only_present_formats_need_word_aligned_rows(cpu_gemv):
    slabs = _slabs(("rtr4",), 3, 8, torch.Generator().manual_seed(2))
    side = cpu_gemv.MoESideGEMV(slabs, torch.tensor([0, 8, -1, 10]), torch.zeros(4), 3, 8)
    assert side.nslab == 8
    assert side.slab_of.tolist() == [7, 8, -1, 10]
    with pytest.raises(ValueError):
        cpu_gemv.MoESideGEMV([("rtr2p25", *slabs[0][1:])], torch.tensor([0]), torch.tensor([0]), 3, 8)


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA or HIP GPU")


@requires_cuda
def test_40_periodic_layers_share_one_compiled_kernel_bitwise(gemv, monkeypatch):
    m, n = 19, 256
    rng = random.Random(61)
    gen = torch.Generator(device="cuda").manual_seed(61)
    # One full layer and 39 distinct proper subsets, each in shuffled packing order.
    legacy_formats = _CANONICAL_PERIODIC_SLABS[::-1]
    all_formats = (1 << len(legacy_formats)) - 1
    masks = [all_formats, *rng.sample(range(1, all_formats), 39)]
    compiled = []
    run = gemv._moe_gemv_kernel.run

    def record_launch(*args, **kwargs):
        kernel = run(*args, **kwargs)
        compiled.append(kernel)
        return kernel

    monkeypatch.setattr(gemv._moe_gemv_kernel, "run", record_launch)
    consts = None
    for mask in masks:
        # A fixed reverse-order v0.6.0 packing covers every routed slab with ONE old
        # specialization. Extra reference slabs are never routed. Each layer has fresh LUTs.
        legacy_slabs = _slabs(legacy_formats, m, n, gen)
        selected = [s for i, s in enumerate(legacy_slabs) if mask & (1 << i)]
        rng.shuffle(selected)
        expert_slots = list(range(len(selected))) * 2
        local_rows = [0] * len(selected) + [1] * len(selected)
        legacy_slots = [legacy_formats.index(selected[j][0]) for j in expert_slots]
        slots = torch.tensor(expert_slots, dtype=torch.int32, device="cuda")
        loc = torch.tensor(local_rows, dtype=torch.int32, device="cuda")
        legacy = _legacy_side(gemv, monkeypatch, legacy_slabs, slots.new_tensor(legacy_slots), loc, m, n)
        side = gemv.MoESideGEMV(selected, slots, loc, m, n)
        assert side.nslab == 8
        assert tuple(side.consts[f"KSEQ{i}"] for i in range(8)) == tuple(
            PERIODIC_RTR_KSEQ[fmt] for fmt in _CANONICAL_PERIODIC_SLABS
        )
        if consts is None:
            consts = side.consts
        assert side.consts == consts

        eids = torch.randperm(len(expert_slots), dtype=torch.int32, device="cuda", generator=gen)
        x = torch.randn((len(selected), n), device="cuda", generator=gen)
        expected = legacy(x, eids, x_div=2)
        actual = side(x, eids, x_div=2)
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32)), mask
        assert compiled[-2] is compiled[0]  # legacy
        assert compiled[-1] is compiled[1]  # canonical

    assert len(compiled) == 2 * len(masks)
    assert compiled[0].hash != compiled[1].hash
    assert compiled[1].asm["cubin" if "cubin" in compiled[1].asm else "hsaco"]


@requires_cuda
def test_fallback_matches_each_packed_slab_bitwise(gemv):
    m, n = 19, 256
    gen = torch.Generator(device="cuda").manual_seed(74)
    slabs = _slabs(("rtr4", "rtr1", "rtr5", "lm6", "rtr4"), m, n, gen)
    slots = torch.arange(len(slabs), dtype=torch.int32, device="cuda")
    loc = slots % 2
    side = gemv.MoESideGEMV(slabs, slots, loc, m, n)
    assert side.nslab == len(slabs)
    x = torch.randn((1, n), device="cuda", generator=gen)
    actual = side(x, slots, x_div=len(slabs))
    for i, (fmt, codes, scales, lut) in enumerate(slabs):
        expected = gemv.packed_gemv(x, codes, scales, fmt, m, n, lut, expert_ids=loc[i:i+1].clone(),
                                    BLOCK_M=side.BLOCK_M, BLOCK_C=side.BLOCK_C,
                                    num_warps=side.num_warps, num_stages=side.num_stages)
        assert torch.equal(actual[i].view(torch.int32), expected[0].view(torch.int32)), (i, fmt)


@requires_cuda
@pytest.mark.parametrize("formats,nv_slots", [
    (("rtr2p75", "rtr2", "rtr4", "rtr3"), [4, 8]),
    (("rtr2p75", "rtr2", "rtr4", "rtr3", "rtr1p5"), [8]),
])
def test_nv_sentinels_and_real_fifth_trellis_slab_match_legacy(gemv, monkeypatch, formats, nv_slots):
    m, n = 19, 256
    gen = torch.Generator(device="cuda").manual_seed(72)
    slabs = _slabs(formats, m, n, gen)
    nv = (torch.randint(256, (2, m, n // 2), dtype=torch.uint8, device="cuda", generator=gen),
          torch.randint(256, (2, m, n // 16), dtype=torch.uint8, device="cuda", generator=gen),
          torch.tensor([0.3, 0.7], device="cuda"))
    old = torch.tensor([*range(len(slabs)), *nv_slots], dtype=torch.int32, device="cuda")
    loc = torch.arange(len(old), device="cuda") % 2
    side = gemv.MoESideGEMV(slabs, old, loc, m, n, nvfp4=nv)
    assert side.nslab == 8
    assert side.slab_of.tolist() == [_CANONICAL_PERIODIC_SLABS.index(f) for f in formats] + [8] * len(nv_slots)
    legacy = _legacy_side(gemv, monkeypatch, slabs, old, loc, m, n, nvfp4=nv)
    eids = torch.arange(len(old), dtype=torch.int32, device="cuda")
    x, raw = torch.randn((2, len(old), n), device="cuda", generator=gen)
    expected = legacy(x, eids, x_div=1, x_raw=raw)
    actual = side(x, eids, x_div=1, x_raw=raw)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
