"""How a card's tuning is resolved: own table, nearest same-architecture table, cross-architecture guess, rules."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime_cuda.inkling import tuning as TU  # noqa: E402


def card(name, cc, sms):
    return TU.GpuInfo(name, cc, sms, 0, 0, 0, TU.L1_PER_SM_KB[cc] * 1024, 0.0)


def table(info, moe, nsplit=32, multitable=None, curve=None):
    e = {"gpu": {"key": info.key, "cc": list(info.cc), "sms": info.sms, "l1_per_sm": info.l1_per_sm},
         "params": {"gemv": {"moe": moe}, "multitable": multitable or {"rtr1": 2, "rtr2": 2}, "attn_nsplit": nsplit, "attn_block_k": 16},
         "measured": "test"}
    if curve:
        e["detail"] = {"lookup_curve_kb_gps": curve}
    return e


A4500 = card("NVIDIA RTX A4500", (8, 6), 56)
L4 = card("NVIDIA L4", (8, 9), 58)
R4090 = card("NVIDIA GeForce RTX 4090", (8, 9), 128)
CURVE_128 = [[8, 330], [16, 300], [32, 310], [64, 305], [96, 305], [128, 110], [256, 58]]
TABLES = [table(A4500, [32, 16, 2, 1], curve=CURVE_128), table(L4, [16, 32, 2, 2], nsplit=32), table(R4090, [16, 16, 2, 1], nsplit=64)]


def test_own_table_wins():
    t = TU.resolve(L4, TABLES)
    assert t.source.startswith("measured") and t.gemv_cfg("moe") == (16, 32, 2, 2)


def test_nearest_same_architecture_by_sm_count():
    t = TU.resolve(card("NVIDIA GeForce RTX 4080", (8, 9), 76), TABLES)
    assert "nvidia-l4" in t.source and t.gemv_cfg("moe") == (16, 32, 2, 2)  # 76 is nearer 58 than 128
    t = TU.resolve(card("NVIDIA L40S", (8, 9), 142), TABLES)
    assert "rtx-4090" in t.source and t.attn_nsplit == 64  # 142 vs 128 SMs: same power of two


def test_attention_split_rescaled_by_sm_count():
    t = TU.resolve(card("NVIDIA GeForce RTX 3060", (8, 6), 28), TABLES)
    assert t.attn_nsplit == 16  # A4500's 32 at 56 SMs, halved


def test_cross_architecture_uses_rules_for_tables():
    t = TU.resolve(card("NVIDIA H100 80GB HBM3", (9, 0), 132), TABLES)
    assert t.source.startswith("cross-architecture") and "rtx-4090" in t.source
    assert t.multitable == {"rtr1": 2, "rtr2": 2, "rtr3": 2}  # 128 KB table <= 0.75 x 256 KB


def test_l1_fraction_from_curve_and_rules():
    frac, _ = TU.l1_fit_fraction(TABLES)
    assert frac == 0.75  # fast through 96 KB of a 128 KB L1
    assert TU.rule_based(card("NVIDIA A100-SXM4-80GB", (8, 0), 108), TABLES).multitable == {"rtr1": 2, "rtr2": 2, "rtr3": 2}
    assert TU.rule_based(card("x", (8, 6), 56), TABLES).multitable == {"rtr1": 2, "rtr2": 2}
    assert TU.rule_based(card("x", (8, 6), 56), []).multitable == {"rtr1": 2, "rtr2": 2}  # no curves: half the L1


def test_no_tables_is_rules():
    t = TU.resolve(A4500, [])
    assert t.source.startswith("rules") and t.gemv_cfg("moe") == tuple(TU.DEFAULT_GEMV["moe"])


def amd_card():
    return TU.GpuInfo("AMD Radeon RX 9060 XT", (12, 0), 16, 0, 131072, 65536, 131072, 0.0, vendor="amd", arch="gfx1200")


def device_props(**kw):
    from types import SimpleNamespace

    return SimpleNamespace(major=12, minor=0, L2_cache_size=4 << 20, memory_clock_rate=1_000_000, memory_bus_width=128,
                           shared_memory_per_multiprocessor=131072, shared_memory_per_block=65536, **kw)


def test_hip_gpu_info(monkeypatch):
    # HIP device properties have no shared_memory_per_block_optin.
    p = device_props(name="AMD Radeon RX 9060 XT", multi_processor_count=16, gcnArchName="gfx1200:sramecc-:xnack-")
    monkeypatch.setattr("runtime_cuda._backend.IS_HIP", True)
    monkeypatch.setattr(TU.torch.cuda, "get_device_properties", lambda device: p)
    info = TU.gpu_info(0)
    assert (info.vendor, info.arch, info.sms) == ("amd", "gfx1200", 16)
    assert info.smem_per_block_optin == 65536 and info.l1_per_sm == 131072
    assert info.key == "amd-radeon-rx-9060-xt_gfx1200_16cu"
    assert info.mem_gbs == 256.0  # 16 transfers x 1 GHz x 16 bytes


def test_hip_never_uses_an_nvidia_table():
    r5080 = card("NVIDIA GeForce RTX 5080", (12, 0), 84)  # gfx1200 also reports (12, 0)
    t = TU.resolve(amd_card(), [*TABLES, table(r5080, [16, 16, 2, 1])])
    assert t.source.startswith("rules") and "5080" not in t.source
    assert t.gemv_cfg("moe") == tuple(TU.DEFAULT_GEMV["moe"])


def test_amd_table_serves_only_amd():
    amd = table(amd_card(), [32, 8, 2, 1], curve=[[8, 100], [16, 100], [32, 10], [64, 10]])
    amd["gpu"].update(vendor="amd", arch="gfx1200")
    tables = [amd, *TABLES]
    t = TU.resolve(amd_card(), tables)
    assert t.source.startswith("measured") and t.gemv_cfg("moe") == (32, 8, 2, 1)
    for info in (A4500, L4, R4090, card("NVIDIA GeForce RTX 4080", (8, 9), 76), card("NVIDIA H100 80GB HBM3", (9, 0), 132),
                 card("NVIDIA GeForce RTX 5080", (12, 0), 84)):
        assert TU.resolve(info, tables) == TU.resolve(info, TABLES)
        assert TU.rule_based(info, tables) == TU.rule_based(info, TABLES)


def test_committed_amd_table_is_chosen_for_this_card():
    def reject(constant):
        raise ValueError(f"{constant} in the table")

    info = amd_card()
    entry = json.loads((TU.TABLE_DIR / f"{info.key}.json").read_text(), parse_constant=reject)
    gpu, prm = entry["gpu"], entry["params"]
    assert (gpu["key"], gpu["vendor"], gpu["sms"], gpu["l1_per_sm"]) == (info.key, "amd", info.sms, info.l1_per_sm)
    t = TU.resolve(info)  # the real table directory
    assert t.source.startswith(f"measured on this card ({info.key}") and "two-weight tables by the L1 rule" not in t.source
    assert all(t.gemv_cfg(kind) == tuple(cfg) for kind, cfg in prm["gemv"].items())
    assert (t.multitable, t.attn_nsplit, t.attn_block_k, t.prefill) == (
        prm["multitable"], prm["attn_nsplit"], prm["attn_block_k"], prm["prefill"])
    others = [e for e in TU._load_tables() if e["gpu"]["key"] != info.key]
    for nvidia in (A4500, L4, R4090, card("NVIDIA GeForce RTX 5080", (12, 0), 84)):
        assert TU.resolve(nvidia) == TU.resolve(nvidia, others)


def test_nvidia_gpu_info_is_unchanged(monkeypatch):
    p = device_props(name="NVIDIA GeForce RTX 5080", multi_processor_count=84, shared_memory_per_block_optin=100000)
    monkeypatch.setattr("runtime_cuda._backend.IS_HIP", False)
    monkeypatch.setattr(TU.torch.cuda, "get_device_properties", lambda device: p)
    info = TU.gpu_info(0)
    assert info == TU.GpuInfo("NVIDIA GeForce RTX 5080", (12, 0), 84, 4 << 20, 131072, 100000, 128 * 1024, 32.0)
    assert info.vendor == "nvidia" and info.key == "nvidia-geforce-rtx-5080_sm120_84sm"


def test_tune_header_is_unchanged_on_nvidia():
    pytest.importorskip("triton")
    from runtime_cuda.tune import _gpu_header

    fields = ("name", "cc", "sms", "l2_bytes", "smem_per_sm", "smem_per_block_optin", "l1_per_sm", "mem_gbs")
    before = {**{f: getattr(L4, f) for f in fields}, "key": L4.key}
    assert list(_gpu_header(L4).items()) == list(before.items())


def test_tune_header_keeps_the_amd_vendor():
    pytest.importorskip("triton")
    from runtime_cuda.tune import _gpu_header

    header = _gpu_header(amd_card())
    assert (header["vendor"], header["arch"], header["key"]) == ("amd", "gfx1200", "amd-radeon-rx-9060-xt_gfx1200_16cu")


def test_other_amd_architecture_gets_no_table_that_just_fits():
    info = TU.GpuInfo("another AMD card", (11, 0), 16, 0, 131072, 65536, 131072, 0.0, vendor="amd", arch="gfx1100")
    t = TU.resolve(info)  # rtr1's 32 KB table equals the measured limit and was slower there
    assert t.source.startswith("cross-architecture") and t.multitable == {}


def test_tuning_runs_by_path(monkeypatch):
    import runpy
    import sys

    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(TU.torch.cuda, "device_count", lambda: 0)
    runpy.run_path(TU.__file__, run_name="__main__")
