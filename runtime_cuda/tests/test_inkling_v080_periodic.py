"""Inkling v0.8 wire-format tests. CPU runs the reference, CUDA runs the fused runtime."""
from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from runtime_cuda.format_metadata import EXPERT_FIDS, FMT_ID, _CANONICAL_PERIODIC_SLABS
from runtime_cuda.inkling import reference
from runtime_cuda.inkling.artifacts import layer_lut_overrides, load_arrays
from runtime_cuda.inkling.schema import UnsupportedPackedFile, validate_packed_dir
from runtime_mlx.inkling_codec import build_latin_codec_mask
from runtime_cuda.tests.inkling_v080_fixture import DENSE_FORMATS, LatinTokenizer, WIRE_ID, linear_case, moe_case, vocab_case

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an NVIDIA GPU and Triton")
devices = ["cpu", pytest.param("cuda", marks=requires_cuda)]


def _device_luts(luts, device):
    return {k: torch.from_numpy(v).to(device) for k, v in luts.items()}


def _cuda_moe(case):
    from runtime_cuda.inkling.model import Inkling2Config, PackedMoE

    cfg = Inkling2Config(hidden_size=case.x.shape[1], intermediate_size=len(case.arrays["dn_signs_in"]),
                         n_routed_experts=len(case.router), num_experts_per_tok=case.top_k, route_scale=1.)
    return PackedMoE(case.arrays, _device_luts(case.luts, "cuda"), torch.from_numpy(case.router).cuda(),
                     torch.from_numpy(case.bias).cuda(), cfg, "cuda")


def _reference_moe(case):
    def swiglu(gate, up):
        return 4 * torch.tanh(gate / 4) * torch.sigmoid(gate) * 25 * torch.tanh(up / 25)

    experts = reference.PackedExperts(case.arrays, case.luts, swiglu, case.x.shape[1],
                                      len(case.arrays["dn_signs_in"]), "cpu")

    def forward(h):
        scores = torch.sigmoid(h.float() @ torch.from_numpy(case.router).T)
        ids = torch.topk(scores + torch.from_numpy(case.bias), case.top_k, sorted=False).indices
        weights = scores.gather(1, ids)
        return experts(h, ids, weights / weights.sum(-1, keepdim=True))

    return forward


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("legacy,gu_rot,dn_rot", [(False, False, False), (False, True, True),
                                                   (False, True, False), (False, False, True),
                                                   (True, False, False)])
def test_mixed_moe_decode_and_prefill(device, legacy, gu_rot, dn_rot):
    case = moe_case(legacy=legacy, out_rot=gu_rot or dn_rot)
    for side, rotate in (("gu", gu_rot), ("dn", dn_rot)):
        if not rotate:
            case.arrays.pop(f"{side}_signs_out", None)
        fids = set(case.arrays[f"{side}_map"][:, 0])
        assert WIRE_ID["nvfp4"] in fids
        assert len(fids) == (8 if legacy else 9)
    all_fids = set(case.arrays["gu_map"][:, 0]) | set(case.arrays["dn_map"][:, 0])
    assert all_fids == (set(range(8)) if legacy else set(range(14)))
    assert all(FMT_ID[EXPERT_FIDS[fid]] == fid for fid in all_fids)

    model = _reference_moe(case) if device == "cpu" else _cuda_moe(case)
    for dtype, atol in ((torch.float32, 1e-4), (torch.bfloat16, 5e-3)):
        h = torch.from_numpy(case.x).to(device=device, dtype=dtype)
        oracle = replace(case, x=h.float().cpu().numpy())
        for tokens in (1, 8, 33):
            actual = model(h[:tokens]).float().cpu().numpy()
            np.testing.assert_allclose(actual, oracle.reference(tokens), atol=atol, rtol=0)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("fmt", DENSE_FORMATS)
@pytest.mark.parametrize("out_rot", [False, True])
def test_linear(device, fmt, out_rot):
    meta, arrays, luts, x, expected = linear_case(fmt, out_rot=out_rot)
    if device == "cpu":
        model = reference.PackedLinear(meta, arrays, luts, device)
    else:
        from runtime_cuda.inkling.packed_modules import FastPackedLinear
        model = FastPackedLinear(meta, arrays, _device_luts(luts, device), device)
    for t in (1, 8, 33):
        actual = model(torch.from_numpy(x[:t]).to(device))
        np.testing.assert_allclose(actual.cpu(), expected[:t], atol=1e-4, rtol=0)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("extension", ["npz", "safetensors"])
def test_embedding_and_head(tmp_path, device, extension):
    hidden = 128
    luts, _, weights, keep = vocab_case(tmp_path, hidden, extension)
    x = torch.linspace(-1., 1., 33 * hidden, device=device).reshape(33, hidden)
    expected = x.cpu().numpy() @ weights.T
    if device == "cpu":
        embed = reference.PackedEmbedding(tmp_path, luts, torch.nn.Identity(), device)
        table = embed(torch.arange(len(weights)))
        head = reference.PackedLMHead(tmp_path, luts, device)
        np.testing.assert_allclose(head(x).numpy(), expected, atol=1e-4, rtol=0)
    else:
        from runtime_cuda.inkling.model import Inkling2Config, Inkling2LoopPacked
        from runtime_cuda.inkling.packed_modules import FastPackedLMHead

        model = object.__new__(Inkling2LoopPacked)
        model.cfg = Inkling2Config(hidden_size=hidden)
        model.packed_dir, model.device = tmp_path, torch.device(device)
        tables = _device_luts(luts, device)
        table = model._build_embedding(tables)
        arrays = load_arrays(tmp_path, "head_packed")
        order = arrays["order"]
        for codec in ("full", "latin"):
            mask = build_latin_codec_mask(LatinTokenizer(), order.tolist()) if codec == "latin" else None
            if mask is not None:
                np.testing.assert_array_equal(mask, keep[order])
            head = FastPackedLMHead(tmp_path, tables, device, hidden, keep_mask=mask)
            model.lm_head, model.head_dense = head, None  # 17 buckets exceed a single 8-matrix stage
            want = expected.copy()
            if mask is not None:
                want[:, ~keep] = -np.inf
            for tokens in (1, 8, 33):
                actual = head(x[:tokens]).cpu().numpy()
                np.testing.assert_allclose(actual, want[:tokens], atol=1e-4, rtol=0)
                logits = model.logits(x[:tokens]).cpu().numpy()
                finite = np.isfinite(want[:tokens])
                np.testing.assert_allclose(logits[finite], 30 * np.tanh(want[:tokens][finite] / 30),
                                           atol=1e-4, rtol=0)
                assert np.isneginf(logits[~finite]).all()
    np.testing.assert_allclose(table.float().cpu(), weights, rtol=0, atol=5e-3)


def _rewrite_layer(tmp_path):
    """Use all three lookup-table sources, including an override of a deliberately wrong sidecar entry."""
    from safetensors.numpy import save_file
    from .test_packed_schema import _build_schema_fixture

    _build_schema_fixture(tmp_path)
    case = moe_case(h=256, i=256, experts=8, top_k=2)
    stem = "layer_00"
    meta_path = tmp_path / f"{stem}_meta.json"
    meta = json.loads(meta_path.read_text())
    meta.pop("experts", None)  # some optional feature discovery must use the packed arrays
    meta_path.write_text(json.dumps(meta))
    arrays = load_arrays(tmp_path, f"{stem}_packed")
    arrays = {k: v for k, v in arrays.items() if not k.startswith(("gu_", "dn_"))} | case.arrays
    global_luts = load_arrays(tmp_path, "luts") | case.luts
    sidecar = {}
    for fmt in ("rtr1p5", "rtr5"):
        global_luts[fmt] = np.zeros_like(case.luts[fmt])
        sidecar[fmt] = case.luts[fmt]
    sidecar["rtr5"] = np.zeros_like(sidecar["rtr5"])
    arrays["lut_rtr5"] = case.luts["rtr5"]
    save_file(global_luts, str(tmp_path / "luts.safetensors"))
    save_file(sidecar, str(tmp_path / f"{stem}_luts.safetensors"))
    save_file(arrays, str(tmp_path / f"{stem}_packed.safetensors"))
    return case


@pytest.mark.parametrize("device", devices)
def test_layer_safetensors_and_local_tables(tmp_path, device):
    case = _rewrite_layer(tmp_path)
    for deep in (True, False):
        used = validate_packed_dir(tmp_path, deep=deep)
        assert used["experts:out_rot"] == 2 and used["packed:safetensors"] == 3 and used["layer_luts"] == 1
        assert used["experts:rtr5"] and used["experts:nvfp4"]
    global_luts = load_arrays(tmp_path, "luts")
    if device == "cpu":
        arrays = load_arrays(tmp_path, "layer_00_packed")
        local = global_luts | layer_lut_overrides(tmp_path, "layer_00", arrays)
        forward = _reference_moe(replace(case, arrays=arrays, luts=local))
    else:
        from safetensors.torch import load_file
        from runtime_cuda.inkling.model import Inkling2Config, PackedDecoderLayer

        cfg = Inkling2Config.from_json(tmp_path / "config.json")
        cfg.route_scale = 1.
        steering = load_file(str(tmp_path / "steering.safetensors"), device=device)
        steering["model.layers.0.mlp.gate.weight"] = torch.from_numpy(case.router).cuda()
        steering["model.layers.0.mlp.gate.e_score_correction_bias"] = torch.from_numpy(case.bias).cuda()
        layer = PackedDecoderLayer(0, cfg, tmp_path, _device_luts(global_luts, device), steering, device)
        forward = layer.moe
    np.testing.assert_allclose(forward(torch.from_numpy(case.x).to(device)).cpu(), case.reference(33),
                               atol=1e-4, rtol=0)

    # Every global and local shard can use a different container. Validate offsets in the selected file.
    from safetensors.numpy import save_file
    arrays = load_arrays(tmp_path, "layer_00_packed")
    arrays["dn_map"][0, 1] = 100
    save_file(arrays, str(tmp_path / "layer_00_packed.safetensors"))
    with pytest.raises(UnsupportedPackedFile, match="index outside the slab"):
        validate_packed_dir(tmp_path)


@requires_cuda
def test_packed_moe_canonical_kernel_shared_with_nvfp4(monkeypatch):
    from runtime_cuda.inkling import gemv

    case = moe_case(out_rot=False)
    first = _cuda_moe(case).unified["gu"]
    arrays = case.arrays.copy()
    slots = arrays["gu_map"].copy()
    remove = "rtr2p25"
    slots[slots[:, 0] == WIRE_ID[remove], 0] = WIRE_ID["rtr2"]
    arrays["gu_map"] = slots
    for part in ("codes", "scales"):
        del arrays[f"gu_{remove}_{part}"]
    second = _cuda_moe(replace(case, arrays=arrays)).unified["gu"]
    assert first.nslab == second.nslab == len(_CANONICAL_PERIODIC_SLABS)
    assert first.has_nv and second.has_nv and first.consts == second.consts
    compiled = []
    run = gemv._moe_gemv_kernel.run

    def capture(*args, **kwargs):
        kernel = run(*args, **kwargs)
        compiled.append(kernel)
        return kernel

    monkeypatch.setattr(gemv._moe_gemv_kernel, "run", capture)
    x = torch.from_numpy(case.x[:len(slots)]).cuda()
    ids = torch.arange(len(slots), device="cuda", dtype=torch.int32)
    a = first(x, ids, x_div=1, x_raw=x)
    b = second(x, ids, x_div=1, x_raw=x)
    unchanged = torch.from_numpy(case.arrays["gu_map"][:, 0] != WIRE_ID[remove]).cuda()
    assert torch.equal(a[unchanged], b[unchanged])
    assert len(compiled) == 2 and compiled[0] is compiled[1] and compiled[0].asm["cubin" if "cubin" in compiled[0].asm else "hsaco"]
