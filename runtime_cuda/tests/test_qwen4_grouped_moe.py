"""Grouped prefill MoE (`_grouped_expert_side`) against the per-pair `MoESideGEMV`, on random packed experts."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from runtime_cuda.qwen4 import model


def test_grouped_maps_use_format_local_slots():
    fmts = ("rtr2p5", "lm4", "nvfp4r")
    ids = np.array([model.FMT_TO_ID[f] for f in fmts] * 2)
    slots = np.array([1, 0, 1, 0, 1, 0])
    tables = {f: torch.ones(16) for f in fmts[:2]}
    slabs = {f: dict(codes=torch.zeros(2, 4, 8, dtype=torch.uint8), scales=torch.ones(2, 4)) for f in fmts}
    slabs["nvfp4r"].update(block_scales=torch.ones(2, 4, 1), outer=torch.ones(2, 1))
    mats = model._grouped_expert_mats(slabs, tables, ids, slots, "cpu")
    for i, (fmt, local, count, codes, scales, table) in enumerate(mats):
        assert local.tolist() == [slot if j % 3 == i else -1 for j, slot in enumerate(slots)]
        assert count == 2 and codes.data_ptr() == slabs[fmt]["codes"].data_ptr()
        assert table is tables[fmt] if fmt in tables else table.shape == (2,)
    assert model._grouped_expert_mats({"fp16": {}}, {}, ids, slots, "cpu") is None


def test_prefill_chunk_selects_grouped_at_2048_and_retries_on_oom(monkeypatch):
    # Drive prefill and routing with the production expert count, replacing only the CUDA math.
    class Input(torch.Tensor):
        is_cuda = True

    calls = []

    def grouped(mats, m, n, eids, x, x_div, x_nv):
        calls.append((len(eids), x_div))
        return torch.ones(len(eids), m)

    def pair(x, eids, x_div, x_raw=None):
        return torch.ones(len(eids), 8 if x_div == 8 else 4)

    monkeypatch.setattr(model, "_grouped_expert_side", grouped)
    monkeypatch.setattr(model, "_fast_rht_in", lambda x, signs: x)
    moe = object.__new__(model.PackedQwen4MoE)
    moe.E, moe.I, moe._fast_moe = 256, 4, True
    moe._grouped_mats = {"gu": [], "dn": []}
    moe._gu_has_nv = moe._dn_has_nv = False
    moe._gu_side = moe._dn_side = pair
    moe.gu_s_in = moe._gu_s_out_all = moe._dn_s_out_all = None
    moe._gu_out_mask = moe._dn_out_mask = None
    moe._dn_s_in_all = torch.ones(256, 4)

    def forward(ids, **kwargs):
        size = ids.numel()
        x = torch.ones(size, 4).as_subclass(Input)
        idx = torch.arange(size * 8).reshape(size, 8) % 256
        out = moe._routed(x, idx, torch.full((size, 8), 1 / 8))
        assert torch.all(out == 1)
        return None, out[None]

    target = SimpleNamespace(forward=forward)
    for chunk in (512, 1024, 2048):
        model.Qwen4CUDAModel.prefill(target, [1] * 4097, None, chunk=chunk)
    assert calls == [(16384, 8), (16384, 1)] * 2
    with patch.object(model, "_grouped_expert_side", side_effect=torch.cuda.OutOfMemoryError) as failed:
        model.Qwen4CUDAModel.prefill(target, [1] * 2048, None, chunk=2048)
        assert failed.call_count == 1


@unittest.skipUnless(torch.cuda.is_available() and model.HAS_TRITON, "needs CUDA and Triton")
class GroupedExpertSideTest(unittest.TestCase):
    E, M, N, K, T = 48, 256, 512, 8, 160

    def _build(self, with_nv):
        from runtime_cuda.inkling.formats import FMT_PARAMS
        from runtime_cuda.inkling.gemv import MoESideGEMV

        dev, rng = torch.device("cuda"), np.random.default_rng(0)
        fmts = ["rtr3", "rtr4"] + (["nvfp4r"] if with_nv else [])
        n_local = [len(range(j, self.E, len(fmts))) for j in range(len(fmts))]
        slab_of, loc_of = np.zeros(self.E, np.int32), np.zeros(self.E, np.int32)
        slabs, mats, nv = [], [], None
        for j, fmt in enumerate(fmts):
            local_of = torch.full((self.E,), -1, dtype=torch.int64)
            for e in range(j, self.E, len(fmts)):
                local_of[e] = e // len(fmts)
                slab_of[e] = MoESideGEMV.NV_SLAB if fmt == "nvfp4r" else j
                loc_of[e] = e // len(fmts)
            if fmt == "nvfp4r":
                codes = torch.from_numpy(rng.integers(0, 256, (n_local[j], self.M, self.N // 2), dtype=np.uint8)).to(dev)
                bs = torch.from_numpy(rng.integers(32, 88, (n_local[j], self.M, self.N // 16), dtype=np.uint8)).to(dev)
                outer = torch.rand(n_local[j], device=dev) * 1e-3
                nv = (codes, bs, outer)
                mats.append((fmt, local_of.to(dev), n_local[j], codes, bs, outer.float()))
            else:
                k, g, KK, _ = FMT_PARAMS[fmt]
                codes = torch.from_numpy(rng.integers(0, 2**32, (n_local[j], self.M, self.N * k // 32), dtype=np.uint32)
                                         .view(np.int32)).to(dev)
                scales = torch.rand(n_local[j], self.M, device=dev).half()
                lut = torch.from_numpy(rng.standard_normal((KK, g) if g > 1 else (KK,)).astype(np.float16)).to(dev)
                slabs.append((fmt, codes, scales, lut))
                mats.append((fmt, local_of.to(dev), n_local[j], codes, scales, lut))
        side = MoESideGEMV(slabs, torch.from_numpy(slab_of).to(dev), torch.from_numpy(loc_of).to(dev), self.M, self.N, nvfp4=nv)
        eids = torch.from_numpy(rng.integers(0, self.E, self.T * self.K)).to(dev)
        return side, mats, eids

    def _check(self, y, ref):
        rel = ((y - ref).norm() / ref.norm()).item()
        self.assertLess(rel, 5e-3, f"relative error {rel:.2e}")

    def test_trellis_experts_shared_token_rows(self):
        from runtime_cuda.qwen4.model import _grouped_expert_side

        side, mats, eids = self._build(with_nv=False)
        x = torch.randn(self.T, self.N, device="cuda")
        ref = side(x, eids.to(torch.int32), self.K)
        self._check(_grouped_expert_side(mats, self.M, self.N, eids, x, self.K), ref)

    def test_trellis_and_nvfp4_experts_one_row_per_pair(self):
        from runtime_cuda.qwen4.model import _grouped_expert_side

        side, mats, eids = self._build(with_nv=True)
        x = torch.randn(self.T * self.K, self.N, device="cuda")
        x_nv = torch.randn(self.T * self.K, self.N, device="cuda")
        ref = side(x, eids.to(torch.int32), 1, x_raw=x_nv)
        self._check(_grouped_expert_side(mats, self.M, self.N, eids, x, 1, x_nv), ref)

    def test_long_prompt_reaches_grouped_mixed_formats(self):
        import tempfile
        from pathlib import Path
        from tests.test_qwen4_runtime import _make_mini_qwen4_fixture

        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            path, _, _ = _make_mini_qwen4_fixture(Path(tmp), expert_formats=("lm4", "rtr2"))
            target = model.Qwen4CUDAModel(path)
            self.addCleanup(target.close)
            ids = list(range(128)) * 17
            with patch.object(model, "_grouped_expert_side", wraps=model._grouped_expert_side) as grouped:
                actual, _ = target.prefill(ids, target.make_cache(max_seq=2304), chunk=2048)
                self.assertEqual(grouped.call_count, 2 * len(target.layers))
            with patch.object(model, "GROUPED_MOE_MIN_PAIRS_PER_EXPERT", len(ids) + 1):
                ref, _ = target.prefill(ids, target.make_cache(max_seq=2304), chunk=2048)
            similarity = torch.nn.functional.cosine_similarity(actual.float(), ref.float(), dim=-1)
            self.assertGreater(similarity.item(), 0.99)

    def test_dense_routing_uses_64_token_blocks(self):
        from runtime_cuda.qwen4.model import _grouped_expert_side

        side, mats, _ = self._build(with_nv=False)
        eids = torch.arange(self.E, device="cuda").repeat_interleave(80)  # 80 pairs per expert: past the 32 switch
        x = torch.randn(eids.numel(), self.N, device="cuda")
        ref = side(x, eids.to(torch.int32), 1)
        self._check(_grouped_expert_side(mats, self.M, self.N, eids, x, 1), ref)


if __name__ == "__main__":
    unittest.main()
