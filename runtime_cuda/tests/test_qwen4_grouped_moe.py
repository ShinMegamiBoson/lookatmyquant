"""Grouped prefill MoE (`_grouped_expert_side`) against the per-pair `MoESideGEMV`, on random packed experts."""
import unittest

import numpy as np
import torch


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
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

    def test_dense_routing_uses_64_token_blocks(self):
        from runtime_cuda.qwen4.model import _grouped_expert_side

        side, mats, _ = self._build(with_nv=False)
        eids = torch.arange(self.E, device="cuda").repeat_interleave(80)  # 80 pairs per expert: past the 32 switch
        x = torch.randn(eids.numel(), self.N, device="cuda")
        ref = side(x, eids.to(torch.int32), 1)
        self._check(_grouped_expert_side(mats, self.M, self.N, eids, x, 1), ref)


if __name__ == "__main__":
    unittest.main()
