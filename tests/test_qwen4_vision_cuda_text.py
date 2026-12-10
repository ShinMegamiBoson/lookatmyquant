"""Multimodal Qwen4 text inference on a real packed four-layer model."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch
import torch.nn.functional as F

from runtime_cuda.qwen4 import Qwen4CUDAModel, Qwen4DrafterCUDA, stream_qwen4_cuda
from runtime_cuda.qwen4.triton_kernels import HAS_TRITON
from test_qwen4_runtime import _make_mini_qwen4_fixture


IMAGE_ID = 249
IDS = [11, 12, 13] + [IMAGE_ID] * 8
# A 1 x 2 x 4 merged image after three text tokens. The final compression
# group starts inside the image (physical 8) and closes on the first new token.
POSITIONS = torch.tensor([
    [0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3],
    [0, 1, 2, 3, 3, 3, 3, 4, 4, 4, 4],
    [0, 1, 2, 3, 4, 5, 6, 3, 4, 5, 6],
])
DELTA = -4


def oracle_phases(model, positions):
    # Upstream computes all three trigonometric tables, then recomposes them.
    angles = positions[..., None].float() * model.inv_freq.cpu()
    def recompose(table):
        merged = table[0].clone()
        merged[:, 1:33:3] = table[1, :, 1:33:3]
        merged[:, 2:30:3] = table[2, :, 2:30:3]
        return torch.cat((merged, merged), dim=-1).to(torch.bfloat16)
    return recompose(angles.cos()), recompose(angles.sin())


class CUDATextVisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = tempfile.TemporaryDirectory()
        cls.whole, cls.split, cls.draft_pack = _make_mini_qwen4_fixture(
            Path(cls.files.name), expert_formats=("lm4", "rtr2"),
        )
        cls.model = Qwen4CUDAModel(cls.whole, device="cpu")
        cls.images = torch.randn(8, cls.model.config.hidden_size, generator=torch.Generator().manual_seed(807)).bfloat16()

    @classmethod
    def tearDownClass(cls):
        cls.model.close()
        cls.files.cleanup()

    def options(self):
        return dict(image_embeds=self.images, image_token_id=IMAGE_ID, position_ids_3d=POSITIONS, rope_delta=DELTA)

    def full_reference(self, extra):
        ids = torch.tensor([IDS + extra])
        embeddings = self.model.embed(ids)
        embeddings[ids == IMAGE_ID] = self.images
        positions = torch.cat((POSITIONS, (torch.arange(len(extra)) + 7).expand(3, -1)), dim=1)
        return self.model.forward(ids, inputs_embeds=embeddings, position_ids_3d=positions)

    def test_prefill_decode_and_exact_group_start_rotation(self):
        extra = [17, 18, 19, 20, 21]
        reference = self.full_reference(extra)
        positions = torch.cat((POSITIONS, torch.arange(7, 12).expand(3, -1)), dim=1)
        cos, sin = oracle_phases(self.model, positions)
        layer = self.model.layers[-1]
        ple = next(layer for layer in self.model.layers if layer.has_ple)
        for chunk in (1, 5, len(IDS)):
            with self.subTest(chunk=chunk):
                cache = self.model.make_cache(max_seq=64)
                with patch.object(layer, "_run_full_attn_common", wraps=layer._run_full_attn_common) as attention, \
                     patch.object(ple, "lookup_ple_cpu", wraps=ple.lookup_ple_cpu) as ngrams:
                    prefill, _ = self.model.prefill(IDS, cache, chunk=chunk, **self.options())
                    steps = [self.model.forward(torch.tensor([[t]]), cache=cache) for t in extra]
                self.assertEqual(cache.seen_tokens, len(IDS) + len(extra))
                self.assertEqual(cache.rope_delta, DELTA)
                torch.testing.assert_close(torch.cat([prefill, *steps], 1), reference[:, len(IDS)-1:],
                                           atol=1e-3, rtol=torch.finfo(torch.bfloat16).eps)
                np.testing.assert_array_equal(np.concatenate([c.args[0] for c in ngrams.call_args_list], 1), [IDS + extra])

                calls = attention.call_args_list
                torch.testing.assert_close(torch.cat([c.args[1] for c in calls], 1)[0], cos, rtol=0, atol=0)
                torch.testing.assert_close(torch.cat([c.args[2] for c in calls], 1)[0], sin, rtol=0, atol=0)
                # Recompute the reference from the actual layer input, independently
                # of the runtime's raw-key ring, pooling code and rotary helper.
                width = self.model.config.indexer_head_dim
                keys = torch.cat([F.linear(c.args[0], layer.idx_qk_w)[..., -width:] for c in calls], 1)
                group = keys.unflatten(1, (-1, 4)).float().mean(2).bfloat16().float()
                norm = (group * torch.rsqrt(group.square().mean(-1, keepdim=True) + self.model.config.rms_norm_eps)
                        * (1 + layer.idx_k_norm.float())).bfloat16()
                half = cos.shape[-1] // 2
                a, b = norm[..., :half], norm[..., half:2*half]
                rotated = norm[..., :2*half] * cos[::4] + torch.cat((-b, a), -1) * sin[::4]
                expected = torch.cat((rotated, norm[..., 2*half:]), -1)
                torch.testing.assert_close(cache.qsa_k_cmp[layer.layer_idx][:, :4], expected, rtol=0, atol=0)

    def test_snapshot_rollback_and_return_to_pure_text(self):
        model = self.model
        cache = model.make_cache(max_seq=64)
        model.prefill(IDS[:3], cache)
        model.prefill(IDS[3:], cache, image_embeds=self.images, image_token_id=IMAGE_ID,
                      position_ids_3d=POSITIONS[:, 3:], rope_delta=DELTA, chunk=3)
        restored = model.make_cache(max_seq=64)
        restored.restore_from_snapshot(cache.snapshot_cpu())
        self.assertEqual(restored.rope_delta, DELTA)
        ctx = {li: x.copy() for li, x in cache.ple_ctx.items()}
        proposals = [17, 51, 52, 53]
        model.forward(torch.tensor([proposals]), cache=cache, record_hist=True)
        cache.rollback_verify(1, len(IDS), ctx, proposals[:1])
        model.forward(torch.tensor([[17]]), cache=restored)
        follow = torch.tensor([[19, 20, 21, 22]])
        torch.testing.assert_close(model.forward(follow, cache=cache), model.forward(follow, cache=restored), atol=1e-3, rtol=0)
        text = torch.tensor([[5, 17, 42, 19, 13, 30, 72, 81, 93, 18]])
        fresh = model.make_cache(max_seq=64)
        reference = model.forward(text, cache=fresh)
        cache.clear()
        self.assertEqual(cache.rope_delta, 0)
        self.assertFalse(cache.qsa_mrope)
        torch.testing.assert_close(model.forward(text, cache=cache), reference, atol=0, rtol=0)
        expanded = torch.arange(text.shape[1]).expand(3, -1)
        torch.testing.assert_close(model.forward(text, position_ids_3d=expanded), reference, atol=0, rtol=0)
        restored.restore_from_snapshot(fresh.snapshot_cpu())
        self.assertFalse(restored.qsa_mrope)
        self.assertEqual(restored.rope_delta, 0)

    def test_stream_cache_bypass_and_drafter_embeddings(self):
        drafter = Qwen4DrafterCUDA(self.draft_pack, device="cpu")
        model = self.model
        expected = model.embed(torch.tensor([IDS]))
        expected[:, 3:] = self.images
        for chunk in (1, 4, 11):
            cache = model.make_cache(max_seq=64)
            d_kv = drafter.make_cache(max_seq=64)
            with patch.object(drafter, "step", wraps=drafter.step) as draft:
                model.prefill(IDS, cache, chunk=chunk, drafter=drafter, d_kv=d_kv, **self.options())
            actual = torch.cat([call.args[0] for call in draft.call_args_list], 1)
            torch.testing.assert_close(actual, expected[:, 1:], atol=0, rtol=0)
            self.assertEqual(d_kv.seen, len(IDS) - 1)
        prefix_cache = Mock()
        def generate(draft=None):
            stats = {}
            chunks = stream_qwen4_cuda(model, IDS, max_tokens=8, eos_ids={999}, drafter=draft,
                                       prefill_chunk=3, prompt_cache=prefix_cache, stats_out=stats, **self.options())
            result = [token for chunk in chunks for token in chunk]
            self.assertEqual(stats["prompt_cached_tokens"], 0)
            return result
        self.assertEqual(generate(), generate(drafter))
        prefix_cache.match.assert_not_called()
        prefix_cache.store.assert_not_called()

    def test_two_images_with_zero_delta_on_a_split_pack(self):
        split = Qwen4CUDAModel(self.split, device="cpu", router_mode="stock")
        self.addCleanup(split.close)
        ids = torch.tensor([[13] + [IMAGE_ID] * 3 + [5] + [IMAGE_ID] * 5 + [71]])
        positions = torch.arange(11).repeat(3, 1)
        positions[:2, 1:4] = 1
        positions[:2, 5:10] = 5
        embeds = self.model.embed(ids)
        embeds[ids == IMAGE_ID] = self.images
        full = self.model.make_cache(max_seq=64)
        self.model.prefill(ids, full, inputs_embeds=embeds, position_ids_3d=positions)
        cache = split.make_cache(max_seq=64)
        split.prefill(ids, cache, image_embeds=self.images, image_token_id=IMAGE_ID,
                      position_ids_3d=positions, chunk=3)
        restored = split.make_cache(max_seq=64)
        restored.restore_from_snapshot(cache.snapshot_cpu())
        self.assertEqual(restored.rope_delta, 0)
        self.assertTrue(restored.qsa_mrope)
        next_ids = torch.tensor([[77, 12, 19, 51, 14]])
        torch.testing.assert_close(split.forward(next_ids, cache=restored), self.model.forward(next_ids, cache=full),
                                   rtol=0, atol=1e-3)
        layer = split.layers[-1].layer_idx
        torch.testing.assert_close(restored.qsa_k_cmp[layer][:, :4], full.qsa_k_cmp[layer][:, :4], rtol=0, atol=0)

    def test_reject_misaligned_inputs_before_prefill(self):
        for override in (dict(image_embeds=self.images[:-1]), dict(position_ids_3d=POSITIONS[:, :-1])):
            cache = self.model.make_cache(max_seq=64)
            options = {**self.options(), **override}
            with self.assertRaises(ValueError):
                self.model.prefill(IDS, cache, chunk=2, **options)
            self.assertEqual(cache.seen_tokens, 0)

    def test_graph_body_uses_physical_cache_slots_and_shifted_rotary_positions(self):
        # Exercise the device-indexed path even on machines without graph capture.
        model = self.model
        run = model._run_core_body
        def dynamic(x, ple, cache, **kwargs):
            kwargs["pos_t"] = torch.arange(cache.seen_tokens, cache.seen_tokens + x.shape[1])
            return run(x, ple, cache, **kwargs)
        for width in range(1, 5):
            physical, indexed = [model.make_cache(max_seq=64) for _ in range(2)]
            for cache in (physical, indexed):
                model.prefill(IDS, cache, chunk=5, **self.options())
            for step in range(4):
                tokens = torch.arange(20 + step * width, 20 + (step + 1) * width)[None]
                expected = model.forward(tokens, cache=physical)
                with patch.object(model, "_run_core_body", side_effect=dynamic):
                    actual = model.forward(tokens, cache=indexed)
                torch.testing.assert_close(actual, expected, rtol=0, atol=1e-3)
                n = indexed.seen_tokens
                layer = model.layers[-1].layer_idx
                torch.testing.assert_close(indexed.k_cache[layer][:, :, :n], physical.k_cache[layer][:, :, :n], rtol=0, atol=0)
                torch.testing.assert_close(indexed.qsa_k_cmp[layer][:, :n//4], physical.qsa_k_cmp[layer][:, :n//4], rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available() and HAS_TRITON, "requires NVIDIA CUDA and Triton")
    def test_cuda_graph_replay_at_each_verify_width(self):
        model = Qwen4CUDAModel(self.whole, device="cuda")
        self.addCleanup(model.close)
        self.assertTrue(model._graph_safe_experts)
        for width in range(1, 5):
            graph, eager = [model.make_cache(max_seq=64) for _ in range(2)]
            for cache in (graph, eager):
                model.prefill(IDS, cache, chunk=5, **self.options())
            for turn in range(5):
                ids = torch.arange(10 + turn * width, 10 + (turn + 1) * width).unsqueeze(0)
                expected = model.forward(ids, cache=eager, use_cuda_graph=False, record_hist=True)
                actual = model.forward(ids, cache=graph, record_hist=True)
                torch.testing.assert_close(actual, expected, rtol=0, atol=2e-2)
                self.assertEqual(len(graph._cg_map), 1)
                capture = next(iter(graph._cg_map.values()))[0]
                if turn == 0:
                    first = capture
                else:
                    self.assertIs(capture, first)

    @unittest.skipUnless(torch.cuda.is_available() and HAS_TRITON, "requires NVIDIA CUDA and Triton")
    def test_graph_replays_custom_positions_during_prefill(self):
        model = Qwen4CUDAModel(self.whole, device="cuda")
        self.addCleanup(model.close)
        eager, graph = [model.make_cache(max_seq=64) for _ in range(2)]
        for start in range(0, 8, 2):
            ids = torch.tensor([IDS[start:start+2]])
            images = self.images[max(0, start - 3):max(0, start - 1)]
            options = dict(image_embeds=images, image_token_id=IMAGE_ID,
                           position_ids_3d=POSITIONS[:, start:start+2], rope_delta=DELTA)
            expected = model.forward(ids, cache=eager, use_cuda_graph=False, **options)
            actual = model.forward(ids, cache=graph, **options)
            torch.testing.assert_close(actual, expected, rtol=0, atol=2e-2)
            self.assertEqual(len(graph._cg_map), 1)
            capture = next(iter(graph._cg_map.values()))[0]
            if start == 0:
                first = capture
            else:
                self.assertIs(capture, first)


if __name__ == "__main__":
    unittest.main()
