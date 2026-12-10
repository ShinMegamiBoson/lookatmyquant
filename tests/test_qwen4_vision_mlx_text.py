"""Image embeddings, interleaved rotary positions and generation on the packed MLX text model."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from test_qwen4_runtime import _make_mini_qwen4_fixture

try:
    import mlx.core as mx
except ImportError:
    mx = None


def _float(x):
    return np.array(x.astype(mx.float32))


@unittest.skipIf(mx is None, "requires Apple MLX")
class Qwen4VisionTextTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from runtime_mlx.qwen4.model import Qwen4DrafterMLX, Qwen4MLXModel

        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.whole, _, drafter_path = _make_mini_qwen4_fixture(Path(tmp.name))
        cls.model = Qwen4MLXModel(cls.whole, kv_mode="bf16")
        cls.addClassCleanup(cls.model.close)
        cls.drafter = Qwen4DrafterMLX(drafter_path)
        cls.pad = 250
        # A 4-by-2 grid starts at token 3. Group 8..11 starts at (3, 5, 4) and ends during decode.
        cls.ids = [9, 15, 11] + [cls.pad] * 8
        cls.positions = np.array([
            [0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3],
            [0, 1, 2, 3, 3, 4, 4, 5, 5, 6, 6],
            [0, 1, 2, 3, 4, 3, 4, 3, 4, 3, 4],
        ])
        cls.delta = -4
        cls.images = np.random.default_rng(42).standard_normal((8, cls.model.config.hidden_size)).astype(np.float32)

    def vision(self):
        return dict(image_embeds=mx.array(self.images), image_token_id=self.pad,
                    position_ids_3d=self.positions, rope_delta=self.delta)

    def test_scatter_ple_and_chunked_drafter(self):
        ids = np.array([self.ids])
        embeddings = self.model.embed.lookup_np(ids)
        embeddings[:, 3:] = mx.array(self.images, dtype=embeddings.dtype)
        reference = self.model.make_cache(64)
        logits, hidden = self.model(mx.array(ids), reference, inputs_embeds=embeddings, return_hidden=True,
                                    position_ids_3d=self.positions, rope_delta=self.delta)
        draft = self.drafter.make_cache(64)
        self.drafter.step(embeddings[:, 1:], hidden[:, :-1], draft)
        np.testing.assert_array_equal(reference.ple_ctx[1], ids[:, -2:])
        for chunk in (1, 3, 7, len(self.ids)):
            with self.subTest(chunk=chunk):
                cache, incremental = self.model.make_cache(64), self.drafter.make_cache(64)
                actual, _ = self.model.prefill(self.ids, cache, chunk=chunk, drafter=self.drafter,
                                               d_kv=incremental, **self.vision())
                np.testing.assert_allclose(_float(actual), _float(logits[:, -1:]), atol=1e-3, rtol=0)
                self.assertEqual((cache.seen_tokens, incremental.seen), (len(self.ids), len(self.ids) - 1))
                for actual_k, expected_k in zip(incremental.k, draft.k):
                    np.testing.assert_array_equal(_float(actual_k[:, :, :draft.seen]), _float(expected_k[:, :, :draft.seen]))
                np.testing.assert_array_equal(cache.ple_ctx[1], reference.ple_ctx[1])
        text = self.model(mx.array(ids))
        self.assertGreater(float(abs(_float(text[:, -1:]) - _float(logits[:, -1:])).max()), 1e-3)

    def test_group_start_oracle_snapshot_rollback_and_continuation(self):
        from runtime_mlx.qwen4.model import _apply_partial_rope_mx, qwen4_rms_norm_mx

        cache = self.model.make_cache(64)
        self.model.prefill(self.ids, cache, chunk=5, **self.vision())
        snap = cache.snapshot_cpu()
        cache.clear()
        self.assertEqual((cache.seen_tokens, cache.rope_delta), (0, 0))
        cache.restore_from_snapshot(snap)
        self.assertEqual(cache.rope_delta, self.delta)
        start = cache.seen_tokens
        tokens = [21, 33, 47, 8]
        self.model(mx.array([tokens]), cache, record_hist=True)
        cache.rollback_verify(1, start)
        # Reconstruct the group's rotation directly following Qwen4MoeTextRotaryEmbedding.
        half_freq = np.array(self.model.inv_freq)
        angles = self.positions[:, 8, None].astype(np.float32) * half_freq
        f = angles[0].copy()
        f[1:33:3] = angles[1, 1:33:3]
        f[2:30:3] = angles[2, 2:30:3]
        f = np.tile(f, 2)[None, None]
        c, s = (mx.array(fn(f), dtype=mx.bfloat16) for fn in (np.cos, np.sin))
        layer = self.model.layers[3]
        dim = self.model.config.indexer_head_dim
        group = cache.qsa_k_raw[3][:, :4]  # 8..11 wrap to ring slots 0..3
        np.testing.assert_array_equal(_float(group[:, :1, dim:dim + f.shape[-1]]), _float(c))
        np.testing.assert_array_equal(_float(group[:, :1, dim + f.shape[-1]:]), _float(s))
        pooled = group[..., :dim].astype(mx.float32).mean(axis=1, keepdims=True).astype(mx.bfloat16)
        pooled = qwen4_rms_norm_mx(pooled, layer.idx_k_norm, self.model.config.rms_norm_eps)
        expected = _apply_partial_rope_mx(pooled[:, :, None], None, c, s, axis=2).squeeze(2)
        np.testing.assert_array_equal(_float(expected), _float(cache.qsa_k_cmp[3][:, 2:3]))

        ref = self.model.make_cache(64)
        ref.restore_from_snapshot(snap)
        pos = np.tile(np.arange(start, start + 4) + self.delta, (3, 1))
        gold = self.model(mx.array([tokens]), ref, position_ids_3d=pos, rope_delta=self.delta)
        got = self.model(mx.array([tokens[1:]]), cache)
        np.testing.assert_allclose(_float(got), _float(gold[:, 1:]), atol=1e-3, rtol=0)
        self.assertEqual(cache.seen_tokens, start + len(tokens))

    def test_extend_text_prefix_and_compare_pytorch(self):
        from runtime_cuda.qwen4.model import Qwen4CUDAModel

        pt = Qwen4CUDAModel(self.whole, device="cpu", kv_mode="bf16")
        self.addCleanup(pt.close)
        torch_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, torch_threads)
        torch.set_num_threads(1)
        ref = pt.make_cache(max_seq=64)
        prompt = pt.forward(torch.tensor([self.ids]), ref, image_embeds=torch.tensor(self.images),
                            image_token_id=self.pad, position_ids_3d=torch.tensor(self.positions), rope_delta=self.delta)
        cache = self.model.make_cache(64)
        actual = self.model(mx.array([self.ids]), cache, **self.vision())
        np.testing.assert_allclose(_float(actual), prompt.float().numpy(), atol=1e-2, rtol=0)
        suffix = [21, 37, 8, 41, 12]
        pt_out = pt.forward(torch.tensor([suffix]), ref)
        mx_out = self.model(mx.array([suffix]), cache)
        np.testing.assert_allclose(_float(mx_out), pt_out.float().numpy(), atol=1e-2, rtol=0)

        # Resume at a non-aligned ordinary text prefix before adding image tokens.
        resumed = self.model.make_cache(64)
        self.model.prefill(self.ids[:3], resumed)
        kwargs = self.vision()
        kwargs["position_ids_3d"] = self.positions[:, 3:]
        self.model.prefill(self.ids[3:], resumed, chunk=3, **kwargs)
        continued = self.model(mx.array([suffix]), resumed)
        np.testing.assert_allclose(_float(continued), _float(mx_out), atol=1e-3, rtol=0)
        np.testing.assert_allclose(_float(resumed.qsa_k_cmp[3][:, :4]),
                                   _float(cache.qsa_k_cmp[3][:, :4]), atol=0, rtol=0)

    def test_multiple_images_preserve_batch_row_order_across_chunks(self):
        ids = np.array([[13, self.pad, 9, self.pad, self.pad, 5],
                        [11, self.pad, 7, self.pad, self.pad, 3]])
        # A single patch and then two patches side-by-side, in each sequence.
        positions = np.tile(np.arange(ids.shape[1]), (3, 1))
        positions[:2, 4] = 3
        features = mx.array(self.images[:6])
        embeddings = self.model.embed.lookup_np(ids)
        embeddings[:, [1, 3, 4]] = features.reshape(2, 3, -1).astype(embeddings.dtype)
        expected = self.model(mx.array(ids), inputs_embeds=embeddings, position_ids_3d=positions)
        actual, _ = self.model.prefill(ids, self.model.make_cache(64), chunk=2, image_embeds=features,
                                      image_token_id=self.pad, position_ids_3d=positions)
        np.testing.assert_allclose(_float(actual), _float(expected[:, -1:]), atol=1e-3, rtol=0)

    def test_image_stream_cache_isolation_and_greedy_drafter(self):
        from runtime_mlx.qwen4.model import Qwen4PromptCache, stream_qwen4

        cache = Qwen4PromptCache(min_tokens=1)
        def generate(**kwargs):
            return [t for block in stream_qwen4(self.model, self.ids, max_tokens=8, eos_ids={999},
                                                prefill_chunk=3, prompt_cache=cache, **kwargs) for t in block]

        text = generate()
        stats = {}
        with patch.object(cache, "match", side_effect=AssertionError("image matched text cache")), \
             patch.object(cache, "store", side_effect=AssertionError("image entered text cache")):
            target = generate(stats_out=stats, **self.vision())
            self.assertEqual(stats["prompt_cached_tokens"], 0)
            self.assertEqual(generate(drafter=self.drafter, **self.vision()), target)
        self.assertEqual(generate(stats_out=stats), text)
        self.assertEqual(stats["prompt_cached_tokens"], len(self.ids) - 1)

    def test_pure_text_identity_and_snapshot_compatibility(self):
        ids = mx.array([[10, 42, 7, 2, 19, 88, 101, 5, 13, 27, 64]])
        text, explicit = self.model.make_cache(64), self.model.make_cache(64)
        positions = np.tile(np.arange(ids.shape[1]), (3, 1))
        plain = self.model(ids, text)
        identity = self.model(ids, explicit, position_ids_3d=positions)
        np.testing.assert_array_equal(_float(plain), _float(identity))
        self.assertEqual(text.qsa_k_raw[3].shape[-1], self.model.config.indexer_head_dim)
        legacy = text.snapshot_cpu()
        del legacy["rope_delta"]
        restored = self.model.make_cache(64)
        restored.restore_from_snapshot(legacy)
        self.assertEqual(restored.rope_delta, 0)
        token = mx.array([[31]])
        step = self.model(token, text)
        for cache in (explicit, restored):
            np.testing.assert_array_equal(_float(step), _float(self.model(token, cache)))

    def test_prefill_rejects_misaligned_inputs_before_mutating_cache(self):
        cache = self.model.make_cache(64)
        for invalid in (dict(image_embeds=self.images[:-1]), dict(position_ids_3d=self.positions[:, 1:])):
            with self.subTest(keys=list(invalid)), self.assertRaises(ValueError):
                self.model.prefill(self.ids, cache, chunk=2, **(self.vision() | invalid))
            self.assertEqual(cache.seen_tokens, 0)
