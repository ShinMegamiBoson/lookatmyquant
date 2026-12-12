"""Numerical and cache tests for native Qwen4 multi-token prediction.

Each zip contains the five unchanged files produced by pack_mtp and expected
outputs from its independent CPU unpacker and reference Qwen4NativeMTP.
Set QWEN4_MTP_ORACLE to the reference mtp_core.py to recompile both tiers.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from test_qwen4_runtime import _make_mini_qwen4_fixture

FIXTURES = Path(__file__).parent / "fixtures" / "qwen4_mtp"
TIERS = ("rtr3", "rtr4")
PROMPT = [31, 7, 45, 114, 19, 27, 24, 81, 11, 6, 32, 99, 2]
# Two prefill chunks followed by three recursive proposals. The last two
# proposals have more complete key groups than fit in the indexer's budget.
WIDTHS = (7, 4, 1, 1, 1)


def _oracle():
    spec = importlib.util.spec_from_file_location("qwen4_mtp_reference", os.environ["QWEN4_MTP_ORACLE"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _source_weights(cfg):
    """Fixed synthetic BF16 source checkpoint, with the target fixture's geometry."""
    rand = torch.Generator().manual_seed(416)
    h, c, r = (cfg[k] for k in ("hidden_size", "hc_count", "hc_lowrank"))
    q, kv, d = (cfg[k] for k in ("num_attention_heads", "num_key_value_heads", "head_dim"))
    ih, idim = cfg["indexer_n_heads"], cfg["indexer_head_dim"]
    e, i, s = (cfg[k] for k in ("num_experts", "moe_intermediate_size", "shared_expert_intermediate_size"))
    weights = {}

    def add(key, *shape, gain=1.0):
        scale = 0.12 if len(shape) == 1 else gain / np.sqrt(shape[-1])
        weights[key] = (torch.randn(shape, generator=rand) * scale).bfloat16()

    add("mtp.pre_fc_norm_embedding.weight", h)
    add("mtp.pre_fc_norm_hidden.weight", c * h)
    add("mtp.fc_embedding.weight", h, h, gain=0.25)
    add("mtp.fc_hidden.weight", h, h, gain=0.25)
    layer = "mtp.layers.0."
    for prefix in ("mtp.hyper_connection_mixer.", layer + "attn_hyper_connection.", layer + "mlp_hyper_connection."):
        add(prefix + "hc_norm.weight", c * h)
        add(prefix + "input_mix_weight_down.weight", r, c * h)
        add(prefix + "input_mix_weight_up.weight", c * h, r)
        if prefix.startswith(layer):
            add(prefix + "block_inject_weight.weight", c, c * h)
    a = layer + "self_attn."
    add(a + "q_proj.weight", 2 * q * d, h)
    add(a + "k_proj.weight", kv * d, h)
    add(a + "v_proj.weight", kv * d, h)
    add(a + "o_proj.weight", h, q * d, gain=0.5)
    add(a + "q_norm.weight", d)
    add(a + "k_norm.weight", d)
    add(a + "indexer.q_layernorm.weight", idim)
    add(a + "indexer.k_layernorm.weight", idim)
    add(a + "indexer.index_qk_proj.weight", (ih + 1) * idim, h)
    # Opposite index queries prevent ReLU from turning all group scores into ties.
    projection = weights[a + "indexer.index_qk_proj.weight"]
    projection[idim:2 * idim] = -projection[:idim]
    m = layer + "mlp."
    add(m + "gate.weight", e, h)
    add(m + "experts.gate_up_proj", e, 2 * i, h)
    add(m + "experts.down_proj", e, h, i, gain=0.75)
    for role in ("gate", "up"):
        add(m + "shared_expert." + role + "_proj.weight", s, h)
    add(m + "shared_expert.down_proj.weight", h, s)
    add(m + "shared_expert_gate.weight", 1, h)
    return weights


def _stimulus(cfg, n, seed):
    rng = np.random.default_rng(seed)
    h, c = cfg["hidden_size"], cfg["hc_count"]
    emb = torch.from_numpy(rng.standard_normal((1, n, h), dtype=np.float32)).bfloat16()
    wide = rng.standard_normal((1, n, c, h), dtype=np.float32) * np.arange(1, c + 1)[:, None]
    return emb, torch.from_numpy(wide.reshape(1, n, c * h)).bfloat16()


def _reference_outputs(ref, packed, target, cfg):
    # Unpack to dense BF16 independently of either runtime's packed kernels.
    model = ref.Qwen4NativeMTP(ref.unpack_mtp(packed), cfg, lambda mixed: mixed)
    cache = model.new_cache(start_pos=1)
    emb, hidden = _stimulus(cfg, sum(WIDTHS), 713)
    outputs = {}
    wide = None
    start = 0
    for step, width in enumerate(WIDTHS):
        x = emb[:, start:start + width]
        if step < 2:
            wide_input = hidden[:, start:start + width]
        else:
            wide_input = wide[:, -1:]
        mixed, wide = model.step(x, wide_input, cache, position=start + 1)
        for name, value in (("wide", wide), ("mixed", mixed), ("logits", target.lm_head(mixed))):
            outputs[f"{name}_{step}"] = value.detach().float().numpy()
        start += width
    return outputs


def _compile_fixture(ref, packed, target, cfg, tier):
    raw = _source_weights(cfg)
    calibration = ref.MTPCalibration()
    source = ref.Qwen4NativeMTP(raw, cfg, lambda x: x, observe=calibration)
    emb, hidden = _stimulus(cfg, 64, 194)
    source.step(emb, hidden, source.new_cache(), position=1, logits=False)
    ref.pack_mtp(raw, cfg, calibration, tier, packed, "synthetic-416")
    return _reference_outputs(ref, packed, target, cfg)


def _write_fixtures(destination):
    """Maintainer command: QWEN4_MTP_ORACLE=... python tests/test_qwen4_native_mtp.py --write-fixtures."""
    from runtime_cuda.qwen4 import Qwen4CUDAModel

    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=destination) as work:
        root = Path(work)
        whole, _, _ = _make_mini_qwen4_fixture(root, expert_formats=("lm4", "rtr2"))
        cfg = json.loads((whole / "config.json").read_text())["text_config"]
        target = Qwen4CUDAModel(whole, device="cpu")
        try:
            ref = _oracle()
            for tier in TIERS:
                pack = root / tier
                expected = _compile_fixture(ref, pack, target, cfg, tier)
                golden = root / "oracle.npz"
                np.savez_compressed(golden, **expected)
                with zipfile.ZipFile(destination / (tier + ".zip"), "w") as archive:
                    for member in [*sorted(pack.iterdir()), golden]:
                        archive_name = member.name if member == golden else tier + "/" + member.name
                        archive.writestr(zipfile.ZipInfo(archive_name), member.read_bytes(),
                                         compress_type=zipfile.ZIP_DEFLATED)
        finally:
            target.close()


class _NativeRuntimeTests:
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        whole, _, _ = _make_mini_qwen4_fixture(cls.root, expert_formats=("lm4", "rtr2"))
        cls.cfg = json.loads((whole / "config.json").read_text())["text_config"]
        cls.goldens = {}
        for tier in TIERS:
            with zipfile.ZipFile(FIXTURES / (tier + ".zip")) as archive:
                archive.extractall(cls.root / tier)
            with np.load(cls.root / tier / "oracle.npz", allow_pickle=False) as golden:
                cls.goldens[tier] = dict(golden)
        if cls.backend == "torch":
            from runtime_cuda.qwen4 import (
                Qwen4CUDAModel, Qwen4NativeMTPCUDA, load_qwen4_drafter_cuda, stream_qwen4_cuda,
            )
            from runtime_mlx.prompt_cache_disk import CudaPromptCache
            cls.model = Qwen4CUDAModel(whole, device="cpu", kv_mode="bf16")
            cls.native = Qwen4NativeMTPCUDA
            cls.load = staticmethod(load_qwen4_drafter_cuda)
            cls.stream = staticmethod(stream_qwen4_cuda)
            cls.prompt_cache = CudaPromptCache
        else:
            from runtime_mlx.qwen4 import (
                Qwen4MLXModel, Qwen4NativeMTPMLX, Qwen4PromptCache, load_qwen4_drafter_mlx, stream_qwen4,
            )
            cls.model = Qwen4MLXModel(whole, kv_mode="bf16")
            cls.native = Qwen4NativeMTPMLX
            cls.load = staticmethod(load_qwen4_drafter_mlx)
            cls.stream = staticmethod(stream_qwen4)
            cls.prompt_cache = Qwen4PromptCache
        cls.addClassCleanup(cls.model.close)

    def packed(self, tier):
        return self.root / tier / tier

    def floats(self, x):
        if self.backend == "torch":
            return x.detach().float().numpy()
        import mlx.core as mx
        return np.asarray(x.astype(mx.float32))

    def bf16(self, x):
        if self.backend == "torch":
            return torch.as_tensor(x).bfloat16()
        import mlx.core as mx
        return mx.array(np.asarray(x), dtype=mx.bfloat16)

    def ids(self, tokens):
        if self.backend == "torch":
            return torch.tensor([tokens])
        import mlx.core as mx
        return mx.array([tokens], dtype=mx.int32)

    def forward(self, tokens, **kwargs):
        apply = self.model.forward if self.backend == "torch" else self.model
        return apply(self.ids(tokens), **kwargs)

    def assert_oracle(self, drafter, expected):
        self.assertIs(drafter.embed, self.model.embed)
        self.assertIs(drafter.lm_head, self.model.lm_head)
        self.assertTrue(drafter.needs_wide_hidden)
        self.assertEqual(drafter.default_draft_steps, 3)
        cache = drafter.make_cache(max_seq=8)
        emb, hidden = _stimulus(self.cfg, sum(WIDTHS), 713)
        emb, hidden = (self.bf16(x.float().numpy()) for x in (emb, hidden))
        head_inputs = []
        apply_head = type(self.model.lm_head).__call__

        def capture_head(head, x):
            head_inputs.append(self.floats(x).copy())
            return apply_head(head, x)

        with patch.object(type(self.model.lm_head), "__call__", capture_head):
            wide = None
            start = 0
            for step, width in enumerate(WIDTHS):
                wide_input = hidden[:, start:start + width] if step < 2 else wide[:, -1:]
                scores, wide = drafter.step(emb[:, start:start + width], wide_input, kv_cache=cache, logits=True)
                self.assertEqual(len(head_inputs), step + 1)
                for name, actual in (("wide", self.floats(wide)), ("mixed", head_inputs[-1]),
                                     ("logits", self.floats(scores))):
                    golden = expected[f"{name}_{step}"]
                    self.assertEqual(actual.shape, golden.shape)
                    err = float(np.max(np.abs(actual - golden)))
                    self.assertLess(err, 0.02, f"step {step}, width {width}, {name}, max absolute error {err}")
                start += width
                self.assertEqual(cache.seen, start)

    def test_packed_reference_parity(self):
        for tier in TIERS:
            with self.subTest(tier=tier):
                packed = self.packed(tier)
                manifest = json.loads((packed / "manifest.json").read_bytes())
                self.assertNotIn("text_config", manifest)
                self.assertEqual(manifest["tier"], tier)
                for filename, receipt in manifest["files"].items():
                    content = (packed / filename).read_bytes()
                    self.assertEqual(hashlib.sha256(content).hexdigest(), receipt["sha256"])
                self.assert_oracle(self.native(packed, self.model), self.goldens[tier])

    @unittest.skipUnless(os.environ.get("QWEN4_MTP_ORACLE"), "set QWEN4_MTP_ORACLE to repeat live packing and parity")
    def test_live_compiler_and_reference(self):
        with tempfile.TemporaryDirectory() as work:
            # The reference compiler and the released compiler have identically named
            # Python modules. Load the external compiler in a fresh interpreter.
            subprocess.run([sys.executable, __file__, "--write-fixtures", work], check=True)
            root = Path(work)
            for tier in TIERS:
                with self.subTest(tier=tier):
                    with zipfile.ZipFile(root / (tier + ".zip")) as archive:
                        archive.extractall(root / tier)
                    with np.load(root / tier / "oracle.npz", allow_pickle=False) as expected:
                        self.assert_oracle(self.load(root / tier / tier, self.model), expected)

    def generate(self, ids, drafter=None, k=None, limit=15, **kw):
        stats = {}
        chunks = list(self.stream(self.model, ids, drafter=drafter, draft_steps=k, prefill_chunk=4,
                                  temp=0, eos_ids={-1}, max_tokens=limit, stats_out=stats, **kw))
        tokens = [token for chunk in chunks for token in chunk]
        self.assertEqual(len(tokens), limit)
        self.assertEqual(stats["decode_tokens"], limit - 1)
        return tokens, chunks, stats

    def test_speculative_greedy_and_prompt_cache(self):
        draft = self.load(self.packed("rtr3"), self.model)
        changed = PROMPT[:-1] + [171, 33, 14]
        expected = self.generate(PROMPT)[0]
        changed_expected = self.generate(changed)[0]
        def first_proposal(k, prefix=None):
            residual = []
            step = draft.step

            def observe(*args, **kwargs):
                scores, wide = step(*args, **kwargs)
                if kwargs.get("logits") is not False and not residual:
                    residual.append(self.floats(wide).copy())
                return scores, wide

            with patch.object(draft, "step", observe):
                tokens, _, stats = self.generate(changed, draft, k, prompt_cache=prefix)
            self.assertEqual(tokens, changed_expected)
            self.assertEqual(len(residual), 1)
            return stats, residual[0]

        _, fresh_residual = first_proposal(1)
        for k in (1, 3, 4, 5):
            with self.subTest(k=k):
                prefix = self.prompt_cache(max_entries=2, min_tokens=4)
                tokens, _, cold = self.generate(PROMPT, draft, k, prompt_cache=prefix)
                self.assertEqual(cold["prompt_cached_tokens"], 0)
                self.assertEqual(tokens, expected)
                hit, restored_residual = first_proposal(k, prefix)
                self.assertEqual(hit["prompt_cached_tokens"], len(PROMPT) - 1)
                np.testing.assert_allclose(restored_residual, fresh_residual, atol=0.02, rtol=0)

    def test_image_prompt_and_rotary_positions(self):
        draft = self.load(self.packed("rtr4"), self.model)
        pad = 249
        ids = [11, 12, 13] + [pad] * 8
        pos = np.array([[0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3],
                        [0, 1, 2, 3, 3, 3, 3, 4, 4, 4, 4],
                        [0, 1, 2, 3, 4, 5, 6, 3, 4, 5, 6]])
        images = self.bf16(np.random.default_rng(42).standard_normal((8, self.cfg["hidden_size"])))
        opts = dict(image_embeds=images, image_token_id=pad, position_ids_3d=pos, rope_delta=-4)
        # Observe the actual data passed across chunk boundaries, including the
        # first text-to-image pair, against a single full target forward pass.
        target_cache = self.model.make_cache(max_seq=32)
        dkv = draft.make_cache(max_seq=32)
        with patch.object(draft, "step", wraps=draft.step) as calls:
            self.model.prefill(ids, target_cache, drafter=draft, d_kv=dkv, chunk=4, **opts)
        pairs = calls.call_args_list
        self.assertEqual([call.args[0].shape[1] for call in pairs], [3, 4, 3])
        shifted_emb = np.concatenate([self.floats(c.args[0]) for c in pairs], axis=1)
        full_emb = self.floats(self.model.embed(self.ids(ids))).copy()
        full_emb[:, 3:] = self.floats(images)
        np.testing.assert_array_equal(shifted_emb, full_emb[:, 1:])
        _, full_hidden = self.forward(ids, return_wide_hidden=True, **opts)
        shifted_h = np.concatenate([self.floats(c.args[1]) for c in pairs], axis=1)
        np.testing.assert_allclose(shifted_h, self.floats(full_hidden[:, :-1]), rtol=0, atol=0.02)
        np.testing.assert_array_equal(np.concatenate([np.asarray(c.kwargs["position_ids_3d"]) for c in pairs], axis=1),
                                      pos[:, 1:])
        self.assertEqual((dkv.seen, dkv.rope_delta), (len(ids) - 1, -4))

        # Restoring and then supplying explicit T/H/W coordinates is an
        # independent check of continuation with the inherited image offset.
        restored = draft.make_cache(max_seq=32)
        restored.restore_from_snapshot(dkv.snapshot_cpu())
        self.assertEqual(restored.rope_delta, -4)
        extra = self.model.embed(self.ids([41, 88, 156]))
        hidden = full_hidden[:, -3:]
        explicit = np.tile(np.arange(len(ids) - 4, len(ids) - 1), (3, 1))
        actual = draft.step(extra, hidden, kv_cache=restored, logits=True)
        reference = draft.step(extra, hidden, kv_cache=dkv, position_ids_3d=explicit, logits=True)
        for out, wanted in zip(actual, reference):
            np.testing.assert_array_equal(self.floats(out), self.floats(wanted))

        expected = self.generate(ids, **opts)[0]
        for k in (1, 3, 4, 5):
            with self.subTest(k=k):
                tokens, _, _ = self.generate(ids, draft, k, **opts)
                self.assertEqual(tokens, expected)

    def test_full_partial_and_zero_acceptance(self):
        # The target, draft layers, packed weights, KV writes, target scores,
        # correction, and resynchronization are real. Only the proposal's token
        # choice is controlled so each rollback branch is guaranteed to occur.
        draft = self.load(self.packed("rtr3"), self.model)
        plain = self.generate(PROMPT, limit=28)[0]

        # Teacher-force the same accepted tokens one at a time. At each new
        # round the native residual must match this clean cache, even when the
        # previous verification discarded several speculative KV entries.
        target_cache = self.model.make_cache(max_seq=64)
        dkv = draft.make_cache(max_seq=64)
        _, h = self.model.prefill(PROMPT, target_cache, chunk=4, drafter=draft, d_kv=dkv)
        clean = []
        for token in plain:
            emb = self.model.embed(self.ids([token]))
            _, state = draft.step(emb, h, kv_cache=dkv, logits=False)
            clean.append(self.floats(state).copy())
            _, h = self.forward([token], cache=target_cache, return_wide_hidden=True)

        for requested in (None, 1, 3, 4, 5):
            with self.subTest(draft_steps=requested):
                k = 3 if requested is None else requested
                matches = [k, k // 2, 0, k]
                limit = 1 + sum(n + 1 for n in matches)
                groups, stats = [], {}
                call_step = draft.step
                proposal = 0

                def choose(x, hidden, kv_cache, **kw):
                    nonlocal proposal
                    slot = kv_cache.seen
                    result, wide = call_step(x, hidden, kv_cache=kv_cache, **kw)
                    if kw.get("logits") is False:
                        return result, wide  # normal prompt prefill or target-state resynchronization
                    emitted = sum(map(len, groups))
                    j = slot - (len(PROMPT) + emitted - 2)
                    self.assertTrue(0 <= j < k, f"out-of-sync proposal cache at slot {slot}")
                    if j == 0:
                        np.testing.assert_allclose(self.floats(wide), clean[emitted - 1], atol=0.02, rtol=0)
                    expected = plain[emitted + j]
                    keep = matches[len(groups) - 1]
                    proposal = expected if j < keep else (expected + 1) % self.cfg["vocab_size"]
                    if self.backend == "mlx":
                        # MLX chooses from the native head's vocabulary logits.
                        import mlx.core as mx
                        bump = mx.arange(result.shape[-1]) == proposal
                        result = result + bump * (2 * mx.max(mx.abs(result)) + 1)
                    return result, wide

                with ExitStack() as patches:
                    patches.enter_context(patch.object(draft, "step", choose))
                    if self.backend == "torch":
                        # CUDA takes the argmax directly from the shared packed head.
                        patches.enter_context(patch.object(self.model.lm_head, "argmax_t1", lambda h: proposal))
                    stream = self.stream(self.model, PROMPT, drafter=draft, draft_steps=requested, prefill_chunk=4,
                                         max_tokens=limit, eos_ids={-1}, stats_out=stats)
                    for chunk in stream:
                        groups.append(chunk)
                self.assertEqual([len(g) for g in groups], [1] + [n + 1 for n in matches])
                self.assertEqual([t for g in groups for t in g], plain[:limit])
                self.assertEqual(stats["decode_tokens"], limit - 1)
                self.assertEqual(stats["tokens_per_check"], (limit - 1) / len(matches))

    def test_native_cache_rewinds_and_snapshots_across_group_boundary(self):
        draft = self.load(self.packed("rtr4"), self.model)
        reference, proposed, restored = (draft.make_cache(max_seq=8) for _ in range(3))
        emb, hidden = _stimulus(self.cfg, 28, 881)
        emb, hidden = (self.bf16(x.float().numpy()) for x in (emb, hidden))
        # The candidates overwrite both the end of one raw-key ring and its
        # beginning. Replacing five rejected proposals completes two new groups.
        def step(cache, start, stop):
            return draft.step(emb[:, start:stop], hidden[:, start:stop], kv_cache=cache, logits=True)

        for cache in (reference, proposed):
            step(cache, 0, 13)
            cache.last_hidden = hidden[:, 12:13]
        snapshot = proposed.snapshot_cpu()
        step(proposed, 13, 18)
        proposed.truncate(13)
        restored.restore_from_snapshot(snapshot)
        self.assertEqual(proposed.seen, 13)
        self.assertEqual(restored.seen, 13)
        np.testing.assert_array_equal(self.floats(restored.last_hidden), self.floats(hidden[:, 12:13]))
        for cache in (reference, proposed, restored):
            cache.ensure_capacity(32)
        for start, end in ((20, 21), (21, 24), (24, 28)):
            expected = step(reference, start, end)
            for cache in (proposed, restored):
                for actual, wanted in zip(step(cache, start, end), expected):
                    np.testing.assert_array_equal(self.floats(actual), self.floats(wanted))


class TorchNativeTests(_NativeRuntimeTests, unittest.TestCase):
    backend = "torch"

    def test_graph_indexed_verifier_crosses_raw_key_ring(self):
        # Start three keys into a compression group. A six-token verify block
        # can overwrite the oldest member before its pooled key is computed.
        model = self.model
        prefix = PROMPT + [47, 21]
        run = model._run_core_body

        def device_positions(x, ple, cache, **kwargs):
            kwargs["pos_t"] = torch.arange(cache.seen_tokens, cache.seen_tokens + x.shape[1])
            return run(x, ple, cache, **kwargs)

        for width in (5, 6):
            with self.subTest(width=width):
                indexed, eager = [model.make_cache(max_seq=48) for _ in range(2)]
                for cache in (indexed, eager):
                    model.prefill(prefix, cache, chunk=6)
                ids = self.ids([201, 88, 4, 17, 151, 9][:width])
                outputs = model.forward(ids, cache=eager, record_hist=True, return_wide_hidden=True)
                with patch.object(model, "_run_core_body", device_positions):
                    device_outputs = model.forward(ids, cache=indexed, record_hist=True, return_wide_hidden=True)
                for actual, expected in zip(device_outputs, outputs):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                snap = indexed.snapshot_cpu()
                for key, tensor in eager.snapshot_cpu().items():
                    torch.testing.assert_close(snap[key], tensor, rtol=0, atol=0, msg=lambda msg: f"{key}: {msg}")

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                         "CUDA graph capture requires NVIDIA hardware and Triton")
    def test_cuda_graph_replay_native_step_and_wide_target_verification(self):
        from runtime_cuda.qwen4 import Qwen4CUDAModel

        target = Qwen4CUDAModel(self.model.packed_dir, device="cuda", kv_mode="bf16")
        self.addCleanup(target.close)
        draft = self.load(self.packed("rtr3"), target)
        graph, eager = [draft.make_cache(max_seq=48) for _ in range(2)]
        emb, hidden = (x.cuda() for x in _stimulus(self.cfg, 20, 230))
        for cache in (graph, eager):
            draft.step(emb[:, :13], hidden[:, :13], kv_cache=cache, logits=False, use_cuda_graph=False)
            cache.rope_delta = -4
        first = None
        for t in range(13, 20):
            args = (emb[:, t:t+1], hidden[:, t:t+1])
            expect = draft.step(*args, kv_cache=eager, logits=True, use_cuda_graph=False)
            actual = draft.step(*args, kv_cache=graph, logits=True, use_cuda_graph=True)
            for out, wanted in zip(actual, expect):
                torch.testing.assert_close(out, wanted, rtol=0, atol=0.02)
            self.assertEqual(len(graph._cg_map), 1)
            capture = next(iter(graph._cg_map.values()))[0]
            if first is None:
                first = capture
            self.assertIs(capture, first)

        for width in (5, 6):
            with self.subTest(target_width=width):
                graph, eager = [target.make_cache(max_seq=48) for _ in range(2)]
                for cache in (graph, eager):
                    target.prefill(PROMPT + [47, 21], cache)
                captures = []
                for t in range(3):
                    ids = torch.arange(5 + t * width, 5 + (t + 1) * width)[None]
                    expected = target.forward(ids, cache=eager, record_hist=True,
                                              return_wide_hidden=True, use_cuda_graph=False)
                    outputs = target.forward(ids, cache=graph, record_hist=True,
                                             return_wide_hidden=True, use_cuda_graph=True)
                    for out, wanted in zip(outputs, expected):
                        torch.testing.assert_close(out, wanted, rtol=0, atol=0.02)
                    self.assertEqual(len(graph._cg_map), 1)
                    captures.append(next(iter(graph._cg_map.values()))[0])
                self.assertTrue(all(capture is captures[0] for capture in captures))

    def test_target_rollback_at_all_verifier_widths(self):
        # The committed snapshot covers the complete recurrent and convolution
        # state, PLE n-gram context, and all valid raw, pooled and ordinary KV.
        model = self.model
        cache = model.make_cache(max_seq=48)
        model.prefill(PROMPT, cache, chunk=6)
        prefix = cache.snapshot_cpu()
        proposals = [101, 5, 13, 27, 45, 165]
        follow = [173, 9, 44, 2, 25]
        for width in range(2, 7):
            for keep in range(1, width + 1):
                with self.subTest(verify_width=width, kept=keep):
                    cache.restore_from_snapshot(prefix)
                    reference = model.make_cache(max_seq=48)
                    reference.restore_from_snapshot(prefix)
                    ctx = {key: value.copy() for key, value in cache.ple_ctx.items()}
                    cache.ensure_verify_buffers(6)
                    verify = model.forward(torch.tensor([proposals[:width]]), cache=cache, record_hist=True)
                    cache.rollback_verify(keep, len(PROMPT), ctx, proposals[:keep])
                    for j, token in enumerate(proposals[:keep]):
                        single = model.forward(torch.tensor([[token]]), cache=reference)
                        torch.testing.assert_close(verify[:, j:j+1], single, rtol=0, atol=0)
                    committed = cache.snapshot_cpu()
                    wanted = reference.snapshot_cpu()
                    self.assertEqual(committed.keys(), wanted.keys())
                    for token in follow:
                        x = torch.tensor([[token]])
                        torch.testing.assert_close(model.forward(x, cache=cache), model.forward(x, cache=reference),
                                                   rtol=0, atol=0)
                    for key in committed:
                        torch.testing.assert_close(committed[key], wanted[key], rtol=0, atol=0,
                                                   msg=lambda msg: f"{key}: {msg}")


@unittest.skipUnless(importlib.util.find_spec("mlx"), "MLX is unavailable on this interpreter")
class MetalNativeTests(_NativeRuntimeTests, unittest.TestCase):
    backend = "mlx"


if __name__ == "__main__":
    if sys.argv[1:2] == ["--write-fixtures"]:
        _write_fixtures(Path(sys.argv[2]) if len(sys.argv) > 2 else FIXTURES)
    else:
        unittest.main()
