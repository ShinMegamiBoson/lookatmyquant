"""Bitwise checks against the original Qwen4 projections and cache updates."""

import zipfile
from unittest.mock import patch

import numpy as np
import pytest
import torch
from test_qwen4_native_mtp import FIXTURES, PROMPT
from test_qwen4_runtime import _make_mini_qwen4_fixture
from test_qwen4_streaming_embeddings import _write_dense

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("requires Metal", allow_module_level=True)

from runtime_cuda.format_metadata import FMT_ID, rtr_wpr
from runtime_cuda.qwen4.codec import PLETableReader
from runtime_mlx.inkling.fast_kernels import UnifiedMoESide, build_fast_luts
from runtime_mlx.qwen4 import decode
from runtime_mlx.qwen4 import model as q4
from runtime_mlx.qwen4.mtp import Qwen4NativeMTPMLX


@pytest.fixture
def pack(tmp_path):
    with torch.random.fork_rng(devices=[]):
        whole, _, _ = _make_mini_qwen4_fixture(tmp_path, expert_formats=("lm4", "rtr2"))
    return whole


def test_ple_budget_and_eviction(pack):
    warm = q4.Qwen4MLXModel(pack)
    cold = q4.Qwen4MLXModel(pack, ple_ram_mb=0.0)
    try:
        reader = warm.ple_reader
        assert reader.ple_ram_budget_bytes == 256_000_000 and reader.pinned_bytes > 0
        assert cold.ple_reader.ple_ram_budget_bytes == cold.ple_reader.pinned_bytes == 0
        ids = mx.array([[40, 107, 49, 107, 49]])
        expected = cold(ids)
        with patch.object(PLETableReader, "lookup_rows", wraps=PLETableReader.lookup_rows.__get__(reader)) as load:
            for _ in range(2):
                assert mx.array_equal(warm(ids), expected).item()
            assert load.call_count == 1
        assert reader.disk_reads == 0 and cold.ple_reader.disk_reads > 0
        reader._rows.clear()
        reader._capacity = 2
        reader.lookup_rows([0, 1])
        reader.lookup_rows([0])
        reader.lookup_rows([2])
        assert list(reader._rows) == [0, 2]
    finally:
        cold.close()
        warm.close()


@pytest.fixture
def large_device(monkeypatch):
    monkeypatch.delenv("LAMQ_DISABLE_QWEN4_GPU_EMBED", raising=False)
    info = mx.device_info()
    info.update(memory_size=128 << 30, max_recommended_working_set_size=100 << 30)
    monkeypatch.setattr(mx, "device_info", lambda: info)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_device_dense_permutation_and_opt_out(tmp_path, dtype, large_device, monkeypatch):
    _write_dense(tmp_path, dtype, np.roll(np.arange(17, dtype=np.int32), 3), 64)
    emb = q4.PackedQwen4EmbedMLX(tmp_path, {})
    try:
        with patch.dict(mx.device_info(), memory_size=16 << 30):
            assert not emb.enable_gpu()
        monkeypatch.setenv("LAMQ_DISABLE_QWEN4_GPU_EMBED", "1")
        assert not emb.enable_gpu()
        monkeypatch.delenv("LAMQ_DISABLE_QWEN4_GPU_EMBED")
        assert emb.enable_gpu()
        ids = np.array([[0, 16, 3], [1, 6, 6]])
        assert mx.array_equal(emb.lookup_gpu(mx.array(ids)), emb.lookup_np(ids)).item()
    finally:
        emb.close()
    assert emb._gpu is None


def test_device_mixed_embedding(large_device):
    rng = np.random.default_rng(4)
    emb = q4.PackedQwen4EmbedMLX.__new__(q4.PackedQwen4EmbedMLX)
    emb._stream = emb._gpu = None
    d = emb.D = 2048
    emb.buckets = [{"fmt": "fp16", "dense": rng.standard_normal((3, d), dtype=np.float32)}]
    for fmt in ("rtr2", "rtr3", "rtr2p75", "lm4", "lm5", "lm6", "lm8"):
        trellis = fmt.startswith("rtr")
        width = rtr_wpr(d, fmt) * 4 if trellis else d * int(fmt[2:]) // 8
        raw = rng.integers(256, size=(3, width), dtype=np.uint8)
        emb.buckets.append({
            "fmt": fmt, "codes": raw.view(np.int32) if trellis else raw,
            "scales": rng.uniform(0.01, 0.3, 3).astype(np.float16),
            "lut": rng.standard_normal(4096 if trellis else 1 << int(fmt[2:]), dtype=np.float32),
            "s_in": rng.choice([-1, 1], d).astype(np.float32),
        })
    emb.V = len(emb.buckets) * 3
    emb.row_to_bucket = np.arange(emb.V) % len(emb.buckets)
    emb.row_to_local = np.arange(emb.V) // len(emb.buckets)
    ids = rng.permutation(emb.V).reshape(2, -1)
    assert emb.enable_gpu()
    assert mx.array_equal(emb.lookup_gpu(mx.array(ids)), emb.lookup_np(ids)).item()


def test_native_draft_uses_one_host_read(pack, large_device, monkeypatch):
    with zipfile.ZipFile(FIXTURES / "rtr3.zip") as archive:
        archive.extractall(pack.parent)
    model = q4.Qwen4MLXModel(pack)
    try:
        drafter = Qwen4NativeMTPMLX(pack.parent / "rtr3", model)

        def generate():
            return list(q4.stream_qwen4(model, PROMPT, max_tokens=9, eos_ids={-1},
                                        drafter=drafter, draft_steps=3))

        monkeypatch.setenv("LAMQ_DISABLE_QWEN4_GPU_EMBED", "1")
        expected = generate()
        monkeypatch.delenv("LAMQ_DISABLE_QWEN4_GPU_EMBED")
        with patch.object(model.embed, "lookup_gpu", wraps=model.embed.lookup_gpu) as lookup, \
             patch.object(mx, "eval", wraps=mx.eval) as evaluate:
            assert generate() == expected
        assert lookup.call_count >= 3
        assert not any(len(c.args) == 2 and isinstance(c.args[0], mx.array) and c.args[0].ndim == 0
                       for c in evaluate.call_args_list)
        model.is_split = True
        with patch.object(model.embed, "enable_gpu", side_effect=AssertionError("split GPU lookup")):
            assert generate() == expected
    finally:
        model.close()


@pytest.mark.parametrize("length", [1, 2, 3, 4])
def test_short_expert_plan_and_rotations(length):
    rng = np.random.default_rng(827)
    ids = np.array([[0, 255, 23, 13, 6, 8, 12, 30], [0, 3, 6, 9, 13, 15, 18, 255],
                    [1, 12, 255, 23, 6, 8, 3, 0], [0, 2, 8, 19, 30, 1, 5, 6]])[:length]
    flat = mx.array(ids.flatten(), mx.uint32)
    plan = decode.verify_plan(flat) if length > 1 else None
    if plan is not None:
        assert plan[0].item() == np.unique(ids).size
    x = mx.array(rng.standard_normal((length, 2048)), mx.bfloat16)
    s = mx.array(rng.choice([-1, 1], (3, 2048)), mx.float32)
    rotated = decode.rotate_inputs(x, s)
    expected = mx.stack([q4._rot_apply_vec(x, row, out_half=True) for row in s])
    assert mx.array_equal(rotated, expected).item()
    fmt = "rtr2p75"
    fid = FMT_ID[fmt]
    fast = build_fast_luts({fmt: mx.array(rng.normal(size=4096), mx.float16)})
    inp = rotated[0]
    for n, m, div in [(2048, 1024, 8), (512, 2048, 1)]:
        codes = rng.integers(2**32, size=(3, m, rtr_wpr(n, fmt)), dtype=np.uint32)
        scales = rng.uniform(0.01, 0.05, (3, m)).astype(np.float16)
        side = UnifiedMoESide([(fid, codes, scales, None, None)], mx.full((256,), fid, mx.int32),
                              mx.arange(256, dtype=mx.uint32) % 3, m, n, fast)
        actual = decode.project(side, inp, flat, div, plan)
        assert mx.array_equal(actual, side(inp, flat, x_div=div)).item()
        if div == 8:
            signs = mx.array(rng.choice([-1, 1], (256, 512)), mx.int8)
            mid = decode.routed_swiglu(actual, signs, flat)
            ref = q4._qwen4_swiglu_rht512(actual.astype(mx.bfloat16), signs[flat])
            assert mx.array_equal(mid, ref).item()
            inp = mid


@pytest.mark.parametrize("length", [1, 2, 3, 4])
def test_gdn_fused_history_and_rewind(length):
    rng = np.random.default_rng(79)

    def rand(*shape, dtype=mx.bfloat16):
        return mx.array(rng.standard_normal(shape, dtype=np.float32), dtype)

    cfg = q4.Qwen4Config.from_dict({})
    layer = q4.Qwen4DecoderLayerMLX.__new__(q4.Qwen4DecoderLayerMLX)
    layer.cfg, layer.layer_idx, layer._training_mode = cfg, 0, False
    layer._gate_loras = ([], [])
    layer.in_proj_ab = rand(64, 2048) * 0.01
    layer.conv_w = rand(4, 8192, dtype=mx.float32)
    layer.gdn_norm_w = rand(128)
    layer.A_exp_neg = -mx.exp(rand(32, dtype=mx.float32))
    layer.dt_bias = rand(32, dtype=mx.float32)
    qkv, z = rand(1, length, 8192), rand(1, length, 4096)
    layer.qkvz_fused = lambda x: (qkv, z)
    layer.out_proj = lambda x: x
    x = rand(1, length, 2048)
    c = q4.Qwen4CacheMLX(cfg)
    c.gdn_conv[0] = rand(1, 3, 8192)
    c.gdn_rec[0] = rand(1, 32, 128, 128, dtype=mx.float32)
    ref = q4.Qwen4CacheMLX(cfg)
    ref.gdn_conv[0], ref.gdn_rec[0] = c.gdn_conv[0], c.gdn_rec[0]
    actual = layer._run_gdn(x, c, record_hist=True)
    assert q4.gdn.can_fuse(cfg, x, True)
    with patch.object(q4.gdn, "can_fuse", return_value=False):
        expected = layer._run_gdn(x, ref, record_hist=True)
    assert mx.array_equal(actual, expected).item()
    for hist in ("gdn_conv_hist", "gdn_rec_hist"):
        for a, b in zip(getattr(c, hist)[0], getattr(ref, hist)[0], strict=True):
            assert mx.array_equal(a, b).item()
    c.rollback_verify(1, 0)
    assert mx.array_equal(c.gdn_rec[0], ref.gdn_rec_hist[0][0]).item()
    assert mx.array_equal(c.gdn_conv[0], ref.gdn_conv_hist[0][0]).item()


@pytest.mark.parametrize("with_drafter", [False, True])
def test_last_layer_prefill_exact(pack, monkeypatch, with_drafter):
    model = q4.Qwen4MLXModel(pack)
    draft = q4.Qwen4DrafterMLX(pack.parent / "qwen4_drafter") if with_drafter else None
    layer = model.layers[-1]
    prompt = np.arange(391) % 200 + 10  # Split compressed groups across two chunk boundaries.

    def run(disabled):
        monkeypatch.setenv("LAMQ_DISABLE_LAST_LAYER_ELISION", str(int(disabled)))
        cache = model.make_cache(400)
        kv = draft.make_cache(400) if draft else None
        with patch.object(layer, "_finish_layer", wraps=layer._finish_layer) as finish:
            logits, hidden = model.prefill(prompt, cache, chunk=131, drafter=draft, d_kv=kv)
            rows = [call.args[0].shape[1] for call in finish.call_args_list]
            assert rows == ([131, 131, 129] if disabled or draft else [128])
        outputs = [logits, hidden]
        if draft:
            assert kv.seen == len(prompt) - 1
            outputs.extend([kv.last_hidden, *kv.k, *kv.v])
        for _ in range(4):
            logits = model(mx.argmax(logits, -1).astype(mx.int32), cache)
            outputs.append(logits)
        assert cache.seen_tokens == len(prompt) + 4
        cache.materialize(*outputs)
        return outputs, cache

    try:
        original, a = run(True)
        optimized, b = run(False)
        for left, right in zip(original, optimized, strict=True):
            assert mx.max(mx.abs(left.astype(mx.float32) - right.astype(mx.float32))).item() == 0
        for name in (*a._kv_names, "gdn_conv", "gdn_rec", "qsa_k_raw", "qsa_k_cmp", "ple_conv", "ple_ctx"):
            left, right = getattr(a, name), getattr(b, name)
            assert left.keys() == right.keys()
            for i, value in left.items():
                if isinstance(value, mx.array):
                    assert mx.array_equal(value, right[i]).item(), (name, i)
                else:
                    np.testing.assert_array_equal(value, right[i])
    finally:
        model.close()


def test_last_layer_prefill_guards(pack, monkeypatch):
    monkeypatch.delenv("LAMQ_DISABLE_LAST_LAYER_ELISION", raising=False)
    model = q4.Qwen4MLXModel(pack)
    ids = mx.array([[10, 20, 30]])
    layer = model.layers[-1]
    try:
        # A large custom chunk must keep its original matrix reduction.
        with patch.object(layer, "_finish_layer", wraps=layer._finish_layer) as finish:
            model.prefill(np.arange(1024) % 200, model.make_cache(1024), chunk=1024)
            assert finish.call_args.args[0].shape[1] == 1024
        for kwargs in ({"logits_mode": "all"}, {"return_hidden": True},
                       {"return_wide_hidden": True}, {"record_hist": True}, {"cache": None}):
            # Cache-only chunks are eligible even at short verification lengths.
            options = {"logits_mode": "none", "cache": model.make_cache(64), **kwargs}
            with patch.object(layer, "_finish_layer", wraps=layer._finish_layer) as finish:
                mx.eval(model(ids, **options))
                assert finish.call_args.args[0].shape[1] == ids.shape[1]
        model.set_training_mode(True)
        with patch.object(layer, "_finish_layer", wraps=layer._finish_layer) as finish:
            mx.eval(model(ids, model.make_cache(64), logits_mode="none"))
            assert finish.call_args.args[0].shape[1] == ids.shape[1]
    finally:
        model.close()
