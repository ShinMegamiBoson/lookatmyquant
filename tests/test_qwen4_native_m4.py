"""Exercise the actual Metal 4 queue with an in-memory Qwen4 pack."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from runtime_cuda.qwen4.codec import FMT_TO_ID

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(
    mx.default_device() != mx.gpu
    or mx.device_info().get("architecture") != "applegpu_g17s"
    or mx.device_info()["memory_size"] < 48 * 1024**3
    or mx.__version__ != "0.32.4",
    reason="Requires the M5 Metal 4 pipelines and matching MLX metallib",
)


def _pack(root, *, on_disk=False):
    from runtime_mlx.qwen4 import model as q
    from runtime_mlx.qwen4.mtp import Qwen4NativeMTPMLX

    rng = np.random.default_rng(52)
    mtp = root / "mtp"
    mtp.mkdir()
    vocab = 512
    tensors = {}

    def metadata(directory, name, **data):
        (directory / (name + ".json")).write_text(json.dumps(data))

    def weights(*shape):
        return mx.array(
            rng.standard_normal(shape, dtype=np.float32) * (0.8 / np.sqrt(shape[-1])), mx.bfloat16
        )

    def words(*shape):
        return mx.array(rng.integers(-(2**31), 2**31, shape, dtype=np.int32))

    def signs(n):
        return mx.array(rng.integers(0, 2, n, dtype=np.int8) * 2 - 1)

    def packed(m, n):
        return {"codes": words(m, n // 8), "scales": mx.full((m,), 0.02, mx.float16), "s_in": signs(n)}

    def layer(i, full, draft=False):
        path = mtp if draft else root
        pref = "mtp" if draft else "model.language_model"
        steering = tensors[path / "steering.safetensors"]
        data = tensors[path / f"layer_{i:02d}_packed.safetensors"] = {}
        linears = {}

        def linear(key, m, n, dense=False):
            linears[key] = {"shape": [m, n], "fmt": "fp16" if dense else "rtr4"}
            for field, value in ({"dense": weights(m, n)} if dense else packed(m, n)).items():
                data[f"lin.{key}.{field}"] = value

        def steer(key, *shape):
            steering[f"{pref}.layers.{i}.{key}"] = weights(*shape)

        for sub in ("attn_hyper_connection", "mlp_hyper_connection"):
            linear(sub + ".input_mix_weight_down", 256, 8192)
            linear(sub + ".input_mix_weight_up", 8192, 256)
            steer(sub + ".hc_norm.weight", 8192)
            steer(sub + ".block_inject_weight.weight", 4, 8192)
        steer("mlp.gate.weight", 256, 2048)
        steer("mlp.shared_expert_gate.weight", 1, 2048)
        for name in ("gate", "up"):
            linear(f"mlp.shared_expert.{name}_proj", 512, 2048)
        linear("mlp.shared_expert.down_proj", 2048, 512)
        if full:
            linear("self_attn.q_proj", 8192, 2048)
            linear("self_attn.o_proj", 2048, 4096)
            for name in ("k", "v"):
                if draft:
                    steer(f"self_attn.{name}_proj.weight", 512, 2048)
                else:
                    linear(f"self_attn.{name}_proj", 512, 2048, True)
            for name in ("q", "k"):
                steer(f"self_attn.{name}_norm.weight", 256)
                steer(f"self_attn.indexer.{name}_layernorm.weight", 128)
            steer("self_attn.indexer.index_qk_proj.weight", 640, 2048)
        else:
            linear("linear_attn.in_proj_qkv", 8192, 2048)
            linear("linear_attn.in_proj_z", 4096, 2048)
            linear("linear_attn.out_proj", 2048, 4096)
            for name in ("a", "b"):
                steer(f"linear_attn.in_proj_{name}.weight", 32, 2048)
            steer("linear_attn.A_log", 32)
            steer("linear_attn.dt_bias", 32)
            steer("linear_attn.conv1d.weight", 8192, 1, 4)
            steer("linear_attn.norm.weight", 128)
            linear("ple.key_proj", 8192, 2048)
            linear("ple.value_proj", 2048, 2048, True)
            for name in ("query", "key", "conv"):
                steer(f"ple.norm_{name}.weight", 8192)
            steer("ple.conv1d.weight", 8192, 1, 4)
            base = f"{pref}.layers.{i}.ple.ple_embedding."
            steering[base + "layer_multipliers"] = mx.array([37, 19, 7])
            steering[base + "ngram_heads_vocab_sizes"] = mx.full((16,), 127, mx.int32)
            steering[base + "ngram_heads_offsets"] = mx.arange(16) * 127

        # Retain the entire router, sharing four physical slots to keep this
        # test small. The target and drafter use different expert kernels.
        experts = {"num_experts": 256, "hidden_size": 2048, "intermediate_size": 512}
        fmt, bits = ("rtr3", 3) if draft else ("rtr2p5", 2.5)
        for side, m, n in (("gu", 1024, 2048), ("dn", 2048, 512)):
            tag = f"exp.{side}."
            experts[side + "_formats"] = {fmt: {"count": 4, "out_rot": False}}
            data[tag + "fmt"] = mx.full((256,), FMT_TO_ID[fmt], mx.uint8)
            data[tag + "slot"] = mx.arange(256) % 4
            data[tag + fmt + ".codes"] = words(4, m, int(n * bits / 32))
            data[tag + fmt + ".scales"] = mx.full((4, m), 0.025, mx.float16)
        data["exp.gu.s_in"] = signs(2048)
        data[f"exp.dn.{fmt}.s_in_bits"] = words(4, 16).view(mx.uint8)
        metadata(path, f"layer_{i:02d}_meta", linears=linears, experts=experts)

    for directory, prefix in [(root, "model.language_model"), (mtp, "mtp")]:
        tensors[directory / "luts.safetensors"] = {
            k: mx.array(rng.standard_normal(4096, dtype=np.float32)) for k in ("rtr2p5", "rtr3", "rtr4")
        }
        tensors[directory / "steering.safetensors"] = {
            prefix + ".hyper_connection_mixer.hc_norm.weight": weights(8192),
            prefix + ".hyper_connection_mixer.input_mix_weight_down.weight": weights(256, 8192),
            prefix + ".hyper_connection_mixer.input_mix_weight_up.weight": weights(8192, 256),
        }
    for key in ("embedding", "hidden"):
        steer = tensors[mtp / "steering.safetensors"]
        steer[f"mtp.fc_{key}.weight"] = weights(2048, 2048)
        steer[f"mtp.pre_fc_norm_{key}.weight"] = weights(8192 if key == "hidden" else 2048)
    layer(0, False)
    layer(1, True)
    layer(2, False)  # A second recurrent layer forces nonzero offsets in shared state slabs.
    layer(0, True, True)
    metadata(root, "manifest", format="qwen4-packed-1")
    metadata(
        root,
        "config",
        vocab_size=vocab,
        num_hidden_layers=3,
        full_attention_interval=2,
        ple_layer_ids=[1],
        eos_token_id=511,
    )
    metadata(
        root,
        "head_meta",
        shape=[vocab, 2048],
        buckets=[{"bucket": 0, "rows": 256, "fmt": "fp16"}, {"bucket": 1, "rows": 256, "fmt": "rtr4"}],
    )
    metadata(root, "embed_meta", shape=[vocab, 2048], buckets=[{"bucket": 0, "rows": vocab, "fmt": "fp16"}])
    tensors[root / "head_packed.safetensors"] = {
        "b0.rows": mx.arange(0, vocab, 2),
        "b0.dense": weights(256, 2048),
        "b1.rows": mx.arange(1, vocab, 2),
        **{"b1." + k: v for k, v in packed(256, 2048).items()},
    }
    emb = weights(vocab, 2048)
    tensors[root / "embed_packed.safetensors"] = {"b0.dense": emb}
    rows = np.array(emb.astype(mx.float32))
    stream = SimpleNamespace(local_rows=None, lookup=lambda ids: rows[ids], close=lambda: None)
    table = rng.standard_normal((16 * 127, 128), dtype=np.float32)
    reader = SimpleNamespace(lookup_rows=lambda ids: table[ids], close=lambda: None)
    if on_disk:
        for path, data in tensors.items():
            mx.save_safetensors(str(path), data)
        with (
            patch.object(q, "resolve_ple_table_dir", return_value=root),
            patch.object(q, "PLETableReader", return_value=reader),
        ):
            model = q.Qwen4MLXModel(root)
            drafter = Qwen4NativeMTPMLX(mtp, model)
        return model, drafter
    with (
        patch.object(mx, "load", side_effect=lambda path: tensors[Path(path)]),
        patch.object(q.StreamingEmbedding, "open_if_dense", return_value=stream),
        patch.object(q, "resolve_ple_table_dir", return_value=root),
        patch.object(q, "PLETableReader", return_value=reader),
    ):
        model = q.Qwen4MLXModel(root)
        drafter = Qwen4NativeMTPMLX(mtp, model)
        model.embed.enable_gpu()
    return model, drafter


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    model, drafter = _pack(tmp_path_factory.mktemp("native_m4"))
    try:
        yield model, drafter
    finally:
        model.close()


def _step(m, c, ids, **kw):
    y = m(mx.array([ids]), cache=c, return_wide_hidden=True, **kw)
    c.materialize(y)
    return y


def _equal(x, y):
    np.testing.assert_array_equal(np.array(x.astype(mx.float32)), np.array(y.astype(mx.float32)))


def test_native_decode_verify_restore(pack, monkeypatch):
    m, _ = pack

    def run():
        cache = m.make_cache(64)
        _step(m, cache, [10, 42, 9, 7, 4])
        snap = cache.snapshot_cpu()
        rows = []
        for t in (1, 4, 2, 3):
            pos = cache.seen_tokens
            block = _step(m, cache, list(range(17, 17 + t)), record_hist=t > 1)
            rows.extend(block)
            if t > 1:
                cache.rollback_verify(t - 1, pos)
            rows.extend(_step(m, cache, [int(mx.argmax(block[0][0, 0]).item())]))
        cache.restore_from_snapshot(snap)
        rows.extend(_step(m, cache, [17]))
        _equal(rows[0], rows[-2])
        return rows + [cache.gdn_rec[0], cache.qsa_k_raw[1], cache.ple_conv[0]]

    monkeypatch.setenv("LAMQ_DISABLE_NATIVE_M4", "1")
    expected = run()
    before = m._native_m4.device.submissions if m._native_m4 else 0
    monkeypatch.delenv("LAMQ_DISABLE_NATIVE_M4")
    actual = run()
    assert m._native_m4_error is None
    assert m._native_m4.device.submissions == before + 9
    for x, y in zip(actual, expected, strict=True):
        _equal(x, y)


def test_residency_across_decode_and_rewind(pack, monkeypatch):
    from runtime_mlx.qwen4.native_m4 import try_draft

    m, d = pack
    monkeypatch.delenv("LAMQ_DISABLE_NATIVE_M4", raising=False)
    c = m.make_cache(64)
    _step(m, c, [4, 12, 30, 21, 6])
    for token in range(7, 12):
        _step(m, c, [token])
    dev = m._native_m4.device
    before, submitted = dev.residency(), dev.submissions
    for token in range(12, 24):
        _step(m, c, [token])
    assert dev.submissions == submitted + 12
    assert dev.residency() == before

    snap = c.snapshot_cpu()
    logits, hidden = _step(m, c, [31])
    expected = np.array(logits)
    pos = c.seen_tokens
    _, verified = _step(m, c, [32, 33, 34, 35], record_hist=True)
    c.rollback_verify(2, pos)
    if m.embed._dense_gpu is not None:
        assert try_draft(m, d, d.make_cache(64), 36, verified[:, 1:2], 3) is not None
    resumed, _ = _step(m, c, [36])
    for token in range(40, 51):
        _step(m, c, [token])
    c.restore_from_snapshot(snap)
    restored, wide = _step(m, c, [31])
    np.testing.assert_array_equal(np.array(restored), expected)
    _equal(logits, restored)
    _equal(hidden, wide)
    _step(m, c, [32, 33])
    _equal(resumed, _step(m, c, [36])[0])
    assert m._native_m4_error is None


def test_native_ngram_boundaries_and_growth(pack, monkeypatch):
    m, _ = pack
    eos = m.config.eos_token_id

    def run():
        c = m.make_cache(64)
        _step(m, c, [17] * (c.cap - 5) + [4, 19, eos, 5])
        first = _step(m, c, [eos])
        _step(m, c, [8])
        second = _step(m, c, [4, eos, 4, 2])
        return *first, *second, c.ple_conv[0]

    monkeypatch.setenv("LAMQ_DISABLE_NATIVE_M4", "1")
    expected = run()
    monkeypatch.delenv("LAMQ_DISABLE_NATIVE_M4")
    for x, y in zip(run(), expected, strict=True):
        _equal(x, y)
    assert m._native_m4_error is None


def test_alternating_draft_residency_and_snapshot(pack, monkeypatch):
    from runtime_mlx.qwen4.native_m4 import try_draft

    m, d = pack
    if m.embed._dense_gpu is None:
        pytest.skip("GPU embeddings require 64 GiB")
    monkeypatch.delenv("LAMQ_DISABLE_NATIVE_M4", raising=False)
    c, dc = m.make_cache(64), d.make_cache(64)

    def alternate(token):
        _, h = _step(m, c, [token])
        try_draft(m, d, dc, token, h, 3)
        return h

    for token in range(3, 7):
        alternate(token)
    dev = m._native_m4.device
    commits, submitted = dev.residency()["transient_commits"], dev.submissions
    for token in range(7, 12):
        h = alternate(token)
    assert dev.submissions == submitted + 10
    assert dev.residency()["transient_commits"] == commits

    snap = dc.snapshot_cpu()
    ids, logits, _ = try_draft(m, d, dc, 81, h, 3)
    dc.truncate(snap["seen_tokens"] - 10)
    for token in range(60, 64):
        try_draft(m, d, dc, token, h, 3)
    dc.restore_from_snapshot(snap)
    again, restored, _ = try_draft(m, d, dc, 81, h, 3)
    assert ids == again
    _equal(logits, restored)


@pytest.mark.parametrize("end", [1024, 1025, 2048, 2049, 2052, 4127, 16519])
def test_attention_boundaries(pack, monkeypatch, end):
    m, _ = pack
    rng = np.random.default_rng(4127)
    start = end - 4
    a, b = m.make_cache(start), m.make_cache(start)
    for c in (a, b):
        c.seen_tokens = start
    for k, shape in (
        ("k_cache", (1, 2, a.cap, 256)),
        ("v_cache", (1, 2, a.cap, 256)),
        ("qsa_k_cmp", (1, a.cap // 4, 128)),
        ("qsa_k_raw", (1, 8, 128)),
    ):
        v = rng.standard_normal(shape, dtype=np.float32)
        if k == "qsa_k_cmp":
            v[:, 3::4] = 0  # Exact ties across tiles.
        for c in (a, b):
            getattr(c, k)[1] = mx.array(v, mx.bfloat16)
    monkeypatch.setenv("LAMQ_DISABLE_NATIVE_M4", "1")
    expected = _step(m, a, [12, 9, 4, 7], record_hist=True)
    monkeypatch.delenv("LAMQ_DISABLE_NATIVE_M4")
    before = m._native_m4.device.submissions if m._native_m4 else 0
    actual = _step(m, b, [12, 9, 4, 7], record_hist=True)
    assert m._native_m4_error is None
    assert m._native_m4.device.submissions == before + 1
    for x, y in zip(actual, expected, strict=True):
        _equal(x, y)
    for k in ("k_cache", "v_cache", "qsa_k_cmp", "qsa_k_raw"):
        _equal(getattr(a, k)[1], getattr(b, k)[1])


def test_greedy_draft_in_one_submission(pack, monkeypatch):
    from runtime_mlx.qwen4.native_m4 import try_draft

    m, d = pack
    if m.embed._dense_gpu is None:
        pytest.skip("GPU embeddings require 64 GiB")
    monkeypatch.delenv("LAMQ_DISABLE_NATIVE_M4", raising=False)
    _, h = _step(m, m.make_cache(), [11])
    a, b = d.make_cache(), d.make_cache()
    for k in (1, 3, 2, 3):
        first = token = 47
        ref, ids, hidden = [], [], h
        for _ in range(k):
            logits, hidden = d.step(m.embed.lookup_gpu(mx.array([[token]])), hidden, kv_cache=a)
            token = int(mx.argmax(logits).item())
            ids.append(token)
            ref.append(logits)
        before = m._native_m4.device.submissions
        # A genuine strided input still needs materialization. The next
        # submission must switch back to the original dense lease.
        source = mx.stack([h, h], axis=-1).reshape(1, 1, -1)[:, :, ::2] if k == 2 else h
        got, y, wide = try_draft(m, d, b, first, source, k)
        assert got == ids
        assert m._native_m4.device.submissions == before + 1
        _equal(y, mx.concatenate(ref, axis=1))
        _equal(hidden, wide)
        for c in (a, b):
            c.truncate(c.seen - 1)
        _equal(a.qsa_k_raw[0], b.qsa_k_raw[0])
        _equal(a.raw_history, b.raw_history)


def test_stream_and_prompt_hit(pack, monkeypatch):
    from runtime_mlx.qwen4.model import Qwen4PromptCache, stream_qwen4

    m, d = pack

    def run():
        pc = Qwen4PromptCache(max_entries=1, min_tokens=4)
        generations = []
        for _ in range(2):
            stats = {}
            chunks = stream_qwen4(
                m,
                [9, 8, 7, 6, 5, 4, 3, 2, 1],
                max_tokens=10,
                drafter=d,
                draft_steps=3,
                eos_ids={-1},
                stats_out=stats,
                prompt_cache=pc,
                checkpoint_prefix=8,
            )
            generations.append([token for block in chunks for token in block])
        assert generations[0] == generations[1]
        assert stats["prompt_cached_tokens"] == 8
        return generations[0]

    monkeypatch.setenv("LAMQ_DISABLE_NATIVE_M4", "1")
    ref = run()
    monkeypatch.delenv("LAMQ_DISABLE_NATIVE_M4")
    assert run() == ref
    assert m._native_m4_error is None


def test_fallback_and_invalidation(pack, monkeypatch):
    from runtime_mlx.qwen4 import native_m4

    m, _ = pack
    monkeypatch.delenv("LAMQ_DISABLE_NATIVE_M4", raising=False)
    _step(m, m.make_cache(), [5])
    dev = m._native_m4.device
    n = dev.submissions
    with patch.dict("os.environ", {"LAMQ_DISABLE_NATIVE_M4": "1"}):
        _step(m, m.make_cache(), [5])
    with patch.object(m, "is_split", True):
        _step(m, m.make_cache(), [5])
    with patch.object(m, "_training_mode", True):
        assert native_m4._get_runner(m) is None
    c = m.make_cache()
    _step(m, c, [7], position_ids_3d=np.zeros((3, 1), np.int32))
    _step(m, c, [8])
    from runtime_mlx.qwen4.model import Qwen4CacheMLX

    _step(m, Qwen4CacheMLX(m.config, kv_mode="q8_0"), [9])
    assert dev.submissions == n
    with patch.object(mx, "device_info", return_value=dict(mx.device_info(), memory_size=32 << 30)):
        assert not native_m4._supported(m)
    with patch.object(
        mx, "device_info", return_value=dict(mx.device_info(), max_recommended_working_set_size=1)
    ):
        assert not native_m4._supported(m)
    with patch.dict(m.manifest, format="other"):
        assert not native_m4._supported(m)
    lin = m.layers[1].q_proj
    lin.user_loras.append((mx.ones((1, lin.n)), mx.ones((lin.m, 1)), 1e-5))
    m._adapters_changed()
    assert dev.handle is None
    try:
        _step(m, m.make_cache(), [9])
        assert m._native_m4 is None
    finally:
        m.clear_adapters()
    assert m._native_m4_error is None


def test_close_preserves_outputs(tmp_path, monkeypatch):
    from runtime_mlx.qwen4 import native_m4

    m, _ = _pack(tmp_path)
    monkeypatch.delenv("LAMQ_DISABLE_NATIVE_M4", raising=False)
    with patch.object(native_m4, "_library", return_value=None):
        want, _ = _step(m, m.make_cache(), [31])
        assert m._native_m4 is None
        assert m._native_m4_error
    m._close_native_m4()
    c = m.make_cache()
    got, _ = _step(m, c, [31])
    snap = c.snapshot_cpu()
    runner = m._native_m4
    m.close()
    m.close()
    assert runner.device.handle is None and not runner.device.weights
    _equal(got, want)
    assert mx.all(mx.isfinite(snap["gdn_rec"][0])).item()


@pytest.mark.parametrize(("fmt", "bits"), [("rtr5", 5), ("lm6", 6), ("lm8", 8)])
def test_ordered_mixer_reduction(fmt, bits):
    from runtime_mlx.qwen4 import model as q
    from runtime_mlx.qwen4._m4_kernels import down_kernel
    from runtime_mlx.qwen4.native_m4 import Device, Plan

    rng = np.random.default_rng(2531)
    levels = mx.array(rng.standard_normal(4096 if fmt == "rtr5" else 2**bits, dtype=np.float32))
    codes = mx.array(rng.integers(-(2**31), 2**31, (256, 8192 * bits // 32), dtype=np.int32))
    tensors = {
        "codes": codes if fmt == "rtr5" else codes.view(mx.uint8),
        "scales": mx.full((256,), 0.025, mx.float16),
    }
    lin = q.PackedQwen4LinearMLX(
        fmt,
        (256, 8192),
        tensors,
        {fmt: levels},
        fast_luts=q.build_fast_luts({fmt: levels} if fmt == "rtr5" else {}),
    )
    stage = lin._stage
    device = Device()
    try:
        for t in (1,) if fmt == "rtr5" else (1, 2, 3, 4):
            x = mx.array(rng.standard_normal((t, 8192), dtype=np.float32), mx.float16)
            ref = stage.matmul_rotated_f16(x, t)
            plan = Plan(device)
            plan.emit(
                device.pipeline(*down_kernel(fmt)),
                [x, stage.codes, stage.scales, stage.levels, plan.dynamic("y")],
                (256, t, 1),
                256,
                groups=True,
            )
            y = device.output(ref.shape, 32)
            plan.run({"y": y})
            _equal(y, ref)
    finally:
        device.close()


def test_lazy_safetensors_draft_and_stream(tmp_path, monkeypatch):
    from runtime_mlx.qwen4.model import stream_qwen4

    m, d = _pack(tmp_path, on_disk=True)
    try:
        monkeypatch.delenv("LAMQ_DISABLE_NATIVE_M4", raising=False)
        prompt = [9, 8, 7, 6, 5, 4, 3, 2, 1]
        got = [t for blk in stream_qwen4(m, prompt, max_tokens=10, drafter=d, draft_steps=3, eos_ids={-1}) for t in blk]
        assert m._native_m4 is not None
        assert m._native_m4_error is None
        assert m._native_m4.draft_id == d._prefix_identity
        assert m._native_m4.device.submissions >= 4
        monkeypatch.setenv("LAMQ_DISABLE_NATIVE_M4", "1")
        ref = [t for blk in stream_qwen4(m, prompt, max_tokens=10, drafter=d, draft_steps=3, eos_ids={-1}) for t in blk]
        assert got == ref
    finally:
        m.close()


def test_ple_gate_exact_division():
    import math
    from runtime_mlx.qwen4._m4_kernels import SOURCE
    from runtime_mlx.qwen4.native_m4 import Device, Plan

    rng = np.random.default_rng(7)
    q = mx.array(rng.standard_normal((1, 1, 4, 2048)), mx.bfloat16)
    k = mx.array(rng.standard_normal((1, 1, 4, 2048)), mx.bfloat16)
    v = mx.array(rng.standard_normal((1, 1, 2048)), mx.bfloat16)
    g = mx.sum(k.astype(mx.float32) * q.astype(mx.float32), axis=-1, keepdims=True) / math.sqrt(2048)
    g = mx.sqrt(mx.maximum(mx.abs(g), 1e-6)) * mx.sign(g)
    ref = (mx.sigmoid(g) * mx.expand_dims(v.astype(mx.float32), axis=-2)).astype(mx.bfloat16).reshape(1, 1, 8192)
    mx.eval(q, k, v, ref)

    dev = Device()
    try:
        plan = Plan(dev)
        y = dev.output((1, 1, 8192))
        plan.emit(("ple_gate", SOURCE), [q, k, v, plan.dynamic("y")], 2048, 512)
        plan.run({"y": y})
        _equal(y, ref)
    finally:
        dev.close()
