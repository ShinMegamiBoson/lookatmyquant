"""CPU conformance plus the same file's graph/streaming test on a CUDA worker."""

import gc
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from shutil import copytree
from unittest.mock import Mock

import pytest
import torch
from gemma4_fixture import image_probe, packed_fixture  # noqa: F401

from runtime_cuda.gemma4 import G4RuntimeCUDA, arch, codecs, kernels
from runtime_cuda.gemma4.assistant import verify
from runtime_cuda.gemma4.model import KVCache
from runtime_cuda.inspection import inspect_pack
from runtime_mlx.gemma4 import (
    DRAFTER_VARIANTS,
    FORMAT,
    FULL,
    PERIODS,
    PRESETS,
    SLIDING,
    VERIFY_K,
    VISION_VARIANTS,
)
from runtime_mlx.gemma4.bundle import resolve_assistant, resolve_preset
from runtime_mlx.gemma4.cache import PromptCache
from runtime_mlx.gemma4.layout import read_manifest


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_isolated():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules['mlx']=sys.modules['opgraph']=None
from runtime_cuda.gemma4 import G4RuntimeCUDA
from runtime_cuda.gemma4 import assistant,vision,codecs,kernels
from runtime_mlx.gemma4.session import G4Session
assert not any(name.startswith(('mlx.', 'opgraph.')) for name in sys.modules)
""",
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )


@pytest.mark.parametrize(
    "corrupt", ["table", "offset", "size", "affine", "shape", "checksum"]
)
def test_validation(pack, tmp_path, corrupt):
    dest = copytree(pack, tmp_path / "model")
    doc = dest / "manifest.json"
    meta = json.loads(doc.read_bytes())
    if corrupt == "offset":
        meta["experts"][0][0]["offset"] = 16
    if corrupt == "size":
        meta["experts"][0][1]["bytes"] -= 16
    if corrupt == "shape":
        meta["config"]["head_dim"] = 32
    if corrupt == "checksum":
        meta["files"]["weights.safetensors"]["sha256"] = "0" * 64
    if corrupt in ("table", "affine"):
        p = dest / "weights.safetensors"
        raw = p.read_bytes()
        before = b"table.lm6" if corrupt == "table" else b"gate_proj.weight.biases"
        p.write_bytes(raw.replace(before, b"x" * len(before), 1))
    doc.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        read_manifest(dest, verify=corrupt == "checksum")


@pytest.mark.parametrize("rate", PERIODS)
def test_padded_record(rate):
    width = 704
    words = codecs.row_words(width, rate)
    data = torch.arange(words, dtype=torch.int32) * 464135
    bitstream = int.from_bytes(data.numpy().tobytes(), "little")
    period = PERIODS[rate]
    size = sum(period) * (width // len(period))
    bitstream &= (1 << size) - 1
    oracle = []
    for j in range(width):
        size -= period[j % len(period)]
        oracle.append((bitstream >> size) & 4095)
    assert codecs.indices(data, rate, width).tolist() == oracle
    x = torch.randn(3, width)
    torch.testing.assert_close(
        codecs.rotate(codecs.rotate(x), inverse=True), x, atol=1e-6, rtol=0
    )


def test_grouped_sdpa_only_reads_populated_positions(pack, monkeypatch):
    sdpa = torch.nn.functional.scaled_dot_product_attention
    calls = []

    def observe(q, k, v, *, attn_mask, scale, enable_gqa):
        assert enable_gqa and scale == 1.0
        assert k.shape == v.shape and k.size(1) < q.size(1)
        assert attn_mask.shape == (1, 1, q.size(2), k.size(2))
        assert k.size(2) <= 7
        calls.append((k.size(1), k.size(2)))
        return sdpa(q, k, v, attn_mask=attn_mask, scale=scale, enable_gqa=enable_gqa)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", observe)
    with G4RuntimeCUDA(pack, device="cpu") as model:
        model.config = replace(model.config, max_position_embeddings=262144)
        model.prefill(torch.tensor([[2, 3, 4, 5]]), 262144)
        model.block(torch.tensor([[6, 7, 8]]))
        model.cache.seek(4)
        model.block(torch.tensor([[9]]))
        assert calls == [(2, 4), (1, 4), (2, 7), (1, 7), (2, 5), (1, 5)]


def test_requested_device_is_bound_during_inference(pack, monkeypatch):
    selected = torch.device("cuda:1")
    active = []
    synced = []

    @contextmanager
    def bind(device):
        assert device == selected
        active.append(device)
        try:
            yield
        finally:
            active.pop()

    def synchronize(device):
        assert active and active[-1] == device
        synced.append(device)

    with G4RuntimeCUDA(pack, device="cpu") as model:
        # Keep real CPU weights and buffers, and simulate a different serving GPU.
        ids = torch.tensor([[2, 3, 4, 5]])
        model.reset(1, 7)
        model.device = selected
        linear = model.w.linear

        def project(*args):
            assert active and active[-1] == selected
            return linear(*args)

        monkeypatch.setattr(torch.cuda, "device", bind)
        monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
        monkeypatch.setattr(model.w, "linear", project)
        model.generate(ids, 3, eos=())
        assert synced == [selected] and not active
        model.prefill(ids, 7)
        model.block(ids[:, :1])
        assert not active


@pytest.mark.parametrize("preset", PRESETS[1:])
def test_stream_eviction_and_rollback(pack, preset):
    ids = torch.tensor([[2, 7, 8, 9, 10, 12, 20, 1, 35, 38, 95, 71]])
    with G4RuntimeCUDA(pack, device="cpu", verify_files=True) as model:
        ref = model.forward(ids)
        true = model.prefill(ids, 30)
        torch.testing.assert_close(true.logits, ref.logits[:, -1:], rtol=0, atol=0)
        expected = model.block(ids[:, :4]).logits
    with G4RuntimeCUDA(pack, preset, device="cpu", expert_cache_bytes=30000) as model:
        actual = model.prefill(ids, 30)
        assert torch.equal(actual.logits, true.logits)
        model.block(ids[:, 5:10])
        model.cache.seek(ids.shape[1])
        assert torch.equal(model.block(ids[:, :4]).logits, expected)
        assert model.w.experts.misses > 0 and model.w.experts.used <= 30000
    assert (
        not model.w.tensors
        and not model.w.experts.cache
        and model.w.embedding.fd is None
    )


def test_read_only_windows_load_and_generate(pack, monkeypatch):
    from runtime_cuda.gemma4 import model

    ids = torch.tensor([[2, 7, 9, 11, 4]])
    paths = [p for p in pack.rglob("*") if p.is_file()]
    monkeypatch.delattr(os, "pread", raising=False)
    read = model.pread
    # Force multiple reads even on the tiny checkpoint.
    monkeypatch.setattr(
        model, "pread", lambda fd, n, offset: read(fd, min(n, 4096), offset)
    )
    try:
        for path in paths:
            path.chmod(0o444)
        with G4RuntimeCUDA(pack, "all", device="cpu") as resident:
            first = resident.w.experts.record(0, 0)
            expected, _ = resident.generate(ids, 5, eos=())
            assert resident.w.experts.pool is None
        with G4RuntimeCUDA(pack, "4gb", device="cpu") as stream:
            assert torch.equal(first, stream.w.experts.record(0, 0))
            assert torch.equal(first, stream.w.experts.record(0, 0))
            assert stream.w.experts.hits == stream.w.experts.misses == 1
            assert stream.w.experts.pool is None
            actual, _ = stream.generate(ids, 5, eos=())
            assert actual == expected
            assert stream.w.experts.pool is not None
            with pytest.raises(EOFError):
                model._read(stream.w.embedding.fd, 0, 1 << 16, torch.uint8)
        assert stream.w.experts.pool is None and not stream.w.experts.fds
    finally:
        for path in paths:
            path.chmod(0o644)


@pytest.mark.parametrize(
    "cc, kib, dtype, tile",
    [
        ((9, 0), 227, torch.bfloat16, (64, 64, 8, 3)),
        ((8, 9), 99, torch.bfloat16, (32, 32, 4, 2)),
        ((8, 6), 99, torch.bfloat16, (32, 32, 4, 2)),
        ((7, 5), 64, torch.float16, (16, 32, 4, 1)),
        ((7, 0), 96, torch.float16, (16, 32, 4, 1)),
        ((6, 1), 48, torch.float16, (16, 32, 4, 1)),
    ],
)
def test_cuda_projection_limits(monkeypatch, cc, kib, dtype, tile):
    from types import SimpleNamespace

    field = (
        "max_shared_memory_per_block"
        if cc == (8, 6)
        else "shared_memory_per_block_optin"
    )
    cap = Mock(return_value=cc)
    props = Mock(return_value=SimpleNamespace(**{field: kib << 10}))
    monkeypatch.setattr(torch.cuda, "get_device_capability", cap)
    monkeypatch.setattr(torch.cuda, "get_device_properties", props)
    kernels._cuda_info.cache_clear()
    try:
        assert kernels.compute_dtype("cpu") == torch.bfloat16
        assert kernels.compute_dtype("cuda:1") == dtype
        assert kernels._kernel_tile_config(torch.device("cuda:1"), 512) == tile
        assert kernels._kernel_tile_config("cuda:1", 16)[:3] == (16, 32, 4)
        if cc == (9, 0):
            assert kernels._kernel_tile_config("cuda:1", 64)[:3] == (32, 32, 4)
        cap.assert_called_once_with(1)
        props.assert_called_once_with(1)
    finally:
        kernels._cuda_info.cache_clear()


def test_half_precision_runtime(pack):
    ids = torch.tensor([[2, 7, 8, 9, 10, 12, 20, 1, 35, 38, 95, 71]])
    with G4RuntimeCUDA(pack, device="cpu", preset="auto") as ref:
        expected = ref.prefill(ids, 40).logits
    with G4RuntimeCUDA(pack, device="cpu", dtype=torch.float16) as model:
        logits = model.prefill(ids, 40).logits
        assert (
            model.w.embedding.dtype
            == model.w.dtype
            == model.cache.dtype
            == torch.float16
        )
        assert logits.dtype == torch.float16 and logits.isfinite().all()
        assert not any(t.dtype == torch.bfloat16 for t in model.w.tensors.values())
        assert model.w["table.lm6"].dtype == torch.float32
        torch.testing.assert_close(
            logits.float(), expected.float(), rtol=0.02, atol=0.05
        )
        tokens, _ = model.generate(ids, 4, eos=(), variant="assistant_q4")
        assert tokens[0] == expected.argmax().item()
        assert model.assistant().w.dtype == torch.float16
        (features,) = model.image_features(*image_probe(), "4.0bpw", "stream")
        assert features.dtype == torch.float16 and features.isfinite().all()
    high = torch.tensor([-60000, 60000], dtype=torch.float16)
    assert arch.residual(high, high).tolist() == [-65504, 65504]
    assert torch.equal(arch.residual(high, high, 0.5), high)


@pytest.mark.parametrize(
    "free, expected", [(7.5, "8gb_mac"), (5.5, "6gb"), (4, "4gb"), (80, "all")]
)
def test_cuda_auto_preset(monkeypatch, capsys, free, expected):
    meta = {
        "files": {"weights.safetensors": {"bytes": 1_711_805_756}},
        "expert_bytes": 5_309_996_032,
        "presets": {
            k: {"expert_cache_bytes": n}
            for k, n in zip(PRESETS[1:], (3_300_000_000, 2_800_000_000, 2_000_000_000))
        },
    }
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    query = Mock(return_value=(int(free * (1 << 30)), 80 << 30))
    monkeypatch.setattr(torch.cuda, "mem_get_info", query)
    assert resolve_preset(meta, "all", device="cuda:1") == "all"
    assert (
        resolve_preset(meta, "all", device="cuda:1", explicit=False, cache_gb=3)
        == "all"
    )
    query.assert_not_called()
    assert resolve_preset(meta, "auto", device="cuda:1") == expected
    query.assert_called_once_with("cuda:1")
    message = capsys.readouterr().err
    if expected == "all":
        assert not message
    else:
        assert (
            expected in message
            and "--preset all" in message
            and message.count("\n") == 1
        )


@pytest.mark.parametrize("tool", [False, True])
def test_stable_prefix_cuda(pack, tool):
    from runtime_cuda.server import Engine
    from runtime_mlx import cli, server
    from runtime_mlx.gemma4.tokenizer import parse_call

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args = cli.build_parser().parse_args(
        ["serve", str(pack), "--device", device, "--prompt-cache", "1"]
    )
    history = [{"role": "user", "content": "Check."}]
    if tool:
        call = parse_call("call:find{x:3}")
        history.extend(
            [
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": call["id"], "content": "found"},
            ]
        )
    with closing(Engine(args)) as engine:
        session = engine.gemma4
        request = {"messages": history, "reasoning_effort": "low", "max_tokens": 1}
        job = engine.prepare(request)
        if tool:
            engine.run(job, lambda *_: None, lambda: False)
            assert session.tok.render(job["ids"]).endswith(
                "<tool_response|><|channel>thought\n"
            )
            stable = len(job["ids"]) - len(session.thought_open)
            history.append({"role": "assistant", "content": "Done."})
        else:
            with pytest.raises(server.ClientGone):
                engine.run(
                    job, lambda *_: None, lambda: session.model.stats.generated > 0
                )
            stable = len(job["ids"]) - len(session.model_header)
            assert session.tok.render(job["ids"][:stable]).endswith("<turn|>\n")
        assert list(session.cache.entries) == [tuple(job["ids"][:stable])]
        history.append({"role": "user", "content": "Next."})
        stats, _ = engine.run(engine.prepare(request), lambda *_: None, lambda: False)
        assert stats["prompt_tokens_details"]["cached_tokens"] == stable


def test_generate_at_context_boundary(pack):
    ids = torch.tensor([[2, 4, 6, 15]])
    with G4RuntimeCUDA(pack, device="cpu") as model:
        model.config = replace(model.config, max_position_embeddings=12)
        tokens, _ = model.generate(ids, 8, variant=DRAFTER_VARIANTS[0], eos=())
        assert len(tokens) == 8
        assert model.cache.capacity == model.config.max_position_embeddings
        with pytest.raises(ValueError, match="context capacity"):
            model.generate(ids, 9)


def test_generate_uses_configured_assistant(pack):
    ids = [2, 4, 6, 15]
    with G4RuntimeCUDA(pack, device="cpu", drafter=DRAFTER_VARIANTS[0]) as model:
        tokens, stats = model.generate(torch.tensor([ids]), 9, eos=())
        assert stats["rounds"] > 0 and stats["drafted"] > 0
        assert tokens == list(model.stream(ids, max_tokens=9, eos_id=()))
        assert model.stats.proposed > 0


def test_prefix_budget_checked_before_snapshot(pack, monkeypatch):
    monkeypatch.setattr(KVCache, "CHUNK", 4)
    prompt = list(range(2, 21))
    with G4RuntimeCUDA(pack, device="cpu") as model:

        def run(cache):
            return list(model.stream(prompt, max_tokens=1, prompt_cache=cache))

        reference = PromptCache()
        expected = run(reference)
        # Include token IDs, the final hidden state, and a wrapped sliding ring.
        size = reference.nbytes
        assert size > 0
        snapshot = Mock(wraps=model._snapshot)
        monkeypatch.setattr(model, "_snapshot", snapshot)
        for cache in (
            PromptCache(max_entries=0),
            PromptCache(max_bytes=1),
            PromptCache(max_bytes=size - 1),
        ):
            assert run(cache) == expected
            assert not cache.entries
        snapshot.assert_not_called()
        exact = PromptCache(max_bytes=size)
        assert run(exact) == expected
        snapshot.assert_called_once()
        assert exact.nbytes == size


@pytest.mark.parametrize("variant", DRAFTER_VARIANTS)
def test_speculative_and_persistent_prefix(pack, tmp_path, variant):
    prompt = [2, 4, 6, 15, 50, 71, 80]
    with G4RuntimeCUDA(pack, device="cpu") as model:
        expected = list(model.stream(prompt, max_tokens=10, eos_id=()))
        assisted = list(
            model.stream(
                prompt,
                max_tokens=10,
                variant=variant,
                eos_id=(),
                checkpoint_prefix=3,
                prompt_cache=PromptCache(directory=tmp_path),
            )
        )
        assert assisted == expected and model.stats.proposed > 0
        raw, _ = model.generate(torch.tensor([prompt]), 10, variant=variant, eos=())
        assert raw == expected
        assert (
            list(
                model.stream(
                    prompt,
                    max_tokens=10,
                    eos_id=(),
                    prompt_cache=PromptCache(directory=tmp_path),
                )
            )
            == expected
        )
        assert model.stats.cached_tokens == len(prompt)
        other = prompt[:3] + [9, 11]
        hot = list(
            model.stream(
                other, max_tokens=4, prompt_cache=PromptCache(directory=tmp_path)
            )
        )
        assert model.stats.cached_tokens == 3
        assert hot == list(model.stream(other, max_tokens=4))


def test_correction():
    p = torch.tensor([[[0.0, -float("inf")], [0.0, 2.0]]])
    q = torch.tensor([[[-float("inf"), 0.0]]])
    n, token = verify(torch.tensor([[1]]), q, p, sample=True)
    assert n == 0 and token.item() == 0


@pytest.mark.parametrize("variant", VISION_VARIANTS)
def test_vision(pack, variant):
    pixels, pos = image_probe()
    with G4RuntimeCUDA(pack, device="cpu") as model:
        (first,) = model.image_features(pixels, pos, variant, "offload")
        assert first.shape == (4, 64) and first.isfinite().all()
        for mode in ("cpu", "stream", "resident"):
            (other,) = model.image_features(pixels, pos, variant, mode)
            assert torch.equal(first, other)


def test_large_image_keeps_sliding_history_after_text_reset(pack, monkeypatch):
    pixels = torch.rand((1, 48, 48), generator=torch.Generator().manual_seed(7))
    positions = torch.cartesian_prod(torch.arange(8), torch.arange(6))[None]
    left, right = 7, 19
    ids = list(range(2, 2 + left)) + [107] * (right - left) + [12]
    with G4RuntimeCUDA(pack, device="cpu", vision="bf16") as model:

        def prefill():
            return model.prefill_tokens(
                ids,
                32,
                chunk_size=3,
                checkpoint_prefix=None,
                prompt_cache=None,
                image=[(left, right, pixels, positions)],
            )

        # Keep the query shapes identical while shrinking the ordinary ring.
        ref = prefill()
        full = model.cache.shared()[FULL]
        monkeypatch.setattr(KVCache, "CHUNK", 3)
        model.reset(1, 32)
        actual = prefill()
        ring = model.cache.layers[model.cache.last[SLIDING]][0]
        assert ring.size(2) >= model.config.sliding_window + right - left + VERIFY_K + 1
        # The full layer's inputs depend on the earliest image queries.
        for got, want in zip(model.cache.shared()[FULL], full, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        torch.testing.assert_close(actual.logits, ref.logits, rtol=0, atol=0)


def test_long_image_mask_matches_transformers(pack, monkeypatch):
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import (
        create_masks_for_vision_model,
        get_block_sequence_ids_for_mask,
    )

    config = Gemma4TextConfig(sliding_window=8, attn_implementation="eager")
    types = torch.tensor([[0, 0] + [1] * 12 + [0, 1, 1, 0]])
    blocks = get_block_sequence_ids_for_mask(types, types.device)
    seen = []
    attention = arch.attention

    def observe(q, k, v, mask):
        seen.append(mask)
        return attention(q, k, v, mask)

    monkeypatch.setattr(arch, "attention", observe)
    with G4RuntimeCUDA(pack, device="cpu") as model:
        model.config = replace(model.config, sliding_window=config.sliding_window)
        embeds = model.embed(types)
        expected = create_masks_for_vision_model(
            config, embeds, None, None, None, blocks
        )
        model.forward(embeds=embeds, image_blocks=blocks)
        for kind, mask in zip(model.config.layer_types, seen, strict=True):
            assert torch.equal(mask, expected[kind] == 0)


@pytest.mark.parametrize("variant", DRAFTER_VARIANTS)
def test_inspect_assistant_selector_downloads_only_manifest(pack, monkeypatch, variant):
    import huggingface_hub

    folder = pack.parent.parent / "shared/assistant_packed"
    local = f"{folder}:{variant}"
    assert resolve_assistant(local) == folder / variant
    download = Mock(return_value=folder)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    result = inspect_pack(f"org/assistant:{variant}", revision="test")
    download.assert_called_once_with(
        repo_id="org/assistant",
        revision="test",
        allow_patterns=[f"{variant}/manifest.json"],
    )
    assert result == inspect_pack(local)
    assert result["format"] == FORMAT and result["variant"] == variant


def test_cli_and_server(pack):
    from runtime_cuda.server import Engine
    from runtime_mlx import cli

    assert inspect_pack(pack)["format"] == FORMAT
    args = cli.build_parser().parse_args(
        ["serve", str(pack), "--device", "cpu", "--preset", "6gb"]
    )
    engine = Engine(args)
    try:
        job = engine.prepare(
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}
        )
        stats, _ = engine.run(job, lambda *args: None, lambda: False)
        assert stats["completion_tokens"] > 0
    finally:
        engine.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an NVIDIA GPU")
def test_cuda_full_context_sdpa_workspace():
    # Real Gemma dimensions. One expanded key tensor alone would cost 4 GiB.
    n = 262144
    q = torch.zeros((1, 16, 512, 512), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((1, 2, n, 512), device=q.device, dtype=q.dtype)
    v = torch.ones_like(k)
    pos = torch.arange(n, device=q.device)
    torch.cuda.reset_peak_memory_stats(q.device)
    base = torch.cuda.memory_allocated(q.device)
    mask = pos[None, :] <= pos[-512:, None]
    out = arch.attention(q, k, v, mask[None, None])
    assert torch.cuda.max_memory_allocated(q.device) - base < 4 << 30
    assert torch.all(out == 1)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two NVIDIA GPUs")
def test_cuda_nondefault_device_from_serving_thread(pack):
    def serve():
        with torch.cuda.device(0):
            ids = torch.tensor([[2, 3, 4, 5]], device="cuda:1")
            with G4RuntimeCUDA(pack, device="cuda:1") as model:
                expected, _ = model.generate(ids, 7, eos=())
                actual, _ = model.generate(ids, 7, graph=True, eos=())
                assert actual == expected
                assert (
                    list(model.stream(ids[0].tolist(), max_tokens=7, eos_id=()))
                    == expected
                )
                assert torch.cuda.current_device() == 0

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(serve).result()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an NVIDIA GPU")
def test_cuda_graph_and_complete_cleanup(pack):
    ids = torch.arange(2, 20, device="cuda")[None]
    # Initialize PyTorch's per-stream cuBLAS workspace before measuring model
    # allocations. The first assistant projection would otherwise create it.
    torch.mm(
        torch.zeros((1, 64), device=ids.device, dtype=torch.bfloat16),
        torch.zeros((64, 64), device=ids.device, dtype=torch.bfloat16),
    )
    gc.collect()
    baseline = torch.cuda.memory_allocated()
    for preset in PRESETS:
        with G4RuntimeCUDA(pack, preset) as model:
            actual = model.prefill(ids, 48).logits.cpu()
            if preset == "all":
                reference = actual
                assert model.graph_parity(ids, 48) == 0.0
                assert set(model.graphs) == set(range(1, 6))
                tokens = list(model.stream(ids[0].tolist(), max_tokens=7, eos_id=()))
                for variant in DRAFTER_VARIANTS:
                    assert (
                        list(
                            model.stream(
                                ids[0].tolist(),
                                max_tokens=7,
                                variant=variant,
                                eos_id=(),
                            )
                        )
                        == tokens
                    )
            assert torch.equal(actual, reference)
        gc.collect()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == baseline
