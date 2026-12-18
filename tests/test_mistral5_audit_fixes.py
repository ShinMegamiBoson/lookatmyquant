"""Small, offline regressions for the Nano runtime audits."""

import gc
import json
import math
import threading
import weakref
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import test_mistral5_runtime as fixtures

from runtime_mlx.mistral5 import Tekken

text_pack, tiny = fixtures.text_pack, fixtures.tiny


def test_fused_gdp_batch_and_shapes(tiny):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5 import load_tier
    from runtime_mlx.mistral5 import metal_kernels as metal

    with load_tier(tiny) as model:
        _, state = model.prefill([1])
        with pytest.raises(ValueError, match="batch"):
            model.decode([2, 3], state)
        assert state.position == 1
        model.decode([2], state)

    shapes = [
        (2, 2, 128),
        (2, 2, 384),
        (2, 2, 192),
        (2, 3, 704),
        (704, 4),
        (2, 2, 1),
        (1,),
        (1,),
        (2, 2, 3),
        (2, 2, 64),
        (64,),
        (2, 1, 128, 64),
    ]
    args = [mx.zeros(shape, mx.bfloat16) for shape in shapes]
    args[-1] = args[-1].astype(mx.float32)
    out, window, state = metal.gdp_step(*args, save=True)
    mx.eval(out, window, state)
    assert window.shape == (2, *shapes[3]) and state.shape == (2, *shapes[-1])
    for i, arg in enumerate(args):
        bad = args.copy()
        bad[i] = arg[:-1]
        with pytest.raises(ValueError, match="GDP"):
            metal.gdp_step(*bad)


@pytest.mark.parametrize("rate", ["rtr2", "mxfp4"])
def test_grouped_prefill_overflow(rate):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5 import metal_kernels as metal

    dim, inter = 64, 4096
    record = bytearray()
    for rows, width in ((inter, dim), (dim, inter)):
        if rate == "mxfp4":
            # Both nibbles encode 1. W2 has a scale of 1/8 per 32 columns.
            record += b"\x22" * (rows * width // 2)
            record += bytes([127 if width == dim else 124]) * (rows * width // 32)
        else:
            # A constant trellis row inverts to one nonzero weight of
            # magnitude 8 * sqrt(width), i.e. 512 for W2.
            record += bytes(rows * width // 4)
            record += np.ones(rows, np.float16).tobytes()
    bank = mx.array(np.frombuffer(record, np.uint32))[None]
    table = mx.full((4096,), 8.0) if rate == "rtr2" else None
    x = mx.full((1, 16, dim), 256, mx.bfloat16)
    if table is not None:
        x = x * metal._signs(dim, 0).astype(mx.bfloat16)
    out = metal.moe(x, bank, mx.zeros((1, 16, 1), mx.int32), rate, table, inter)
    assert out.dtype == mx.bfloat16
    assert mx.all(mx.abs(out.astype(mx.float32)) == 131072).item()


def test_attention_order_at_2048():
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5 import metal_kernels as metal

    # Deliberately rank in reverse time order. The first row still sees
    # every key and must use the exact reduction order of a single step.
    rng = np.random.default_rng(2)
    q = mx.zeros((1, 2, 1, 32))
    k = mx.zeros((1, 2049, 32))
    v = mx.array(rng.standard_normal((1, 2049, 32)).astype(np.float32))
    ids = mx.array(
        np.stack([np.arange(2047, -1, -1), np.arange(2048, 0, -1)]), mx.uint32
    )[None]
    block = metal.sparse_mqa(q, k, v, position=2047, indices=ids)
    first = metal.sparse_mqa(q[:, :1], k, v, position=2047)
    second = metal.sparse_mqa(q[:, 1:], k, v, position=2048, indices=ids[:, 1:])
    assert mx.array_equal(block, mx.concatenate([first, second], axis=1)).item()
    assert not mx.array_equal(
        block[:, 1:], metal.sparse_mqa(q[:, 1:], k, v, 2048)
    ).item()


def test_failed_expert_reads_drain_and_retry(tmp_path, monkeypatch):
    pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5 import model

    path = tmp_path / "records"
    path.write_bytes(np.arange(1, 4, dtype=np.uint32).tobytes())
    read = model._read_into
    finished = threading.Event()
    with ExitStack() as stack:
        fd = stack.enter_context(path.open("rb")).fileno()
        cache = model._Arena(stack, 8, 2)
        cache.prefetch(1, fd, 4, [2])
        cache.join()

        def fail(fd, offset, buf):
            if offset == 0:
                raise EOFError("short read")
            read(fd, offset, buf)
            finished.set()

        monkeypatch.setattr(model, "_read_into", fail)
        cache.prefetch(1, fd, 4, [0, 1, 0])
        assert not cache.hot
        with pytest.raises(EOFError):
            cache.join()
        assert finished.is_set() and not cache.staged and not cache.jobs
        assert not cache.hot and cache.used == 0
        monkeypatch.setattr(model, "_read_into", read)
        active, _ = cache.prefetch(1, fd, 4, [0, 1, 0])
        cache.join()
        assert list(cache.hot) == [(1, 1), (1, 0)] and cache.used == 8
        assert [active[i].item() for i in (0, 1)] == [1, 2]
        cache.prefetch(1, fd, 4, [2, 0, 1, 2])
        cache.join()
        assert list(cache.hot) == [(1, 1), (1, 2)]
        assert [buf.item() for buf in cache.hot.values()] == [2, 3]


def test_failed_expert_submission_drains(tmp_path, monkeypatch):
    pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5 import model

    with ExitStack() as stack:
        cache = model._Arena(stack, 8, 2)
        fd = stack.enter_context((tmp_path / "short").open("w+b")).fileno()
        submit = cache.pool.submit
        submitted = []

        def only_once(*args):
            if submitted:
                raise RuntimeError("pool stopped")
            submitted.append(submit(*args))
            return submitted[0]

        monkeypatch.setattr(cache.pool, "submit", only_once)
        with pytest.raises(RuntimeError, match="pool stopped"):
            cache.prefetch(1, fd, 4, [0, 1])
        assert submitted[0].done() and not cache.hot and not cache.staged


def test_streaming_mlx_retry_after_truncation(tiny):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5 import load_tier

    path = tiny / "experts_layer_01.bin"
    payload = path.read_bytes()
    prompt = [1, 3, 4]
    with load_tier(tiny, preset="16gb", nocache=False) as model:
        path.write_bytes(payload[:2])
        with pytest.raises(EOFError):
            model.prefill(prompt)
        assert not model.cache.hot and not model.cache.jobs
        path.write_bytes(payload)
        retry, _ = model.prefill(prompt)
    with load_tier(tiny) as fresh:
        assert mx.array_equal(retry, fresh.prefill(prompt)[0]).item()


def test_short_embedding_row(tiny):
    pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5 import load_tier

    with load_tier(tiny) as model:
        with (tiny / "embed_bf16/embed.bin").open("r+b") as rows:
            rows.truncate(2 * model.config.dim + 2)
        for ids in ([[1]], [[0, 1]]):
            with pytest.raises(EOFError, match="embedding row 1"):
                model.embed(ids)


def test_oversized_prompt(tiny):
    pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5 import load_tier

    with load_tier(tiny) as model:
        prompt = [1] * (model.config.max_position_embeddings + 1)
        with pytest.raises(ValueError, match="context"):
            list(model.generate(prompt, max_tokens=1))


@pytest.mark.parametrize("backend", ["mlx", "cuda"])
@pytest.mark.parametrize("shape", [(1, 3, 6, 6), (1, 3, 4, 5), (1, 3, 7, 8)])
def test_incomplete_patch_groups(backend, shape):
    c = {"patch_size": 2, "spatial_merge_size": 2}
    pixels = np.zeros(shape, np.float32)
    if backend == "mlx":
        pytest.importorskip("mlx.core")
        from runtime_mlx.mistral5.model import VisionEncoder

        vision = VisionEncoder.__new__(VisionEncoder)
        vision.info = {"config": c}
        with pytest.raises(ValueError, match="patch groups"):
            vision._encode(pixels, None)
    else:
        torch = pytest.importorskip("torch")
        from runtime_cuda.mistral5.vision import vision_forward

        with pytest.raises(ValueError, match="patch groups"):
            vision_forward({}, c, torch.from_numpy(pixels))


def test_partial_thinking_prefix(text_pack):
    from runtime_cuda.mistral5.tokenizer import M5Tokenizer

    for tokenizer in (Tekken, M5Tokenizer):
        tok = tokenizer(text_pack)
        prefix = [*tok.chat("hi"), tok.begin, *tok.encode("already thinking")]
        continuation = tok.encode("more")
        parsed = tok.parse([*continuation, tok.eos], prompt=prefix)
        assert parsed.thinking == "more" and not parsed.finished and not parsed.final
        assert parsed.thinking_tokens == len(continuation)
        closed = tok.parse(
            [*continuation, tok.end, *tok.encode("ok"), tok.eos], prompt=prefix
        )
        assert closed.thinking == "more" and closed.final == "ok" and closed.finished
        for tail in ([tok.end], [tok.eos], tok.chat("new turn")):
            final = tok.parse([*continuation, tok.eos], prompt=prefix + tail)
            assert final.finished and final.final == "more" and not final.thinking


def test_session_image_budget_and_cancellation(text_pack, monkeypatch):
    Image = pytest.importorskip("PIL.Image")
    from runtime_mlx.mistral5 import vision
    from runtime_mlx.mistral5.session import NanoSession
    from runtime_mlx.server import ClientGone, RequestError

    session = NanoSession.__new__(NanoSession)
    session.args = SimpleNamespace(
        reasoning_effort="low", max_tokens=4, temp=0, min_p=0, seed=1
    )
    session.model = SimpleNamespace(vision=True)
    session.tok = Tekken(text_pack)
    session.vision_config = {
        "patch_size": 2,
        "spatial_merge_size": 2,
        "max_image_size": 32,
        "image_token_id": 10,
        "image_break_token_id": 12,
        "image_end_token_id": 13,
    }
    images = [{"type": "image_url", "image_url": str(i)} for i in range(3)]
    req = {"messages": [{"role": "user", "content": [*images, "describe"]}]}
    text = len(session.tok.chat("describe"))
    load = Mock(return_value=Image.new("RGB", (8, 4)))
    monkeypatch.setattr(vision, "load_image", load)
    session.context = text + 6
    with pytest.raises(RequestError) as error:
        session.prepare(req)
    assert error.value.etype == "exceed_context_size_error" and not load.called

    session.context = text + 8
    with pytest.raises(RequestError, match="context"):
        session.prepare(req)
    assert (
        load.call_count == 2
    )  # Two 3-token grids cannot leave 2 tokens for the last image.
    session.context = text + 10
    load.reset_mock()
    with pytest.raises(ClientGone):
        session.prepare(req, gone=lambda: load.call_count == 1)
    assert load.call_count == 1
    job = session.prepare(req)
    assert job["max_tokens"] == 1 and len(job["image"]) == 3
    assert job["ids"].count(10) == 6 and job["ids"].count(13) == 3
    projected = []

    def tokens(image, **options):
        projected.extend(image)
        yield session.tok.eos

    monkeypatch.setattr(session, "tokens", tokens)
    with pytest.raises(ClientGone):
        session.run(job, Mock(), gone=lambda: len(projected) == 1)
    assert len(projected) == 1
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 32)
    with pytest.raises(RequestError, match="aggregate decoded pixel"):
        session.prepare(req)


@pytest.mark.parametrize("loader", ["load", "Runtime.load"])
def test_recognized_nano_loader(text_pack, loader):
    from runtime_mlx import runtime

    load = runtime.load if loader == "load" else runtime.Runtime.load
    with pytest.raises(ValueError, match=r"Mistral 5 Nano.*mistral5.load_tier"):
        load(text_pack)


@pytest.mark.parametrize("kind", ["mtp", "vision"])
def test_root_companion_pinned_revision(tmp_path, monkeypatch, kind):
    from runtime_mlx.mistral5 import bundle

    root = tmp_path / ("f" * 40)
    root.mkdir()
    calls = []
    payload = (
        {"dense.safetensors", "codebooks.pt", "experts.bin"}
        if kind == "mtp"
        else {"vision.safetensors"}
    )
    manifest = {"experts": {"rate": "rtr2"}} if kind == "mtp" else {"variant": "bf16"}

    def download(repo_id, *, allow_patterns, revision, **kwargs):
        calls.append((revision, allow_patterns))
        if "manifest.json" in allow_patterns:
            (root / "manifest.json").write_text(json.dumps(manifest))
        for name in payload.intersection(allow_patterns):
            (root / name).touch()
        return str(root)

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    if kind == "mtp":
        assert bundle.resolve_mtp("example/standalone", "mtp_rtr2") == root
    else:
        assert bundle.resolve_vision("example/standalone:bf16") == root
    assert calls[0][0] is None and calls[-1][0] == root.name
    assert payload <= set(calls[-1][1])


def test_streaming_pointer_types_and_offsets():
    torch = pytest.importorskip("torch")
    from runtime_cuda.mistral5 import codecs
    from runtime_cuda.mistral5 import triton_kernels as kernels

    # Check actual record layouts, including the second projection's nonzero
    # byte offset. Triton is only imported on NVIDIA hosts.
    for rate in ("lm6", "lm8", "rtr2p5", "mxfp4"):
        fmt, _ = kernels._format(rate, 768, "cpu")
        stride = codecs.expert_bytes(768, 4096, rate)
        record = torch.empty((1, stride), dtype=torch.uint8)
        parts = list(codecs.batch_parts(record, 768, 4096, rate))
        sections = kernels._sections(768, 4096, rate)
        for i, (offset, row) in enumerate(sections):
            assert offset == parts[i].data_ptr() - record.data_ptr()
            if i % 2 == 0:
                assert parts[i].dtype == (torch.int32 if fmt == 0 else torch.uint8)
                assert (
                    row * parts[i].element_size() * parts[i].size(1)
                    == sections[i + 1][0] - offset
                )
            else:
                assert parts[i].dtype == (torch.uint8 if fmt == 4 else torch.float16)
    assert 512 * codecs.expert_bytes(768, 4096, "lm8") > 2**31
    source = " ".join(Path(kernels.__file__).read_text().split())
    assert "if FMT == 0: w = (ptr + WS).to(tl.pointer_type(tl.int32))" in source
    assert "else: w = (ptr + WS).to(tl.pointer_type(tl.uint8))" in source
    assert "if FMT == 4: scale = (ptr + SS).to(tl.pointer_type(tl.uint8))" in source
    assert "else: scale = (ptr + SS).to(tl.pointer_type(tl.float16))" in source
    for address in (
        "lane = tl.program_id(0)",
        "tile = tl.program_id(0)",
        "rows = tl.program_id(0)",
        "rows = tl.program_id(1)",
        "expert = tl.load(Ids + tile)",
        "expert = tl.load(Tiles + tile)",
        "slots = tl.load(Order + pos, mask=live, other=0)",
        "ptr = tl.load(Addr + expert)",
    ):
        assert address + ".to(tl.int64)" in source


def test_bounded_sparse_attention(monkeypatch):
    torch = pytest.importorskip("torch")
    from runtime_cuda.mistral5 import arch

    b, t, n, heads, d, topk = 2, 9, 53, 3, 8, 5
    rng = torch.Generator().manual_seed(42)
    q = torch.randn(b, t, heads, d, generator=rng)
    k, v = torch.randn(2, b, n, d, generator=rng)
    w = torch.randn(b, t, heads, generator=rng)
    w[:, -1].zero_()  # Stable top-k ties must favor the earliest positions.
    columns = torch.arange(t)[None] + torch.tensor([[1], [n - t]])
    causal = torch.arange(n) <= columns[..., None]
    dots = torch.einsum("bthd,bnd->bthn", q, k)
    scores = (dots.relu() * w[..., None]).sum(2).masked_fill(~causal, -torch.inf)
    expected = scores.argsort(dim=-1, descending=True, stable=True)[..., :topk]
    expected[columns < topk] = torch.arange(topk)
    calls = []
    bmm = torch.bmm

    def record(x, y):
        calls.append((x.size(0), x.size(1), y.size(2)))
        return bmm(x, y)

    monkeypatch.setattr(torch, "bmm", record)
    monkeypatch.setattr(arch, "_ATTENTION_WORKSPACE", 4096)
    selected = arch._index_topk(q, k, w, columns, topk)
    assert selected.equal(expected)
    assert len(calls) > 1 and all(a * m * width * 4 <= 4096 for a, m, width in calls)
    for ids in (selected, None):
        calls.clear()
        out = arch._attention(q, k, v, columns, ids)
        if ids is not None:
            assert all(width in (topk, d) for _, _, width in calls)
            assert any(width == topk for _, _, width in calls)
        assert all(a * m * width * 4 <= 4096 for a, m, width in calls)
        allowed = (
            causal
            if ids is None
            else causal & torch.zeros_like(causal).scatter_(-1, ids, True)
        )
        probs = (
            (dots * d**-0.5).masked_fill(~allowed[:, :, None], -torch.inf).softmax(-1)
        )
        reference = torch.einsum("bthn,bnd->bthd", probs, v).flatten(2)
        torch.testing.assert_close(out, reference)


def test_long_context_workspace_shapes(monkeypatch):
    torch = pytest.importorskip("torch")
    from runtime_cuda.mistral5 import arch

    # Trace the native geometry without materializing any of its tensors.
    shapes = []
    bmm = torch.bmm

    def trace(x, y):
        result = bmm(x, y)
        shapes.append(result.shape)
        return result

    monkeypatch.setattr(torch, "bmm", trace)
    with torch.device("meta"):
        t, n, heads, topk = 512, 131072, 16, 2048
        columns = torch.arange(t)[None] + n - t
        ids = arch._index_topk(
            torch.empty(1, t, heads, 128, dtype=torch.bfloat16),
            torch.empty(1, n, 128, dtype=torch.bfloat16),
            torch.empty(1, t, heads),
            columns,
            topk,
        )
        assert all(s.numel() * 4 <= arch._ATTENTION_WORKSPACE for s in shapes)
        shapes.clear()
        q = torch.empty(1, t, heads, 256, dtype=torch.bfloat16)
        k = torch.empty(1, n, 256, dtype=torch.bfloat16)
        assert arch._attention(q, k, k, columns, ids).shape == (1, t, heads * 256)
        assert max(s[-1] for s in shapes) == topk
        assert all(s.numel() * 4 <= arch._ATTENTION_WORKSPACE for s in shapes)


def test_checkpoint_rejects_reordered_batch(tiny):
    from runtime_cuda.mistral5.cuda_graph import FastDecodeEngine
    from runtime_cuda.mistral5.packed_runtime import M5PackedRuntime

    with M5PackedRuntime(tiny, device="cpu") as model:
        engine = FastDecodeEngine(model, 16)
        prompts = [[1, 11], [1, 25, 7]]
        engine.start(prompts)
        saved = engine.checkpoint(1)
        engine.step([4, 9])
        engine.restore(saved)
        assert engine.state.cursor.tolist() == [2, 3]
        engine.compact([1, 0])
        before = {key: value.clone() for key, value in engine.state.cache.items()}
        with pytest.raises(ValueError, match="batch"):
            engine.restore(saved)
        assert engine.state.cursor.tolist() == [3, 2]
        assert all(engine.state.cache[k].equal(v) for k, v in before.items())
        engine.compact([1, 0])
        with pytest.raises(ValueError, match="batch"):
            engine.restore(saved)
        engine.start(prompts)
        with pytest.raises(ValueError, match="batch"):
            engine.restore(saved)


def test_graph_outputs_survive_replay(tiny, monkeypatch):
    import torch

    from runtime_cuda.mistral5.cuda_graph import FastDecodeEngine
    from runtime_cuda.mistral5.packed_runtime import M5PackedRuntime

    with M5PackedRuntime(tiny, device="cpu") as model:
        engine = FastDecodeEngine(model, 16)
        engine.start([[1, 2]])
        engine.capture = True
        outputs = torch.zeros(1, 1, 3), torch.zeros(1, 1, 2)

        def replay():
            for value in outputs:
                value.add_(1)

        def capture(x):
            return SimpleNamespace(replay=replay), x.clone(), outputs

        monkeypatch.setattr(engine, "_capture", capture)
        first = engine.step([3])
        logits, hidden = engine.forward([[4]])
        third = engine.step([5])
        assert first.tolist() == [[1, 1, 1]] and third.tolist() == [[3, 3, 3]]
        assert logits.tolist() == [[[2, 2, 2]]] and hidden.tolist() == [[[2, 2]]]
        assert engine.replays == 3


def test_cuda_failed_fill_keeps_retry_source(monkeypatch):
    torch = pytest.importorskip("torch")
    from runtime_cuda.mistral5.cuda_graph import StreamingSlots
    from runtime_cuda.mistral5.packed_runtime import ExpertCache

    cache = ExpertCache(torch.device("cpu"), 4, slots=1)
    for e in range(2):
        cache.seed((1, e), torch.tensor([e], dtype=torch.float32))
    slots = StreamingSlots(
        SimpleNamespace(
            c=SimpleNamespace(moe_indices=[1], experts=2),
            cache=cache,
            device=cache.device,
            transfer=None,
        )
    )
    key = (1, 1)
    source = cache.cold[key]
    ids = torch.tensor([[[1]]])
    with monkeypatch.context() as patch:
        patch.setattr(source, "to", Mock(side_effect=RuntimeError("transfer failed")))
        with pytest.raises(RuntimeError, match="transfer failed"):
            slots.prefetch(1, slots.ticket(1, ids))
    assert cache.cold[key] is source and not cache.hot and cache.used == 0
    assert slots.slot_addr.tolist() == [[0, 0]]
    slots.prefetch(1, slots.ticket(1, ids))
    assert (
        cache.hot[key].item() == 1
        and slots.slot_addr[0, 1] == cache.hot[key].data_ptr()
    )


def test_streaming_bank_close(tiny):
    from runtime_cuda.mistral5.cuda_graph import prepare_fast
    from runtime_cuda.mistral5.packed_runtime import M5PackedRuntime

    model = prepare_fast(M5PackedRuntime(tiny, device="cpu", preset="16gb"))
    ref = weakref.ref(model.w.experts)
    bank = model.w.experts.bank
    cache = model.cache
    assert cache.hot and cache.cold and model.w.on_mixer is not None
    bank.pending[1] = next(iter(cache.hot.values()))
    bank.transfer = Mock()
    model.close()
    model.close()
    gc.collect()
    assert ref() is None and model.w.on_route is model.w.on_mixer is None
    bank.transfer.synchronize.assert_called_once()
    assert not bank.pending and not cache.hot and not cache.cold and not cache.used


@pytest.mark.parametrize(
    ("remaining", "eos", "expected"),
    [(1, None, [17]), (2, None, [17, 0]), (4, 17, [17]), (4, 0, [17, 0])],
)
def test_mtp_stop_prefix(tiny, remaining, eos, expected):
    import torch

    from runtime_cuda.mistral5.cuda_graph import FastDecodeEngine
    from runtime_cuda.mistral5.model import load_tier
    from runtime_cuda.mistral5.mtp import SpecDecoder

    prompt = [1, 3, 4]
    with load_tier(tiny, device="cpu", mtp=tiny / "mtp_rtr2") as model:
        target = FastDecodeEngine(model.model, 16)
        decoder = SpecDecoder(target, model.mtp, temperature=0)
        model.model.logits = lambda h: torch.zeros(*h.shape[:2], 20)
        decoder.start(prompt)
        decoder.root = 17
        assert decoder.block(remaining=remaining, eos_id=eos) == expected
        end = len(prompt) + len(expected)
        assert (
            target.state.cursor.item()
            == target.state.position
            == target.active[0].position
            == end
        )
        assert (
            decoder.draft.state.cursor.item() == decoder.draft.state.position == end - 1
        )
        assert decoder.accepted == decoder.proposed == len(expected) - 1
        assert decoder.root == 0


def test_mtp_rejected_stop_restores_both_cursors(tiny, monkeypatch):
    import torch

    from runtime_cuda.mistral5.cuda_graph import FastDecodeEngine
    from runtime_cuda.mistral5.model import load_tier
    from runtime_cuda.mistral5.mtp import SpecDecoder

    prompt = [1, 3, 4]
    with load_tier(tiny, device="cpu", mtp=tiny / "mtp_rtr2") as model:
        target = FastDecodeEngine(model.model, 16)
        decoder = SpecDecoder(target, model.mtp, temperature=0)
        model.model.logits = lambda h: torch.zeros(*h.shape[:2], 20)
        decoder.start(prompt)
        step = decoder.draft._step

        def propose_stop(token, hidden):
            logits, h = step(token, hidden)
            logits[2] = 1
            return logits, h

        monkeypatch.setattr(decoder.draft, "_step", propose_stop)
        assert decoder.block(eos_id=2) == [0]
        assert decoder.proposed == 1 and decoder.accepted == 0
        assert decoder.draft.state.cursor.item() == len(prompt)
        reference = FastDecodeEngine(model.model, 16)
        reference.start([prompt])
        reference.step([0])
        assert target.state.cursor.equal(reference.state.cursor)
        for key, value in reference.state.cache.items():
            assert target.state.cache[key].equal(value)

        # A terminal root is already available from prefill.
        monkeypatch.setattr(
            FastDecodeEngine, "_forward", Mock(side_effect=AssertionError)
        )
        assert list(model.generate(prompt, max_tokens=4, eos_id=0)) == [0]
        assert list(model.generate(prompt, max_tokens=1)) == [0]
        assert model.stats.proposed == 0


@pytest.mark.parametrize(
    "rate", ["rtr2", "rtr2p25", "rtr2p5", "rtr2p75", "rtr3", "rtr3p5", "rtr4"]
)
def test_direct_trellis_decode(rate, monkeypatch):
    torch = pytest.importorskip("torch")
    from runtime_cuda.mistral5 import codecs, packed_cuda, triton_kernels

    rng = torch.Generator().manual_seed(17)
    x = torch.randn(1, 1, 64, generator=rng)
    table = torch.linspace(-1, 1, 4096)
    packed = {
        "codes": torch.randint(
            -(2**31),
            2**31,
            (32, math.ceil(2 * codecs.RATES[rate])),
            dtype=torch.int32,
            generator=rng,
        ),
        "scales": torch.ones(32, dtype=torch.float16),
        "shape": (32, 64),
        "rate": rate,
        "seed": 7,
        "block": 32,
    }
    expected = x @ codecs.decode_dense_matrix(packed, table=table).T
    torch.testing.assert_close(packed_cuda.dense(x, packed, table), expected)

    # Take the CUDA branch with a CPU stand-in for the launch. Check both
    # the transformed activation and the arguments passed to the JIT.
    captured = []

    class Projection:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                captured.append(args)

            return launch

    monkeypatch.setattr(triton_kernels, "_project", Projection(), raising=False)
    monkeypatch.setattr(
        triton_kernels,
        "triton",
        SimpleNamespace(cdiv=lambda m, b: (m + b - 1) // b),
        raising=False,
    )
    monkeypatch.setattr(
        triton_kernels,
        "rotate",
        lambda _, seed, block: codecs.block_rotate(x, seed, block),
    )
    device_input = SimpleNamespace(is_cuda=True, size=x.size)
    packed_cuda.dense(device_input, packed, table)
    (args,) = captured
    torch.testing.assert_close(args[0], codecs.block_rotate(x, 7, 32))
    assert args[4].tolist() == codecs.periodic_bit_offsets(64, rate)
    assert args[20] == 0
    with pytest.raises(ValueError, match="unsupported packed format"):
        packed_cuda.dense(device_input, {**packed, "rate": "unknown"}, table)
