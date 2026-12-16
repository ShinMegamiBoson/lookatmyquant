"""Small, randomly initialized text decoders. No pretrained weights required."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from runtime_cuda import bounded_recall as br
from runtime_cuda.bounded_recall import (
    BoundedCacheTorch,
    BoundedRecallSessionTorch,
    ResidualBinaryIndexTorch,
    extract_query_residuals_torch,
    fit_projection,
    pack_signs,
)
from runtime_cuda.tests.bounded_recall_cases import (
    ADAPTIVE_MODES,
    PQ_MODES,
    TINY_XL,
    ProductKeyCases,
    RecallCases,
    check_adaptive_session,
    check_exact_turn,
    check_overflow_turn,
    pq_recall_scores,
)
from runtime_mlx.bounded_kv_config import (
    BoundedKVConfig,
    double_hadamard_basis_np,
    format_replay_tokens,
    parse_bounded_kv_config,
    split_prompt_for_recall,
)


class Tokenizer:
    bos_token_id = 2
    all_special_ids = (2, 95)

    def encode(self, text, **kwargs):
        return [3]

    def decode(self, ids, **kwargs):
        return "x"


CFG = BoundedKVConfig(
    "bounded_recall",
    enable_recall=True,
    anchor=2,
    gist=4,
    window=6,
    bridge=4,
    span=4,
    readout_window=64,
    span_size=3,
    calibration_tokens=36,
    query_tail_tokens=4,
)


def tiny(arch, device="cpu", trained=32):
    torch.manual_seed(0)
    common = {
        "vocab_size": 96,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "head_dim": 8,
        "max_position_embeddings": trained,
        "bos_token_id": 2,
    }
    if arch == "gemma":
        from transformers import Gemma4ForCausalLM, Gemma4TextConfig

        cfg = Gemma4TextConfig(
            **common,
            num_key_value_heads=1,
            num_global_key_value_heads=1,
            global_head_dim=16,
            hidden_size_per_layer_input=8,
            vocab_size_per_layer_input=96,
            attention_k_eq_v=True,
            num_kv_shared_layers=2,
            sliding_window=8,
            layer_types=["sliding_attention", "full_attention"] * 2,
        )
        model = Gemma4ForCausalLM(cfg)
    else:
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

        cfg = Qwen3_5TextConfig(
            **common,
            num_key_value_heads=2,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            layer_types=["linear_attention", "full_attention"] * 2,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
                "mrope_section": [1, 1, 0],
            },
        )
        model = Qwen3_5ForCausalLM(cfg)
    return model.eval().to(device)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("arch", ["gemma", "qwen"])
@torch.no_grad()
def test_xl_native_parity(arch, device):
    stock, model = (tiny(arch, device, trained=48) for _ in range(2))
    model.load_state_dict(stock.state_dict())
    if device == "cuda":
        stock.bfloat16()
        model.bfloat16()
    session = BoundedRecallSessionTorch(model, Tokenizer(), parse_bounded_kv_config("adaptive_bf16"))
    cache = None

    def step(ids):
        nonlocal cache
        with br._native_attention(stock):
            out = stock(
                input_ids=torch.tensor([ids], device=device), past_key_values=cache, use_cache=True, logits_to_keep=1
            )
        cache = out.past_key_values
        return out.logits[0, -1]

    check_exact_turn(session, step, torch.equal)
    layers = [vars(layer) for layer in cache.layers]
    tensors = torch.utils._pytree.tree_leaves(layers)
    assert br._native_bytes(cache) == sum(t.nbytes for t in tensors if torch.is_tensor(t))
    assert br._native_bytes(((torch.zeros(3), torch.zeros(2)),)) == 20


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("arch", ["gemma", "qwen"])
@pytest.mark.parametrize("trained", [48, 96, 192])
@torch.no_grad()
def test_xl_overflow_and_reuse(arch, device, trained, monkeypatch):
    model = tiny(arch, device, trained=trained)
    if device == "cuda":
        model.bfloat16()
    session = BoundedRecallSessionTorch(model, Tokenizer(), TINY_XL)
    check_overflow_turn(session, lambda x: torch.isfinite(x).all().item(), monkeypatch)


class TestProductKeys(ProductKeyCases):
    keys = br.CompactNoPEKeyIndexTorch
    fit = staticmethod(br.emeans_pq_fit)

    @pytest.fixture(autouse=True, params=["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
    def device(self, request):
        self.array = lambda x: torch.as_tensor(x, device=request.param)

    @pytest.mark.parametrize("tier", ["host", "gpu"])
    def test_pq_lookup_matches_decoded_keys(self, tier, monkeypatch):
        cfg = replace(
            parse_bounded_kv_config("recall_pq"),
            qk_pq_centroids=32,
            calibration_tokens=128,
            qk_storage_tier=tier,
            qk_rank=16,
            qk_pq_subspaces=4,
        )
        index = self.keys(cfg, (0, 0, 1))
        rng = np.random.default_rng(24)
        keys = self.array(rng.standard_normal((2, 2, 947, 24)).astype(np.float32))
        query = self.array(rng.standard_normal((3, 4, 5, 24)).astype(np.float32))
        index.append(keys[:, :, :385])
        index.append(keys[:, :, 385:])
        assert index.codes.dtype == torch.uint8 and index.scales.dtype == torch.float16
        assert index.codes.is_cuda == (keys.is_cuda and tier == "gpu")
        assert index.codes.is_pinned() == (keys.is_cuda and tier == "host")
        assert index.k_min.device == index.k_max.device == keys.device
        pages = index._arange(index.n_pages)
        codes, scales = index._fetch(pages)
        assert index._ready is None
        books = index.codebooks
        ids = codes.long().transpose(1, 2).unsqueeze(-1).expand(-1, -1, -1, books.size(-1))
        decoded = books.gather(2, ids).transpose(1, 2).flatten(2) * scales[..., None]
        projected = index._project_queries(query)
        rows = [(q @ decoded[index._slices[o]].transpose(1, 2)).flatten(0, 1) for o, q in projected.items()]
        reference = torch.cat(rows)
        reference[:, : cfg.sink_skip] = -torch.inf
        reference[:, keys.size(2) :] = -torch.inf
        fetch = Mock(wraps=index._fetch)
        monkeypatch.setattr(index, "_fetch", fetch)
        for width in (16, 32, 256):
            actual = index._pool_view(width)._span_maxima(query)
            fetch.assert_called_once()
            fetch.reset_mock()
            expected = reference.unflatten(-1, (-1, width)).amax(-1)
            torch.testing.assert_close(actual, expected[:, : actual.size(1)], atol=1e-4, rtol=1e-6)
            if keys.is_cuda and br.triton is not None:
                with monkeypatch.context() as patch:
                    patch.setattr(br, "triton", None)
                    portable = index._pool_view(width)._span_maxima(query)
                torch.testing.assert_close(actual, portable, atol=1e-5, rtol=1e-6)
                fetch.reset_mock()


class TestCompactRecall(RecallCases):
    cfg = CFG
    array = staticmethod(torch.tensor)
    backend = br
    other_framework = "mlx"
    keys = br.NoPEKeyIndexTorch
    reverse = br.ReverseAnchorIndexTorch

    @staticmethod
    def session(arch, cfg, projections=None):
        return BoundedRecallSessionTorch(tiny(arch), Tokenizer(), cfg, projections)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("mode", ADAPTIVE_MODES + PQ_MODES)
@pytest.mark.parametrize("arch", ["gemma", "qwen"])
@torch.no_grad()
def test_adaptive_session(arch, mode, device, monkeypatch):
    session = BoundedRecallSessionTorch(tiny(arch, device), Tokenizer(), parse_bounded_kv_config(mode))
    check_adaptive_session(session, monkeypatch, opening=arch == "gemma")


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("soft", [False, True])
def test_pooled_votes_match_native_log_softmax(device, soft):
    x = torch.randn(17, 1031, generator=torch.Generator().manual_seed(14)).to(device)
    x[1] = 1
    x[:, 0] = -torch.inf
    active = np.flatnonzero(np.arange(x.shape[1]) % 7)
    actual = br._TorchOps()._robust_votes(x, active, soft=soft)
    values = x.index_select(1, torch.as_tensor(active, device=device))
    d = values - values.median(-1, keepdim=True).values
    mad = d.abs().median(-1, keepdim=True).values
    rms = d.square().mean(-1, keepdim=True).sqrt()
    z = d / torch.maximum(1.4826 * mad, 0.25 * rms).clamp_min(1e-6)
    logp = (2 * z.clamp(-10, 20)).log_softmax(-1)
    kl = (logp.exp() * (logp + np.log(len(active)))).sum(-1).clamp_min(0)
    weight, scale, floor = (kl.sqrt(), 5, 1.35) if soft else (kl.square(), 8, 2.5)
    expected = (weight[:, None] * scale * torch.tanh(torch.relu(z - floor) / scale)).sum(0)
    np.testing.assert_allclose(actual, expected.cpu().numpy(), rtol=0, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires an NVIDIA device")
@torch.no_grad()
def test_adaptive_cuda_matches_cpu():
    class CUDA(TestCompactRecall):
        @staticmethod
        def array(x):
            return torch.as_tensor(x, device="cuda")

        @staticmethod
        def session(arch, cfg, projections=None):
            return BoundedRecallSessionTorch(tiny(arch, "cuda"), Tokenizer(), cfg, projections)

    for hierarchical in (False, True):
        expected = pq_recall_scores(br.CompactNoPEKeyIndexTorch, torch.tensor, hierarchical=hierarchical)
        actual = pq_recall_scores(br.CompactNoPEKeyIndexTorch, CUDA.array, hierarchical=hierarchical)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a, b, rtol=4e-3, atol=0.01)

    cpu, gpu = TestCompactRecall(), CUDA()
    for mode in ADAPTIVE_MODES:
        for diffuse in (False, True):
            expected, windows = cpu._adaptive_archive(mode, diffuse)
            actual, selected = gpu._adaptive_archive(mode, diffuse)
            for left, right in zip(expected, actual, strict=True):
                np.testing.assert_array_equal(left, right)
            assert selected == windows


def test_nope_masks():
    from types import SimpleNamespace

    partial = SimpleNamespace(inv_freq=torch.ones(32))
    tail = br.nope_mask_for_rope_torch(partial, 256)
    assert tail.sum() == 192 and tail[64:].all()
    freq = torch.tensor([1] * 64 + [0] * 190 + [torch.inf, torch.nan])
    rope = SimpleNamespace(full_attention_inv_freq=freq, inv_freq=torch.ones(256))
    mask = br.nope_mask_for_rope_torch(rope, 512)
    assert mask.sum() == 384 and mask[64:256].all() and mask[320:].all()


@pytest.mark.parametrize("bits", [0, 2])
def test_archive_preserves_native_prefill_chunks(bits):
    cfg = replace(CFG, qk_bits=bits)
    s = BoundedRecallSessionTorch(tiny("qwen"), Tokenizer(), cfg)
    expected = s._fresh_cache()
    ids = list(range(8, 68))
    for part in s._chunks(ids, 7):
        expected.step(part)
    s.archive(ids, chunk_size=7)
    for i, field in s.cache.fields.items():
        for x, y in zip(field.state, expected.fields[i].state, strict=True):
            assert torch.equal(x, y)
    if bits:
        assert all(pages[0][0].shape[1] == len(ids) for pages in s.qk_index._pages.values())


@pytest.mark.parametrize("arch", ["gemma", "qwen"])
def test_opening_question_runtime(arch):
    from types import SimpleNamespace

    from runtime_cuda import generate_stream

    model = SimpleNamespace(
        target=tiny(arch),
        engine="lamq_torch",
        global_kv="recall_qk2",
        bounded_cfg=replace(CFG, qk_bits=2),
        bounded_session=None,
        tokenizer=Tokenizer(),
        drafter=None,
    )
    ids = [2, *range(8, 68)]
    stats = {}
    assert len(list(generate_stream(model, ids, explicit_query_end=7, stats_out=stats, max_tokens=1))) == 1
    assert stats["reverse_anchor_bytes"] > 0
    assert model.bounded_session.index.cold_ids.tolist() == ids[7:]
    assert model.bounded_session.query_prefix_skip == 1


@pytest.mark.parametrize("arch", ["gemma", "qwen"])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@torch.no_grad()
def test_decoder(arch, device):
    model = tiny(arch, device)
    cache = BoundedCacheTorch(model, CFG)
    assert cache.cfg.base == ("stream" if arch == "gemma" else "emeans")
    ids = [2, 11, 12, 4, 5, 6, 7, 8]
    x = torch.tensor([ids], device=device)
    expected = model(x, use_cache=False).logits
    actual = torch.cat([cache.step(ids[:5], keep=5)] + [cache.step([i], keep=1) for i in ids[5:]], 1)
    tol = 5e-5 if arch == "qwen" and device == "cuda" else 1e-5
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    tapped = []
    with model.model.layers[2].register_forward_hook(lambda m, args, h: tapped.append(h[0, 1:])):
        model(x, use_cache=False)
    fast = extract_query_residuals_torch(model, ids[1:], Tokenizer())
    assert all(torch.equal(tapped[0], h) for h in fast)
    cache.step(list(range(9, 43)))
    branch = cache.fork_for_readout(64)
    before = [x.clone() for field in cache.fields.values() for x in field.state]
    branch.step([3, 5, 7, 9, 3])
    after = [x for field in cache.fields.values() for x in field.state]
    assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True))
    assert cache.position == 42 and branch.position == 47
    assert all(field.window == 64 for field in branch.fields.values())


@pytest.mark.parametrize("arch", ["gemma", "qwen"])
def test_session(arch):
    s = BoundedRecallSessionTorch(tiny(arch), Tokenizer(), CFG)
    ids = list(range(2, 62))
    stats = {}
    assert len(list(s.stream_answer(ids, max_tokens=4, stats_out=stats))) == 4
    assert stats["recall_triggered"]
    assert stats["index_bytes"] == 56 * 32
    assert stats["cold_token_bytes"] == 56 * 4
    assert s.archived_ids == ids[:-4]
    list(s.stream_answer(ids + [8, 9, 10], max_tokens=3, stats_out=stats))
    assert stats["prompt_cached_tokens"] == 56
    assert s.cache.position == 59
    assert stats["zca_fit_ms"] == 0


def test_replay_merges_touching_intervals_and_clips_ends():
    ids = np.arange(220, dtype=np.int32)
    assert format_replay_tokens(ids, 48, [2, 0, 2], [-1]) == [*range(168), -1]
    assert format_replay_tokens(ids, 48, [4, 1, 0], [-1]) == [*range(120), -1, *range(168, 220), -1]
    assert format_replay_tokens(ids, 48, [1, 2], [-1], margin=0) == [*range(48, 144), -1]
    assert format_replay_tokens(ids, 48, [], [-1]) == []


def test_cuda_turn_boundary(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from runtime_cuda.server import Engine
    from runtime_mlx.cli import _cuda_session
    from runtime_mlx.runtime import chat_query_start, encode_messages

    class ChatTokenizer(Tokenizer):
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
            text = "".join(f"<|turn>{m['role']}\n{m['content']}<turn|>\n" for m in messages)
            if add_generation_prompt:
                text += "<|turn>model\n"
            return self.encode(text) if tokenize else text

        def encode(self, text, **kwargs):
            return list(text.replace("<turn|>", "¶").encode("latin1"))

        def convert_tokens_to_ids(self, token):
            return ord("¶") if token == "<turn|>" else None

    tok = ChatTokenizer()
    args = SimpleNamespace(
        model="tiny",
        device="cpu",
        global_kv="recall",
        drafter=None,
        max_tokens=1,
        draft_block_size=None,
        temp=0.0,
        seed=None,
        top_p=1.0,
        top_k=0,
        thinking=False,
        prefill_chunk=16,
        context=512,
        reasoning_effort="none",
    )
    engine = Engine.__new__(Engine)
    engine.args, engine.tokenizer = args, tok
    engine.bounded = engine.supports_sampling_filters = True
    engine.is_inkling = engine.is_qwen4 = False
    engine.model = SimpleNamespace(bounded_cfg=CFG)
    top = [{"role": "user", "content": "question document"}]
    job = engine.prepare({"messages": top, "anchor_query_tokens": 8})
    assert job["ids"][job["query_prefix_skip"] : job["explicit_query_end"]] == tok.encode("question")
    model = SimpleNamespace(engine="lamq_torch", global_kv="recall")
    monkeypatch.setattr("runtime_cuda.open_model", lambda *a, **kw: nullcontext((model, tok)))
    monkeypatch.setattr("runtime_cuda.eos_ids", lambda *a: {1})
    starts = []

    def generate(*args, explicit_query_start, **kwargs):
        starts.append(explicit_query_start)
        yield 1

    monkeypatch.setattr("runtime_cuda.stream_tokens", generate)
    messages = [{"role": "user", "content": "first"}]
    previous = []
    with _cuda_session(args) as (_, stream):
        for question in ("second", "third"):
            messages.extend([{"role": "assistant", "content": "answer"}, {"role": "user", "content": question}])
            ids = encode_messages(tok, messages)
            start = chat_query_start(tok, messages, ids)
            assert engine.prepare({"messages": messages})["explicit_query_start"] == start
            list(stream(ids, messages))
            assert starts[-1] == start
            body, query, suffix = split_prompt_for_recall(ids, tok, explicit_query_start=start)
            assert body[: len(previous)] == previous
            assert bytes(body).endswith(b"<|turn>user\n")
            assert query == tok.encode(question)
            assert suffix == tok.encode("<turn|>\n<|turn>model\n")
            previous = body


@pytest.mark.parametrize("arch", ["qwen", "gemma"])
def test_readout_tape_budget(arch):
    session = BoundedRecallSessionTorch(tiny(arch), Tokenizer(), replace(CFG, readout_window=4096))
    branch, _ = session._prepare(list(range(2, 62)), {}, None, 1, max_tokens=80)
    for field in branch.fields.values():
        assert field.window == 4096
        assert field.tape.k_rot.shape[-2] == field.tape.length + 80
    for _ in range(80):
        branch.step([8])
    assert all(f.tape.length == f.tape.v.shape[-2] for f in branch.fields.values())


@pytest.mark.parametrize("n,d", [(50, 96), (102, 64), (12, 64)])
def test_projection(n, d):
    torch.manual_seed(4)
    x = torch.randn(n, d)
    x[0] = 1e6
    p = fit_projection(x)
    expected = torch.tensor(double_hadamard_basis_np(d)).double()
    if n > 32:
        vals, u = torch.linalg.eigh(torch.cov(x[1:].double().T))
        expected = u @ ((vals + 0.01 * vals.mean()).rsqrt()[:, None] * (u.T @ expected))
    torch.testing.assert_close(p.mean, x[1:].mean(0))
    torch.testing.assert_close(p.matrix.double(), expected, atol=4e-5, rtol=0)


def test_hadamard_seed_and_bits():
    d = 256
    h = torch.ones((1, 1))
    while len(h) < d:
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    h /= d**0.5
    signs = torch.randint(2, (2, d), generator=torch.Generator().manual_seed(42)) * 2 - 1
    expected = ((h[:128] * signs[1]) @ h * signs[0]).T[:217]
    assert torch.equal(expected, torch.tensor(double_hadamard_basis_np(217)))
    assert pack_signs(torch.tensor([[1, -1, -1, -1, 1, -1, -1, -1]])).item() == 17


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_host_residual_exact_streaming(device):
    # Four blocks force both staging slots to be reused. The sink covers the
    # entire first transfer and part of the first span in the next transfer.
    n, skip = 3 * 32768 + 53, 32768 + 19
    cfg = BoundedKVConfig(span_size=256, sink_skip=skip, residual_storage_tier="host")
    p = br.Projection(0, torch.zeros(128, device=device), torch.eye(128, device=device))
    host = ResidualBinaryIndexTorch(cfg, (p, p))
    resident = ResidualBinaryIndexTorch(cfg, (p, p), storage_tier="gpu")
    host.reserve(n, device=device)
    assert host._packed.shape == (2, n, 16) and host._packed.is_contiguous()
    assert host._packed.device.type == "cpu" and host._packed.dtype == torch.uint8
    assert host._packed.is_pinned() == (device == "cuda")
    stream = host._copy_stream
    assert (stream is not None) == (device == "cuda")
    gen = torch.Generator(device=device).manual_seed(104)
    codes = torch.randint(256, (2, n, 16), dtype=torch.uint8, generator=gen, device=device)
    # An exact match just inside the sink must never compete with the needle.
    codes[:, skip - 1] = codes[:, -2]
    for start in range(0, n, 8191):
        x = br.unpack_signs(codes[:, start : start + 8191])
        ids = range(start, start + x.size(1))
        for index in (resident, host):
            index.append(ids, x)

    binary = codes[:, [-2, n // 2]]
    dense = br.unpack_signs(binary) / cfg.bits**0.5
    dense[:, 1] = torch.randn((2, cfg.bits), device=device, generator=gen)
    for width in (16, 32, 64, 128, 256):
        actual = host._pool_view(width)
        reference = resident._pool_view(width)
        assert actual._copy_stream is stream
        for query in (dense, dense.bfloat16(), binary):
            joint = host.span_maxima(query, width)
            expected = torch.cat([reference._maxima(q, i, skip) for i, q in enumerate(query)])
            assert joint.shape == (4, (n + width - 1) // width)
            assert joint.dtype == torch.float32
            assert torch.isneginf(joint[:, : skip // width]).all()
            assert torch.isfinite(joint[:, skip // width :]).all()
            assert joint[::2].argmax(1).tolist() == [(n - 2) // width] * 2
            atol = 0 if query.dtype == torch.uint8 else 1e-4
            torch.testing.assert_close(joint, expected, atol=atol, rtol=0)
            torch.testing.assert_close(actual._maxima(query[1], 1, skip), expected[2:], atol=atol, rtol=0)
            if query.dtype == torch.uint8:
                assert joint[::2, -1].tolist() == [1, 1]
    mixed = (dense[0], binary[1])
    torch.testing.assert_close(host.span_maxima(mixed), resident.span_maxima(mixed), atol=1e-4, rtol=0)
    eligible = torch.ones(host.spans, device=device, dtype=torch.bool)
    for queries in (mixed, (dense[0, 0], binary[1, 0])):
        torch.testing.assert_close(
            host.score_spans(queries, eligible), resident.score_spans(queries, eligible), atol=1e-4, rtol=0
        )
    assert host._copy_stream is stream
    assert torch.equal(torch.stack(host.codes), codes.cpu())
    assert torch.equal(host._pages[-1][1], codes[1, -53:].cpu())
    assert torch.equal(host._seed_codes([0, host.spans - 1], 0), resident._seed_codes([0, host.spans - 1], 0))
    for index in (host, resident):
        info = index.memory_breakdown()
        assert info["capacity_tokens"] == info["n_tokens"] == n
        assert info["hbm_router_bytes"] == 0
        assert info["host_binary_bytes"] == (32 * n if index is host else 0)
        assert info["hbm_binary_bytes"] == (0 if index is host else 32 * n)
        assert info["hbm_bytes_per_tok"] == (0 if index is host else 32)
        assert info["host_bytes_per_tok"] == (36 if index is host else 4)
        assert info["total_bytes_per_tok"] == 36
        assert index.memory_bytes()["binary_index_bytes"] == 32 * n


def test_host_residual_growth_and_calibration():
    with pytest.raises(ValueError, match="storage_tier"):
        ResidualBinaryIndexTorch(CFG, storage_tier="disk")
    host = ResidualBinaryIndexTorch(CFG, storage_tier="host")
    with pytest.raises(ValueError):
        host.reserve(-1)
    host.reserve(40)
    assert host._packed is None
    x = torch.randn(67, 64)
    host.append(range(39), (x[:39], x[:39]))
    assert host._packed.shape == (2, 40, 16)
    prefix = torch.stack(host.codes)
    host.append(range(39, 67), (x[39:], x[39:]))
    assert host.memory_breakdown()["capacity_tokens"] == 80
    assert host.memory_breakdown()["host_binary_bytes"] == 80 * 32
    assert torch.equal(prefix, torch.stack(host.codes)[:, :39])
    host.reserve(200)
    assert host._packed.shape == (2, 200, 16)
    assert all(x.shape == (67, 16) for x in host.codes)
    assert torch.equal(host._seed_codes([0, 1], 0), host.codes[0][:6])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires an NVIDIA device")
def test_host_residual_cross_stream_reuse():
    # The writer, transfer stream, and readers must agree without a host read
    # or device-wide synchronization between appending and launching the scans.
    n = 4 * 32768 + 9
    index = ResidualBinaryIndexTorch(storage_tier="host")
    index.reserve(n, device="cuda")
    writer = torch.cuda.current_stream()
    readers = [torch.cuda.Stream() for _ in range(2)]
    q = torch.randint(256, (2, 2, 16), dtype=torch.uint8, device="cuda")
    for reader in readers:
        reader.wait_stream(writer)
    codes = torch.randint(256, (2, n, 16), dtype=torch.uint8, device="cuda")
    positions = [32768 + 1, n - 1]
    codes[:, positions] = q
    index._store(codes)
    results = []
    for reader in readers:
        with torch.cuda.stream(reader):
            results.append(index.span_maxima(q, 32))
            results.append(index.span_maxima(q, 32))
    for reader in readers:
        writer.wait_stream(reader)
    for result in results:
        assert result.argmax(1).tolist() == [i // 32 for i in positions] * 2
        assert torch.equal(result, results[0])


def test_paged_index_and_recent():
    from runtime_cuda.bounded_recall import Projection

    p = Projection(2, torch.zeros(128), torch.eye(128))
    cfg = replace(CFG, span_size=256, hops=(1,))
    index = ResidualBinaryIndexTorch(cfg, (p, p))
    x = torch.randn(16641, 128).sign()
    for start in range(0, len(x), 5000):
        h = x[start : start + 5000]
        index.append(range(start, start + len(h)), (h, h))
    assert index.memory_bytes()["binary_index_bytes"] == len(x) * 32
    assert index.memory_bytes()["cold_token_bytes"] == len(x) * 4
    assert all(c.dtype == torch.uint8 and c.shape == (len(x), 16) for c in index.codes)
    needle = x[-2:-1] / 128**0.5
    noisy = torch.cat([torch.zeros(16, 128), needle])
    assert index.retrieve((noisy, noisy)) == [64]
    assert index.retrieve((noisy, noisy), exact_recent_len=257) != [64]
    assert index.retrieve((noisy, noisy), exact_recent_len=256) == [64]
    last = x[-1:] / 128**0.5
    assert index.retrieve((last, last), exact_recent_len=512) == [65]


def test_three_hops():
    from runtime_cuda.bounded_recall import Projection

    cfg = replace(CFG, span_size=2, hops=(6, 2, 2))
    p = Projection(0, torch.zeros(128), torch.eye(128))
    index = ResidualBinaryIndexTorch(cfg, (p, p))
    x = torch.randn(60, 128, generator=torch.Generator().manual_seed(2)).sign()
    for i in range(1, 6):
        x[2 * i] = x[0]
        x[2 * i, :i] *= -1
    x[20], x[30] = x[1], x[3]
    x[42], x[50] = x[21], x[31]
    x[22] = x[21]
    index.append(range(len(x)), (x, x))
    q = x[:1] / 128**0.5
    a, b, c = index.chain((q, q))
    assert a[:2] == [0, 1] and set(b) == {10, 15} and set(c) == {21, 25}
    assert index.retrieve((q, q)) == sorted(a + b + c)


@pytest.mark.parametrize("arch", ["gemma", "qwen"])
def test_constant_memory(arch):
    cache = BoundedCacheTorch(tiny(arch), replace(CFG, bridge=256, gist=16, span=16, window=128, stale_after=2))
    field = next(iter(cache.fields.values()))
    x = torch.ones(1, 2, 512, 16 if arch == "gemma" else 8)
    snapshots = []
    for i in range(64):
        field.update(x, x)
        if i == 7 or i == 63:
            snapshots.append(cache.memory_bytes())
    assert snapshots[0] == snapshots[1]
    assert field.length == 32768
    if arch == "gemma":
        assert field.gist is None and field.n == field.window
    else:
        assert field.gist.mass.sum(-1).tolist() == [[32768 - CFG.anchor - field.n] * 2]
        assert field.gist.stale.max() < field.cfg.stale_after
        pos = field._gist_positions()
        assert pos.min() == CFG.anchor and pos.max() < field.cfg.anchor + field.cfg.span


@pytest.mark.parametrize("base", ["emeans", "stream"])
def test_adaptive_decode(base):
    field = BoundedCacheTorch(tiny("qwen", trained=17), replace(CFG, base=base)).fields[1]
    k, v, q = torch.randn(3, 1, 2, 42, 8)
    for i in range(42):
        prefix, values, cursor = field._prefix(i >= 17)
        if i < 17:
            assert cursor == i
        elif base == "emeans":
            assert cursor == CFG.anchor + CFG.span + field.n
        else:
            assert cursor <= CFG.anchor + CFG.window + CFG.gist
        raw_q = q[..., i : i + 1, :]
        incoming = k[..., i : i + 1, :]
        if base == "stream" and i >= 17:
            start = i - field.window + 1
            keys = torch.cat([k[..., : CFG.anchor, :], k[..., start : i + 1, :]], -2)
            vals = torch.cat([v[..., : CFG.anchor, :], v[..., start : i + 1, :]], -2)
            ref = torch.nn.functional.scaled_dot_product_attention(
                field._rotate(raw_q, keys.size(-2) - 1), field._rotate(keys, 0), vals
            )
        elif base == "emeans":
            keys = torch.cat([*prefix, field._rotate(incoming, cursor)], -2)
            vals = torch.cat([*values, v[..., i : i + 1, :]], -2)
            ref = torch.nn.functional.scaled_dot_product_attention(
                field._rotate(raw_q, cursor), keys, vals, attn_mask=field._bias(k, keys.size(-2))
            )
        read = field.update(incoming, v[..., i : i + 1, :])
        if base == "emeans" or i >= 17:
            out = field.attend(raw_q, read, 8**-0.5)
            torch.testing.assert_close(out, ref, atol=2e-5, rtol=0.0)


@pytest.mark.parametrize("arch", ["qwen", "gemma"])
def test_open_stream_reset_and_server(tmp_path, arch):
    import json
    from types import SimpleNamespace

    from safetensors.torch import save_file
    from tokenizers import Tokenizer as Backend
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    from runtime_cuda import open_model, stream_tokens
    from runtime_cuda.server import Engine

    target = tiny(arch)
    vocab = {"<unk>": 0, "<eos>": 1, "<bos>": 2, **{str(i): i for i in range(3, 96)}}
    tok = PreTrainedTokenizerFast(
        tokenizer_object=Backend(WordLevel(vocab, unk_token="<unk>")),
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
    )
    tok.save_pretrained(tmp_path)
    target.config.save_pretrained(tmp_path)
    tensors = target.state_dict()
    if target.config.tie_word_embeddings:
        tensors.pop("lm_head.weight")
    name = "model.layers.1.mlp.gate_proj.weight"
    rows, width = tensors.pop(name).shape
    tensors[name + ".codes"] = torch.randint(2**31 - 1, (rows, width // 8), dtype=torch.int32)
    tensors[name + ".scales"] = torch.full((rows,), 0.025, dtype=torch.float16)
    tensors[name + ".s_in"] = torch.ones(width, dtype=torch.int8)
    save_file(tensors, tmp_path / "model.safetensors")
    meta = {"format": "lamq-1", "matrices": {name: {"shape": [rows, width], "bits": 4}}}
    (tmp_path / "lamq.json").write_text(json.dumps(meta))
    ids = list(range(2, 64))
    with open_model(tmp_path, device="cpu", global_kv="recall") as (model, _):
        assert model.bounded_cfg.mode == "bounded_recall"
        model.bounded_cfg = CFG
        stats = {}
        kw = {"max_tokens": 4, "temperature": 0.7, "seed": 82, "blocked_token": 5, "top_k": 7, "top_p": 0.9}
        first = list(stream_tokens(model, ids, stats_out=stats, **kw))
        assert len(first) == 4 and 5 not in first and stats["recall_triggered"]
        assert list(stream_tokens(model, ids, stats_out=stats, **kw)) == first
        assert stats["prompt_cached_tokens"] == len(ids) - CFG.query_tail_tokens
        assert list(stream_tokens(model, ids, eos_ids={first[0]}, **kw)) == first[:1]
        model.reset_bounded_session()
        assert model.bounded_session is None
    with open_model(tmp_path, device="cpu", global_kv="recall_qk") as (model, _):
        stats = {}
        assert len(list(stream_tokens(model, ids * 20, max_tokens=2, explicit_query_end=8, stats_out=stats))) == 2
        assert stats["qk_index_bytes"] > 0 and stats["reverse_anchor_bytes"] > 0
    with open_model(tmp_path, device="cpu") as (stock, _), pytest.raises(ValueError, match="context"):
        list(stream_tokens(stock, ids, max_tokens=1))
    with pytest.raises(ValueError, match="global-kv"), open_model(tmp_path, device="cpu", global_kv="bad"):
        pass
    args = SimpleNamespace(
        model=tmp_path,
        device="cpu",
        context=256,
        global_kv="bounded",
        drafter=None,
        prefill_chunk=13,
        prompt_cache=0,
        top_p=1.0,
    )
    engine = Engine(args)
    try:
        usage, _ = engine.run(
            {"ids": ids, "max_tokens": 2, "blocked_token": None, "temperature": 0.0, "seed": None, "tool_names": set()},
            lambda *args: None,
            lambda: False,
        )
        assert usage["prompt_tokens"] == len(ids)
    finally:
        engine.close()


@pytest.mark.parametrize("fmt", ["qwen4-packed-1", "inkling2-packed", "turbo4-packed-1", "inkling-stacked-mac-v1"])
def test_other_formats(tmp_path, fmt):
    import json

    from runtime_cuda import open_model

    (tmp_path / "manifest.json").write_text(json.dumps({"format": fmt}))
    with pytest.raises(ValueError, match="lamq_torch"), open_model(tmp_path, device="cpu", global_kv="bounded"):
        pass


@pytest.mark.parametrize("arch", ["qwen", "gemma"])
@torch.no_grad()
def test_query_stops_after_second_tap(arch):
    from contextlib import ExitStack

    model = tiny(arch)
    ids = [2, 8, 15, 21]
    seen = []
    outputs = []
    with ExitStack() as hooks:
        for i, layer in enumerate([*model.model.layers, model.lm_head]):

            def record(module, args, out, i=i):
                seen.append(i)
                outputs.append(out[0, 1:])

            hooks.enter_context(layer.register_forward_hook(record))
        model(torch.tensor([ids]), use_cache=False)
        seen.clear()
        h = extract_query_residuals_torch(model, ids, Tokenizer(), (1, 2))
    assert seen == [0, 1, 2]
    assert torch.equal(outputs[1], h[0]) and torch.equal(outputs[2], h[1])


@pytest.mark.parametrize("arch", ["qwen", "gemma"])
@torch.no_grad()
def test_bfloat16_cached_logits_are_exact(arch):
    model = tiny(arch).bfloat16()
    cache = BoundedCacheTorch(model, CFG)
    args = {}
    for part in ([2, 4, 5, 6, 7], [8], [9], [10]):
        reference = model(torch.tensor([part]), use_cache=True, **args)
        key = "cache" if hasattr(reference, "cache") else "past_key_values"
        args = {key: getattr(reference, key)}
        assert torch.equal(cache.step(part, keep=len(part)), reference.logits)


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires an NVIDIA device")


def test_qwen35_conv_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert br.patch_qwen35_causal_conv1d() is False


def test_qwen35_conv_dispatch():
    module = SimpleNamespace(causal_conv1d_fn=Mock(), causal_conv1d_update=Mock())
    fwd, update = Mock(), Mock()
    br._install_conv(module, fwd, update)
    fn = module.causal_conv1d_fn
    weight = torch.randn(8, 4)
    x = torch.randn(1, 8, 5)
    fn(x, weight, activation="silu")
    fn._lamq_orig.assert_called_once_with(x, weight, None, activation="silu")
    gpu_input = Mock(is_cuda=True, ndim=3, shape=x.shape)
    gpu_input.transpose.return_value = x.transpose(1, 2)
    gpu_input.dtype = x.dtype
    fwd.return_value = (x.transpose(1, 2), None)
    for key in (
        "seq_idx",
        "initial_state",
        "return_final_states",
        "final_states_out",
        "cu_seqlens",
    ):
        fn(gpu_input, weight, **{key: False})
        fn._lamq_orig.assert_called_with(gpu_input, weight, None, activation=None, **{key: False})
    fwd.assert_not_called()
    assert torch.equal(fn(gpu_input, weight, use_cache=False, seq_idx=None), x)
    fwd.assert_called_once()
    module.causal_conv1d_update(x, x, weight)
    module.causal_conv1d_update._lamq_orig.assert_called_once()
    update.assert_not_called()


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("activation", ["silu", None])
@torch.no_grad()
def test_qwen35_fla_convolution(dtype, activation):
    pytest.importorskip("fla.modules.causal_conv1d")
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as moe

    assert br.patch_qwen35_causal_conv1d()
    fn, update = qwen.causal_conv1d_fn, qwen.causal_conv1d_update
    assert br.patch_qwen35_causal_conv1d()
    assert fn is qwen.causal_conv1d_fn and update is qwen.causal_conv1d_update
    for module in (qwen, moe):
        assert module.causal_conv1d_fn._lamq_fla_patched
        assert module.causal_conv1d_update._lamq_fla_patched

    torch.manual_seed(7)
    options = {"device": "cuda", "dtype": dtype}
    x = torch.randn(2, 71, 96, **options).transpose(1, 2)
    weight = torch.randn(96, 4, **options) / 4
    bias = torch.randn(96, **options) / 4 if activation else None
    tolerance = 2e-2 if dtype == torch.bfloat16 else 1e-3
    expected = fn._lamq_orig(x, weight, bias, activation=activation)
    actual = fn(x, weight, bias, activation, use_cache=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=tolerance)
    assert torch.equal(fn(x, weight, bias, activation, return_final_states=False), expected)

    state = torch.randn(2, 96, 4, **options)
    reference = state.clone()
    token = x[..., :1]
    expected = update._lamq_orig(token, reference, weight, bias, activation=activation)
    actual = update(token, state, weight, bias, activation)
    torch.testing.assert_close(actual, expected, rtol=0, atol=tolerance)
    assert torch.equal(state, reference)


def _query_session(arch, device, trained=512):
    model = tiny(arch, device, trained=trained)
    if arch == "qwen" and device == "cuda":
        model.bfloat16()
    session = BoundedRecallSessionTorch(model, Tokenizer(), replace(CFG, qk_bits=1, readout_window=204))
    # The default taps coincide in a four-layer decoder. Exercise distinct outputs.
    session.taps = (1, 2)
    session.reset()
    return session


def _query_ids(length, start=0):
    return [3 + (start + i) % 89 for i in range(length)]


def _cache_snapshot(cache):
    def snapshot(value):
        if isinstance(value, torch.Tensor):
            return value.contiguous().reshape(-1).view(torch.uint8).clone()
        if isinstance(value, dict):
            return {i: snapshot(x) for i, x in value.items()}
        if isinstance(value, (tuple, list)):
            return tuple(snapshot(x) for x in value)
        return value

    fields = {i: (f.length, f.first, f.n, f.window, f.decode_limit, f.state) for i, f in cache.fields.items()}
    names = (
        "keys",
        "values",
        "cumulative_length",
        "conv_states",
        "recurrent_states",
        "has_previous_state",
    )
    native = [{k: getattr(layer, k) for k in names if hasattr(layer, k)} for layer in cache.cache.layers]
    return snapshot((cache.position, fields, native))


def _assert_query(actual, expected, *, cached=False):
    if actual[0][0].dtype == torch.float32:
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-3)
    else:
        br._check_replay(actual, expected, cached=cached)


def test_bfloat16_cached_replay_checks_both_errors_per_output():
    hidden = torch.full((64, 16), 256.0, dtype=torch.bfloat16)
    head = torch.ones((1, 64, 8), dtype=torch.bfloat16)
    reference = (hidden,), {3: head}
    # Two bfloat16 steps at 256 are within the cached tolerance.
    br._check_replay(((hidden + 4,), {3: head}), reference, cached=True)
    with pytest.raises(ValueError, match="relative L2 error"):
        br._check_replay(((hidden + 6,), {3: head}), reference, cached=True)

    # A single outlier has little effect on the norm. Its limit must use
    # the scale of this head, independent of the much larger hidden states.
    outlier = head.clone()
    outlier[0, 0, 0] += 0.078125
    br._check_replay(((hidden,), {3: outlier}), reference, cached=True)
    outlier[0, 0, 0] += 0.0078125
    with pytest.raises(ValueError, match="maximum absolute error"):
        br._check_replay(((hidden,), {3: outlier}), reference, cached=True)


def test_bfloat16_stateless_replay_uses_tighter_scale_limit():
    reference = torch.full((8,), 256.0, dtype=torch.bfloat16)
    br._check_replay(((reference + 2,), None), ((reference,), None), cached=False)
    with pytest.raises(ValueError, match="maximum absolute error"):
        br._check_replay(((reference + 4,), None), ((reference,), None), cached=False)


@pytest.mark.parametrize("cached", [False, True])
def test_float32_replay_keeps_absolute_limit(cached):
    reference = torch.full((8,), 256.0)
    with pytest.raises(ValueError, match="maximum absolute error"):
        br._check_replay(((reference + 0.002,), None), ((reference,), None), cached=cached)


def _stateless_query(session, ids, *, eager=False):
    observe = session._observe(queries=True, keys=False)
    forward = session._eager_query_hidden if eager else session._query_hidden
    return forward(ids, observe), observe.q


@pytest.mark.parametrize("arch", ["gemma", "qwen"])
@pytest.mark.parametrize("cached", [False, True])
@torch.no_grad()
def test_query_buffers_on_cpu(arch, cached):
    session = _query_session(arch, "cpu")
    runner = session._cached_runner if cached else session._stateless_runner
    for n, length in ((3, 13), (29, 1), (73, 200)):
        session.reset()
        session.archive(_query_ids(n))
        ids = _query_ids(length, start=n)
        before = _cache_snapshot(session.cache)
        observe = session._observe(queries=True, keys=False)
        cache = session.cache if cached else None
        if cached:
            assert runner.eligible(cache, length)
            expected = br.RecallSession._query_with_cache(session, ids)
            skip = 0
        else:
            expected = _stateless_query(session, ids, eager=True)
            ids, skip = br.query_input(session.tokenizer, ids, session.cache.base.config)
        bucket = runner.bucket(session.cache.base, session.taps, len(ids), observe, cache)
        bucket.ids.zero_()
        bucket.ids[0, : len(ids)].copy_(torch.tensor(ids))
        if cached:
            runner._load(bucket, cache, length)
        with runner._attached(bucket, cache) as forward:
            forward()
        _assert_query(bucket.result(observe, len(ids), skip), expected, cached=cached)
        torch.testing.assert_close(_cache_snapshot(session.cache), before, rtol=0, atol=0)
    assert session.query_graph_stats[runner.name + "_captures"] == 0


@torch.no_grad()
def test_cached_query_rejects_bad_head_and_releases_graph(monkeypatch):
    session = _query_session("gemma", "cpu")
    session.archive(_query_ids(19))
    ids = _query_ids(13)
    runner = session._cached_runner
    observe = session._observe(queries=True, keys=False)
    expected = br.RecallSession._query_with_cache(session, ids)
    graph = Mock()
    stateless = session._stateless_runner
    captured = []

    def capture(bucket, cache, observe, reference):
        captured.append((runner.pool, runner.side))
        with runner._attached(bucket, cache) as forward:
            forward()
        bucket.graph = graph
        graph.replay.side_effect = lambda: bucket.q_bufs[3].fill_(torch.nan)
        return reference

    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    monkeypatch.setattr(torch.cuda, "Stream", object)
    monkeypatch.setattr(stateless, "replay", Mock(return_value=True))
    assert session._run_query_graph(stateless, ids, observe)
    pool, side, buckets = stateless.pool, stateless.side, stateless.buckets.copy()
    assert pool and side and buckets
    monkeypatch.setattr(runner, "_capture", capture)
    actual = session._run_query_graph(runner, ids, observe, cache=session.cache)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    graph.reset.assert_called_once()
    assert captured[0][0] is not pool and captured[0][1] is not side
    assert runner.pool is runner.side is None
    assert not stateless.disabled and stateless.pool is pool and stateless.side is side
    assert stateless.buckets == buckets
    assert runner.disabled and not runner.buckets and not observe.q
    assert session.query_graph_stats["cached_fallbacks"] == 1
    assert "maximum absolute error" in session.query_graph_stats["last_error"]


@pytest.mark.parametrize("arch", ["gemma", "qwen"])
def test_cached_query_guards(arch):
    session = _query_session(arch, "cpu", trained=32)
    eligible = session._cached_runner.eligible
    assert not eligible(session.cache, 1)
    session.archive(_query_ids(29))
    assert eligible(session.cache, 3)
    assert not eligible(session.cache, 4)
    session.archive(_query_ids(4))
    assert eligible(session.cache, 1) == (arch == "qwen")
    assert not eligible(session.cache, 256)


@torch.no_grad()
def test_gemma_shared_sliding_layer_without_keys():
    session = _query_session("gemma", "cpu")
    session.archive(_query_ids(19))
    cache = session.cache
    layers = cache.cache.layers
    assert cache.base.layers[2].self_attn.is_kv_shared_layer
    # Some Transformers versions omit shared layers, others leave empty entries.
    if len(layers) == 2:
        layers.append(SimpleNamespace(keys=None, values=None))
    assert layers[2].keys is None
    assert session._cached_runner.eligible(cache, 13)
    native = br._ReadOnlyNativeCache(cache, torch.arange(64)[None])
    assert set(native.sliding) == {0}
    native.load(cache)
    layers[0].keys = None
    assert not session._cached_runner.eligible(cache, 13)


@requires_cuda
@pytest.mark.parametrize("arch", ["gemma", "qwen"])
@torch.no_grad()
def test_stateless_query_graphs(arch):
    session = _query_session(arch, "cuda", trained=2048)
    stats = session.query_graph_stats
    assert session.qk_index is not None
    for length in (13, 64, 95, 200):
        ids = _query_ids(length)
        if length == 64:
            ids[0] = Tokenizer.bos_token_id
        expected = _stateless_query(session, ids, eager=True)
        actual = _stateless_query(session, ids)
        _assert_query(actual, expected)
        assert actual[1]
    assert stats["stateless_captures"] == 3 and stats["stateless_replays"] == 4, stats
    session.reset()
    # An external reader can supply the archive without a BoundedCacheTorch.
    session.cache = object()
    ids = _query_ids(18, start=5)
    _assert_query(_stateless_query(session, ids), _stateless_query(session, ids, eager=True))
    assert stats["stateless_captures"] == 3 and stats["stateless_replays"] == 5
    _assert_query((session._query_hidden(ids), None), (session._eager_query_hidden(ids), None))
    assert stats["stateless_captures"] == 4
    assert stats["stateless_fallbacks"] == 0, stats
    ids = _query_ids(1024)  # Adding the start token exceeds the largest bucket.
    _assert_query(_stateless_query(session, ids), _stateless_query(session, ids, eager=True))
    assert stats["stateless_fallbacks"] == 1 and stats["last_error"] is None
    session.close_query_graphs()
    assert not session._stateless_runner.buckets


@requires_cuda
@pytest.mark.parametrize("arch", ["gemma", "qwen"])
@torch.no_grad()
def test_cached_query_graphs(arch, monkeypatch):
    session = _query_session(arch, "cuda")
    stats = session.query_graph_stats
    for n in (3, 29, 73):
        session.reset()
        session.archive(_query_ids(n))
        before = _cache_snapshot(session.cache)
        for length in (13, 1, 64, 95, 200):
            ids = _query_ids(length, start=n)
            expected = br.RecallSession._query_with_cache(session, ids)
            with monkeypatch.context() as patch:
                if n != 3:
                    patch.setattr(
                        session,
                        "_fork",
                        lambda: pytest.fail("A replay forked the archive"),
                    )
                actual = session._query_with_cache(ids)
            _assert_query(actual, expected, cached=True)
            assert actual[1]
            torch.testing.assert_close(_cache_snapshot(session.cache), before, rtol=0, atol=0)
    assert stats["cached_captures"] == 3 and stats["cached_replays"] == 15, stats
    assert stats["cached_fallbacks"] == 0 and stats["last_error"] is None, stats
    ids = _query_ids(13)
    expected = _stateless_query(session, ids)
    stateless, cached = session._stateless_runner, session._cached_runner
    assert stateless.pool != cached.pool and stateless.side != cached.side
    assert stateless.buckets and cached.buckets
    # A new cached bucket fails its first replay. The old stateless graph must still run.
    cached.close()
    with monkeypatch.context() as patch:
        patch.setattr(br, "_check_replay", Mock(side_effect=ValueError("forced mismatch")))
        session._query_with_cache(ids)
    assert cached.disabled and not cached.buckets and cached.pool is cached.side is None
    _assert_query(_stateless_query(session, ids), expected)
    assert stats["stateless_captures"] == 1 and stats["stateless_replays"] == 2
    session.taps = (0, 2)
    session.reset()
    assert not session._cached_runner.buckets and not session._stateless_runner.buckets


@requires_cuda
@pytest.mark.parametrize("cached", [False, True])
@torch.no_grad()
def test_query_capture_failure_is_transactional(monkeypatch, cached):
    session = _query_session("gemma", "cuda")
    session.archive(_query_ids(17))
    ids = _query_ids(13)
    before = _cache_snapshot(session.cache)
    expected = (
        br.RecallSession._query_with_cache(session, ids) if cached else _stateless_query(session, ids, eager=True)
    )
    modules = [session.cache.base.layers[i].self_attn for i in session.cache.owners]
    original = [(m.forward, tuple(m.q_norm._forward_hooks)) for m in modules]
    capture = Mock(side_effect=RuntimeError("forced capture failure"))
    monkeypatch.setattr(torch.cuda, "graph", capture)
    for _ in range(2):
        actual = session._query_with_cache(ids) if cached else _stateless_query(session, ids)
        _assert_query(actual, expected, cached=cached)
        assert original == [(m.forward, tuple(m.q_norm._forward_hooks)) for m in modules]
    capture.assert_called_once()
    runner = session._cached_runner if cached else session._stateless_runner
    assert runner.disabled and not runner.buckets
    assert session.query_graph_stats[runner.name + "_fallbacks"] == 2
    assert "forced capture failure" in session.query_graph_stats["last_error"]
    torch.testing.assert_close(_cache_snapshot(session.cache), before, rtol=0, atol=0)


def test_native_qwen35_conv1d_restores_original_inside_context(monkeypatch):
    import sys

    orig_fn, orig_upd = Mock(name="orig_fn"), Mock(name="orig_upd")
    fake_mod = SimpleNamespace(causal_conv1d_fn=orig_fn, causal_conv1d_update=orig_upd)
    br._install_conv(fake_mod, Mock(name="fla_fwd"), Mock(name="fla_upd"))
    patched_fn, patched_upd = fake_mod.causal_conv1d_fn, fake_mod.causal_conv1d_update
    assert patched_fn._lamq_fla_patched and patched_upd._lamq_fla_patched
    monkeypatch.setitem(sys.modules, "transformers.models.qwen3_5.modeling_qwen3_5", fake_mod)
    with br._native_qwen35_conv1d():
        assert fake_mod.causal_conv1d_fn is orig_fn
        assert fake_mod.causal_conv1d_update is orig_upd
    assert fake_mod.causal_conv1d_fn is patched_fn
    assert fake_mod.causal_conv1d_update is patched_upd
