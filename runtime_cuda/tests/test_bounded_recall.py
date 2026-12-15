"""Small, randomly initialized text decoders. No pretrained weights required."""

from dataclasses import replace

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
    RecallCases,
    check_adaptive_session,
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
@pytest.mark.parametrize("mode", ADAPTIVE_MODES)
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
