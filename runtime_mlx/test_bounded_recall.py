"""Local parity tests using tiny hybrid text decoders."""

import itertools
from dataclasses import replace

import numpy as np
import pytest

from runtime_cuda.tests.bounded_recall_cases import (
    ADAPTIVE_MODES,
    PQ_MODES,
    TINY_XL,
    XL_MODE,
    ProductKeyCases,
    RecallCases,
    check_adaptive_session,
    check_exact_turn,
    check_overflow_turn,
    pq_recall_scores,
)
from runtime_mlx._bounded_common import (
    allocate_windows,
    collect_peaks,
    first_seeds,
    trimmed_z_np,
)
from runtime_mlx.bounded_kv_config import (
    BOUNDED_HELP,
    BoundedKVConfig,
    double_hadamard_basis_np,
    format_replay_intervals,
    format_replay_tokens,
    is_bounded_kv_mode,
    parse_bounded_kv_config,
    resolve_base_kind,
    split_prompt_for_recall,
)

mx = pytest.importorskip("mlx.core")

from runtime_mlx import bounded_recall as br
from runtime_mlx.bounded_recall import (
    BoundedAttnCacheMLX,
    BoundedRecallSessionMLX,
    ResidualBinaryIndexMLX,
    extract_query_residuals_mlx,
    fit_projection,
    install_bounded_kv_mlx,
    pack_signs,
)


class Tokenizer:
    bos_token_id = 2
    eos_token_id = 95
    all_special_ids = (2, 95)

    def encode(self, text, **kwargs):
        return [3]

    def decode(self, ids, **kwargs):
        return "".join({3: "\n", 4: "\n\n"}.get(i, "x") for i in ids)

    def convert_tokens_to_ids(self, text):
        return {"<|im_end|>": 95, "<turn|>": 94, "<end_of_turn>": 93}.get(text)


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


def tiny(arch, *, trained=32, k_eq_v=True):
    from mlx_lm.models import gemma4_text as g
    from mlx_lm.models import qwen3_5 as q

    mx.random.seed(42)
    common = {
        "vocab_size": 96,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "head_dim": 8,
        "max_position_embeddings": trained,
    }
    if arch == "gemma":
        model = g.Model(
            g.ModelArgs(
                **common,
                num_key_value_heads=1,
                num_global_key_value_heads=1,
                global_head_dim=16,
                hidden_size_per_layer_input=8,
                vocab_size_per_layer_input=96,
                attention_k_eq_v=k_eq_v,
                num_kv_shared_layers=2,
                sliding_window=8,
                layer_types=["sliding_attention", "full_attention"] * 2,
            )
        )
    else:
        model = q.TextModel(
            q.TextModelArgs(
                **common,
                num_key_value_heads=2,
                linear_num_key_heads=2,
                linear_num_value_heads=2,
                linear_key_head_dim=8,
                linear_value_head_dim=8,
                full_attention_interval=2,
            )
        )
    model.eval()
    return model


@pytest.mark.parametrize("arch", ["gemma", "qwen"])
def test_xl_native_parity(arch):
    stock, model = (tiny(arch, trained=48) for _ in range(2))
    model.update(stock.parameters())
    session = BoundedRecallSessionMLX(model, Tokenizer(), parse_bounded_kv_config("adaptive_bf16_16k"))
    cache = stock.make_cache()

    def step(ids):
        return stock(mx.array([ids]), cache=cache)[0, -1]

    check_exact_turn(session, step, lambda a, b: mx.array_equal(a, b).item())


@pytest.mark.parametrize("arch", ["gemma", "qwen"])
@pytest.mark.parametrize("trained", [48, 96, 192])
def test_xl_overflow_and_reuse(arch, trained, monkeypatch):
    session = BoundedRecallSessionMLX(tiny(arch, trained=trained), Tokenizer(), TINY_XL)
    check_overflow_turn(session, lambda x: mx.isfinite(x).all().item(), monkeypatch)


class TestProductKeys(ProductKeyCases):
    keys = br.CompactNoPEKeyIndexMLX
    fit = staticmethod(br.emeans_pq_fit_mlx)
    array = staticmethod(mx.array)


def test_pq_presets_and_validation():
    cfg = parse_bounded_kv_config("recall-pq")
    for mode, window, budget in zip(PQ_MODES, (4096, 8192), (3072, 6144), strict=True):
        preset = parse_bounded_kv_config(mode)
        assert preset.mode == mode and mode in BOUNDED_HELP
        assert preset == replace(cfg, mode=mode, readout_window=window, replay_budget=budget)
        assert preset.qk_pq and preset.qk_bits == 2 and preset.query_novelty_tokens == 96
        assert preset.enable_recall and preset.diverse_blocks and preset.adaptive_recall
    for mode in ADAPTIVE_MODES:
        legacy = parse_bounded_kv_config(mode)
        assert not legacy.qk_pq and legacy.query_novelty_tokens == 0
    for field, value in (
        ("qk_pq", 1),
        ("qk_bits", 0),
        ("qk_keep_head_fraction", 0),
        ("qk_keep_head_fraction", 1.1),
        ("qk_min_active_heads", 0),
        ("qk_rank", 0),
        ("qk_rank", True),
        ("qk_pq_subspaces", 0),
        ("qk_pq_centroids", 0),
        ("qk_pq_centroids", 257),
        ("qk_page_tokens", 0),
        ("qk_page_tokens", 65),
        ("qk_top_page_fraction", float("nan")),
        ("qk_top_page_fraction", 1.5),
        ("qk_min_pages", -1),
        ("qk_storage_tier", "disk"),
        ("query_novelty_tokens", -1),
        ("query_novelty_tokens", 0.5),
    ):
        with pytest.raises(ValueError, match=field):
            replace(cfg, **{field: value})


@pytest.mark.parametrize("hierarchical", [False, True])
def test_pq_cross_backend(hierarchical):
    torch = pytest.importorskip("torch")
    from runtime_cuda.bounded_recall import CompactNoPEKeyIndexTorch

    expected = pq_recall_scores(CompactNoPEKeyIndexTorch, torch.tensor, hierarchical=hierarchical)
    actual = pq_recall_scores(br.CompactNoPEKeyIndexMLX, mx.array, hierarchical=hierarchical)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, b, rtol=4e-3, atol=0.01)


class TestCompactRecall(RecallCases):
    cfg = CFG
    array = staticmethod(mx.array)
    backend = br
    other_framework = "torch"
    keys = br.NoPEKeyIndexMLX
    reverse = br.ReverseAnchorIndexMLX

    @staticmethod
    def session(arch, cfg, projections=None):
        return BoundedRecallSessionMLX(tiny(arch), Tokenizer(), cfg, projections)


@pytest.mark.parametrize("mode", ADAPTIVE_MODES + PQ_MODES)
@pytest.mark.parametrize("arch", ["gemma", "qwen"])
def test_adaptive_session(arch, mode, monkeypatch):
    session = BoundedRecallSessionMLX(tiny(arch), Tokenizer(), parse_bounded_kv_config(mode))
    check_adaptive_session(session, monkeypatch, opening=arch == "gemma")


def test_nope_masks():
    from types import SimpleNamespace

    tail = br.nope_mask_for_rope(SimpleNamespace(dims=64), 256)
    assert tail.sum() == 192 and tail[64:].all()
    rope = SimpleNamespace(dims=512, traditional=False, _freqs=mx.array([1] * 64 + [mx.inf] * 192))
    mask = br.nope_mask_for_rope(rope, 512)
    assert mask.sum() == 384 and mask[64:256].all() and mask[320:].all()
    assert br._select_dims(mask)(mx.arange(512)).tolist() == np.flatnonzero(mask).tolist()
    rope.traditional = True
    assert br.nope_mask_for_rope(rope, 512)[128:].all()


@pytest.fixture
def index_backends():
    torch = pytest.importorskip("torch")
    from runtime_cuda.bounded_recall import NoPEKeyIndexTorch, ReverseAnchorIndexTorch

    return (
        (mx.array, br.NoPEKeyIndexMLX, br.ReverseAnchorIndexMLX),
        (torch.tensor, NoPEKeyIndexTorch, ReverseAnchorIndexTorch),
    )


@pytest.mark.parametrize("n", [128, 129, 512, 513, 8192])
@pytest.mark.parametrize("soft", [False, True])
def test_adaptive_cross_backend(index_backends, n, soft):
    x = np.random.default_rng(42).standard_normal((8, n + 4)).astype(np.float32)
    x[0:2] = 0
    x[1, 4 :: n // 20] = 8
    x[2:, -1] = 9
    x[:, :4] = 1e6
    active = np.arange(4, n + 4)
    eligible = np.ones(n, bool)
    cold = np.arange(n * 32, dtype=np.int32)
    votes, selections = [], []
    for array, key_type, _ in index_backends:
        index = key_type(parse_bounded_kv_config("recall_qk"))
        votes.append(index._robust_votes(array(x), active, soft=soft))
        scores = trimmed_z_np(votes[-1])
        peaks = collect_peaks([(scores, eligible)], first_seeds(scores, eligible, 8))
        intervals, count = allocate_windows(peaks, len(cold))
        replay = format_replay_intervals(cold, intervals, [3], special_ids={2, 95})
        selections.append((list(peaks), intervals, count, replay))
    np.testing.assert_array_equal(votes[0], votes[1])
    assert selections[0] == selections[1]


@pytest.mark.parametrize("mode", ADAPTIVE_MODES + (XL_MODE,))
@pytest.mark.parametrize("diffuse", [False, True])
def test_multiscale_replay_cross_backend(index_backends, mode, diffuse):
    from runtime_cuda.tests.test_bounded_recall import TestCompactRecall as TorchRecall

    mlx_votes, mlx_intervals = TestCompactRecall()._adaptive_archive(mode, diffuse)
    torch_votes, torch_intervals = TorchRecall()._adaptive_archive(mode, diffuse)
    for a, b in zip(mlx_votes, torch_votes, strict=True):
        np.testing.assert_array_equal(a, b)
    assert mlx_intervals == torch_intervals


@pytest.mark.parametrize("bits", [1, 2])
def test_attention_index_cross_backend(bits, index_backends):
    rng = np.random.default_rng(42)
    cfg = BoundedKVConfig(qk_bits=bits, span_size=32)
    keys = rng.standard_normal((1, 1103, 384)).astype(np.float16)
    q = rng.standard_normal((2, 2, 5, 384)).astype(np.float16)
    doc = rng.standard_normal((2, 2, 1103, 384)).astype(np.float16)
    eligible = np.ones(35, bool)
    eligible[1] = False
    results = []
    for array, key_type, reverse_type in index_backends:
        index = key_type(cfg, [0, 0])
        reverse = reverse_type(cfg, [0, 0], scales=[0.125, 0.25])
        reverse.set_anchors(array(keys[:, :10]))
        for part in (slice(0, 501), slice(501, None)):
            index.append(array(keys[:, part]))
            reverse.append(array(doc[:, :, part]))
        codes, scales = index._pages[0][0]
        scores = index.score_spans(array(q), eligible)
        results.append(tuple(map(np.asarray, (codes, scales, scores, reverse.score_spans(eligible)))))
    np.testing.assert_array_equal(results[0][0], results[1][0])
    for a, b in zip(results[0][1:], results[1][1:], strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=5e-4)


def test_opening_question_runtime():
    from runtime_mlx import Runtime

    model = tiny("gemma")
    install_bounded_kv_mlx(model, replace(CFG, qk_bits=2))
    rt = Runtime(model, Tokenizer())
    ids = [2, *range(8, 68), 95, 10]
    result = rt.generate(ids, explicit_query_end=7, max_tokens=1)
    assert result.stats["reverse_anchor_bytes"] > 0
    assert rt._bounded_session.index.cold_ids.tolist() == ids[7:-2]
    assert rt._bounded_session.query_prefix_skip == 1


@pytest.mark.parametrize("arch", ["gemma", "qwen"])
@pytest.mark.parametrize("base", ["stream", "emeans"])
def test_stock(arch, base):
    model = tiny(arch)
    ids = mx.arange(2, 10)[None]

    def run():
        c = model.make_cache()
        return mx.concatenate(
            [model(ids[:, :5], cache=c), *[model(ids[:, i : i + 1], cache=c) for i in range(5, 8)]], 1
        )

    expected = run()
    mx.eval(expected)
    install_bounded_kv_mlx(model, replace(CFG, base=base))
    np.testing.assert_allclose(np.array(run()), np.array(expected), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("arch", ["gemma", "qwen"])
def test_reuse(arch):
    model = tiny(arch)
    s = BoundedRecallSessionMLX(model, Tokenizer(), CFG)
    ids = list(range(8, 68))
    stats = {}
    assert len(list(s.stream_answer(ids, max_tokens=4, stats_out=stats))) == 4
    assert stats["recall_triggered"]
    assert stats["index_bytes"] == 56 * 32
    assert stats["cold_token_bytes"] == 56 * 4
    assert s.archived_ids == ids[:-4]
    list(s.stream_answer(ids + [8, 9, 10], max_tokens=3, stats_out=stats))
    assert stats["prompt_cached_tokens"] == 56
    assert stats["zca_fit_ms"] == 0


def test_modes_and_defaults():
    for raw, name in [
        ("BOUNDED", "bounded"),
        ("BoUnded-emeans", "bounded_emeans"),
        ("bounded-stream", "bounded_stream"),
        ("recall", "bounded_recall"),
        ("recall-multihop", "bounded_recall_multihop"),
    ]:
        assert is_bounded_kv_mode(raw)
        assert parse_bounded_kv_config(raw).mode == name
    for other in (None, "lm4", "q4", "recall2"):
        assert not is_bounded_kv_mode(other)
    cfg = parse_bounded_kv_config("recall")
    assert cfg.enable_recall and cfg.hops == (10,)
    assert parse_bounded_kv_config("recall_multihop").hops == (6, 2, 2)
    assert resolve_base_kind(cfg, num_kv_heads=4) == "emeans"
    assert resolve_base_kind(cfg, num_kv_heads=1) == "stream"
    assert resolve_base_kind(cfg, num_kv_heads=4, use_k_eq_v=True) == "stream"
    assert resolve_base_kind(replace(cfg, base="emeans"), num_kv_heads=1) == "emeans"
    assert replace(cfg, base="stream").exact_recall_threshold == 1088
    assert cfg.exact_recall_threshold == 576


@pytest.mark.parametrize("marker", [93, 94, 95])
@pytest.mark.parametrize("paragraph", [[3, 3], [4]])
def test_split(marker, paragraph):
    doc, question, suffix = [10] * 340 + paragraph, [11] * 28, [marker, 30, 31, 32]
    assert split_prompt_for_recall(doc + question + suffix, Tokenizer()) == (doc, question, suffix)
    assert split_prompt_for_recall(doc + question, Tokenizer()) == (doc, question, [])
    assert split_prompt_for_recall(doc + question + suffix, Tokenizer(), explicit_query_start=100) == (
        doc[:100],
        doc[100:] + question,
        suffix,
    )
    assert split_prompt_for_recall(doc * 5 + question + suffix, Tokenizer(), explicit_query_start=100) == (
        doc * 5,
        question,
        suffix,
    )


def test_raw_tail_replay():
    doc = [8] * 500
    assert split_prompt_for_recall(doc, Tokenizer()) == (doc[:-128], doc[-128:], [])
    for ids in ([], [8], [95, 9], [8] * 100 + [4, 9], [8, 95] + [8] * 42):
        body, question, suffix = split_prompt_for_recall(ids, Tokenizer())
        assert body + question + suffix == ids
    assert format_replay_tokens(np.arange(11), 3, [3, 0], [23], margin=0) == [0, 1, 2, 23, 9, 10, 23]


def test_replay_crosses_span_boundary_once():
    ids = np.arange(171 * 256, dtype=np.int32)
    edge = 131 * 256
    replay = format_replay_tokens(ids, 256, [131], [-1])
    assert replay == [*range(edge - 24, edge + 256 + 24), -1]
    assert replay[13:39] == ids[edge - 11 : edge + 15].tolist()
    assert format_replay_tokens(ids, 256, [131, 0, 130, 131], [-1, -2]) == [
        *range(280),
        -1,
        -2,
        *range(edge - 256 - 24, edge + 256 + 24),
        -1,
        -2,
    ]


@pytest.mark.parametrize("opening,closing", [("<|turn>", "<turn|>"), ("<|im_start|>", "<|im_end|>")])
def test_user_header_precedes_replay(opening, closing):
    from types import SimpleNamespace

    from tokenizers import Tokenizer as Backend
    from tokenizers import models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from runtime_mlx import Runtime, encode_messages
    from runtime_mlx.runtime import chat_query_start
    from runtime_mlx.server import Engine

    symbols = ["<unk>", opening, closing, "\n", "user", "model", "assistant", "first", "answer", "next", "last"]
    backend = Backend(models.WordLevel({s: i for i, s in enumerate(symbols)}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", additional_special_tokens=symbols[1:4])
    tok.chat_template = (
        "{% for m in messages %}" + opening + "{{ m.role }}\n{{ m.content | trim }}" + closing + "\n{% endfor %}"
        "{% if add_generation_prompt %}" + opening + "model\n{% endif %}"
    )
    model = tiny("gemma")
    install_bounded_kv_mlx(model, CFG)
    server = Engine.__new__(Engine)
    server.fmt, server.tok, server.rt = "lamq", tok, Runtime(model, tok)
    server.args = SimpleNamespace(context=256, max_tokens=2, temp=0.0, top_p=1.0, reasoning_effort="none")
    top = [{"role": "user", "content": "first answer next " + "last " * 32}]
    job = server.prepare({"messages": top, "anchor_query_tokens": 3})
    a, b = job["query_prefix_skip"], job["explicit_query_end"]
    assert job["ids"][a:b] == tok.encode("first answer next")
    result = server.rt.chat(top, explicit_query_end=3, max_tokens=1)
    assert result.stats["reverse_anchor_bytes"] > 0
    assert server.rt._bounded_session.index.cold_ids.tolist() == tok.encode("last " * 32)
    server.rt.reset_bounded_session()
    messages = [{"role": "user", "content": "first"}]
    previous = []
    for question in ("next", "last"):
        messages.extend([{"role": "assistant", "content": "answer"}, {"role": "user", "content": question}])
        ids = encode_messages(tok, messages)
        start = chat_query_start(tok, messages, ids)
        job = server.prepare({"messages": messages})
        assert job["ids"] == ids and job["explicit_query_start"] == start
        body, query, suffix = split_prompt_for_recall(ids, tok, explicit_query_start=start)
        assert body[: len(previous)] == previous
        assert tok.convert_ids_to_tokens(body[-3:]) == [opening, "user", "\n"]
        assert tok.convert_ids_to_tokens(query) == [question]
        assert tok.convert_ids_to_tokens(suffix) == [closing, "\n", opening, "model", "\n"]
        last = list(server.rt.stream_chat(messages, max_tokens=1))[-1]
        assert last.stats["prompt_cached_tokens"] == len(previous)
        assert server.rt._bounded_session.archived_ids == body
        previous = body
    for content in ("", "   "):
        messages[-1]["content"] = content
        assert chat_query_start(tok, messages, encode_messages(tok, messages)) is None


@pytest.mark.parametrize("fmt", ["qwen4-packed-1", "turbo4-packed-1", "inkling2-packed", "inkling-stacked-mac-v1"])
def test_format_guard(monkeypatch, fmt, tmp_path):
    from runtime_mlx import runtime

    monkeypatch.setattr(runtime, "detect_format", lambda path: fmt)
    for load in (runtime.load, runtime.Runtime.load):
        with pytest.raises(ValueError, match="opgraph-packed-1.*lamq"):
            load(tmp_path, global_kv="recall")


@pytest.mark.parametrize("n,d", [(50, 96), (102, 64), (12, 64)])
def test_projection(n, d):
    x = np.random.default_rng(42).normal(size=(n, d)).astype(np.float32)
    x[0] = 1e5
    p = fit_projection(mx.array(x))
    expected = double_hadamard_basis_np(d)
    if n > 32:
        vals, u = np.linalg.eigh(np.cov(x[1:].T))
        expected = u @ ((vals + 0.01 * vals.mean())[:, None] ** -0.5 * (u.T @ expected))
    np.testing.assert_allclose(np.array(p.mean), x[1:].mean(0), atol=1e-6)
    np.testing.assert_allclose(np.array(p.matrix), expected, atol=4e-5, rtol=0)


def test_incremental_fit_and_codes():
    data = mx.random.normal((59, 64))
    index = ResidualBinaryIndexMLX(CFG)
    for start in range(0, 59, 17):
        part = data[start : start + 17]
        index.append(range(start, start + len(part)), (part, part))
    assert not index._pending
    assert index.cold_ids.dtype == np.int32
    assert index.memory_bytes()["binary_index_bytes"] == 59 * 32
    assert index.memory_bytes()["cold_token_bytes"] == 59 * 4
    for codes in index.codes:
        assert codes.dtype == mx.uint8 and codes.shape == (59, 16)
    assert pack_signs(mx.array([[1, -1, -1, -1, 1, -1, -1, -1]])).item() == 17


def test_residual_storage_on_unified_memory():
    with pytest.raises(ValueError, match="storage_tier"):
        ResidualBinaryIndexMLX(CFG, storage_tier="disk")
    cfg = replace(parse_bounded_kv_config("recall_pq"), diverse_blocks=False, sink_skip=37)
    p = br.Projection(0, mx.zeros(128), mx.eye(128))
    host = ResidualBinaryIndexMLX(cfg, (p, p))
    gpu = ResidualBinaryIndexMLX(cfg, (p, p), storage_tier="gpu")
    n = 16384 + 19
    x = np.random.default_rng(25).standard_normal((n, cfg.bits), dtype=np.float32)
    x[cfg.sink_skip - 1] = x[-2]
    for index in (host, gpu):
        for start in range(0, n, 4093):
            part = mx.array(x[start : start + 4093])
            index.append(range(start, start + len(part)), (part, -part))
        info = index.memory_breakdown()
        assert info["host_binary_bytes"] == (32 * n if index is host else 0)
        assert info["hbm_binary_bytes"] == (0 if index is host else 32 * n)
        assert info["hbm_router_bytes"] == 0
        assert info["total_bytes_per_tok"] == 36
        assert info["capacity_tokens"] == info["n_tokens"] == n
    dense = mx.array(x[-2:-1])
    for q in (dense, dense.astype(mx.bfloat16), pack_signs(dense)):
        queries = (q, pack_signs(-dense))
        for width in (16, 32, 64, 128, 256):
            actual = np.asarray(host.span_maxima(queries, width))
            np.testing.assert_array_equal(actual, np.asarray(gpu.span_maxima(queries, width)))
            assert np.all(np.isneginf(actual[:, : cfg.sink_skip // width]))
            assert np.all(actual.argmax(1) == (n - 2) // width)


def test_multihop_and_specificity():
    from runtime_mlx.bounded_recall import Projection

    cfg = replace(CFG, span_size=2, hops=(6, 2, 2))
    proj = Projection(0, mx.zeros(128), mx.eye(128))
    index = ResidualBinaryIndexMLX(cfg, (proj, proj))
    x = np.random.default_rng(21).choice([-1.0, 1.0], (60, 128)).astype(np.float32)
    for i in range(1, 6):
        x[2 * i] = x[0]
        x[2 * i, :i] *= -1
    x[20] = x[1]
    x[30] = x[3]
    x[42] = x[21]
    x[50] = x[31]
    x[22] = x[21]
    data = mx.array(x)
    index.append(range(len(data)), (data, data))
    q = mx.array(x[:1]) / 128**0.5
    hops = index.chain((q, q))
    assert hops[0][:2] == [0, 1]
    assert set(hops[1]) == {10, 15}
    assert set(hops[2]) == {21, 25}
    assert 11 not in index.retrieve((q, q))
    last = mx.array(x[-1:]) / 128**0.5
    assert index.chain((last, last))[0][0] == 29
    assert 29 not in index.retrieve((last, last), exact_recent_len=2)
    assert index.chain((last, last), exact_recent_len=60)[0][0] == 29


@pytest.mark.parametrize("base", ["emeans", "stream"])
def test_memory_and_mass(base):
    from mlx import nn

    cfg = replace(CFG, base=base, bridge=256, gist=16, window=128, span=16, stale_after=2)
    cache = BoundedAttnCacheMLX(cfg, nn.RoPE(4), max_position_embeddings=2048)
    x = mx.ones((1, 2, 512, 8))
    snapshots = []
    for i in range(64):
        cache.update(x, x)
        mx.eval(cache.state)
        if i == 7 or i == 63:
            snapshots.append(cache.memory_bytes())
    assert snapshots[0] == snapshots[1]
    assert cache.length == 32768
    if base == "emeans":
        assert cache.gist.mass.sum(-1).tolist() == [[cache.length - cfg.anchor - cache.n] * 2]
        assert cache.gist.stale.max().item() < cfg.stale_after
        positions = cache._gist_positions()
        assert positions.min().item() == cfg.anchor and positions.max().item() == cfg.anchor + cfg.span - 1
    else:
        assert cache.gist is None and cache.n == cfg.recent_window


@pytest.mark.parametrize("base", ["emeans", "stream"])
def test_tape_rotation_and_fork(base):
    from mlx import nn

    cfg = replace(CFG, base=base)
    calls = []
    original = nn.RoPE(4, base=100000.0, traditional=False)

    def rope(x, offset):
        calls.append(x.shape[-2])
        return original(x, offset=offset)

    cache = BoundedAttnCacheMLX(cfg, rope, max_position_embeddings=15)
    x = mx.random.normal((1, 2, 23, 8))
    cache.update(x[..., :4, :], x[..., :4, :])
    for i in range(4, 8):
        calls.clear()
        k = x[..., i : i + 1, :]
        read = cache.update(k, k)
        expected = original(x[..., : i + 1, :])
        np.testing.assert_allclose(np.array(read[0]), np.array(expected), atol=1e-6)
        if i > 4:
            assert calls == [1]
    before = [np.array(a) for a in cache.state]
    fork = cache.fork(64)
    fork.update(x, x)
    mx.eval(fork.state)
    assert fork.n == 29
    assert cache.length == 8
    assert all(np.array_equal(a, np.array(b)) for a, b in zip(before, cache.state, strict=True))


@pytest.mark.parametrize("arch", ["qwen", "gemma"])
def test_query_and_runtime(arch):
    from runtime_mlx import Runtime

    model = tiny(arch)
    tok = Tokenizer()
    install_bounded_kv_mlx(model, CFG)
    rt = Runtime(model, tok)
    tapped = []
    block = model.model.layers[2]

    class Tap:
        def __getattr__(self, attr):
            return getattr(block, attr)

        def __call__(self, *args, **kwargs):
            out = block(*args, **kwargs)
            tapped.append((out[0] if isinstance(out, tuple) else out)[0, 1:])
            return out

    model.model.layers[2] = Tap()
    model(mx.array([[2, 8, 9, 12]]))
    model.model.layers[2] = block
    fast = extract_query_residuals_mlx(model, [8, 9, 12], tok)
    assert all(mx.array_equal(h, tapped[0]).item() for h in fast)
    last = list(rt.stream_tokens(list(range(8, 68)), max_tokens=2))[-1]
    assert last.stats["recall_triggered"] and last.stats["index_bytes"] == 56 * 32
    tok.apply_chat_template = lambda messages, **kw: [i for message in messages for i in message["content"]]
    messages = [{"role": "assistant", "content": list(range(8, 68))}, {"role": "user", "content": [22, 23]}]
    last = list(rt.stream_chat(messages, max_tokens=2))[-1]
    assert last.stats["prompt_cached_tokens"] == 56
    assert len(rt._bounded_session.archived_ids) == 60
    rt.reset_bounded_session()
    assert rt._bounded_session is None


@pytest.mark.parametrize("equal", [False, True])
def test_fused_gemma_stream(equal):
    from mlx_lm.models.gemma4_text import Model, ModelArgs

    from runtime_mlx import fastpath
    from runtime_mlx.model import LMLinear

    cfg = ModelArgs(
        vocab_size=128,
        vocab_size_per_layer_input=128,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        num_global_key_value_heads=1,
        head_dim=64,
        global_head_dim=64,
        hidden_size_per_layer_input=128,
        attention_k_eq_v=equal,
        num_kv_shared_layers=2,
        sliding_window=32,
        max_position_embeddings=24,
        layer_types=["sliding_attention", "full_attention"] * 2,
    )
    model = Model(cfg)
    model.set_dtype(mx.bfloat16)
    for layer in model.model.layers:
        rows, width = layer.mlp.gate_proj.weight.shape
        codes = mx.random.randint(0, 2**31, (rows, width // 8)).astype(mx.uint32)
        layer.mlp.gate_proj = LMLinear(codes, mx.full((rows,), 0.02), mx.ones(width, mx.int8), None, 4)
    model.eval()
    assert fastpath.install(model) == 4

    def run():
        cache = model.make_cache()
        h = [model(mx.array([[2, 3, 4, 5]]), cache=cache)]
        for token in range(8, 14):
            h.append(model(mx.array([[token]]), cache=cache))
        return mx.concatenate(h, 1)

    expected = run()
    mx.eval(expected)
    s = BoundedRecallSessionMLX(model, Tokenizer(), CFG)
    assert getattr(model.model, "_lamq_on", True)
    assert mx.array_equal(expected, run()).item()
    stats = {}
    assert len(list(s.stream_answer(list(range(8, 69)), max_tokens=6, stats_out=stats))) == 6
    assert stats["bounded_base"] == "stream"
    assert stats["recall_triggered"]


def test_fast_qwen_and_config_load(monkeypatch, tmp_path):
    from runtime_mlx import Runtime, fast_q35, runtime

    model = tiny("qwen")
    layers = [fast_q35.FastLayer(layer, model.model.norm.eps) for layer in model.model.layers]
    for a, b in itertools.pairwise(layers):
        a._next[0] = b
    model.model.layers = layers
    calls = []

    def load(path, **kwargs):
        calls.append(kwargs["kv_mode"])
        return model, Tokenizer()

    monkeypatch.setattr(runtime, "detect_format", lambda p: "opgraph-packed-1")
    monkeypatch.setattr(fast_q35, "load", load)
    runtime.load(tmp_path, global_kv="lm4_3")
    rt = Runtime.load(tmp_path, global_kv="recall")
    assert calls == ["lm4_3", None]
    assert rt._bounded_cfg.base == "emeans"
    stats = list(rt.stream_tokens(list(range(8, 64)), max_tokens=4))[-1].stats
    assert not stats["recall_triggered"] and not stats["index_bytes"]
    assert rt.model.model.layers[1] is layers[1]


def test_fast_qwen_observation():
    from runtime_mlx import Runtime, fast_q35

    model = tiny("qwen")
    layers = [fast_q35.FastLayer(layer, model.model.norm.eps) for layer in model.model.layers]
    for a, b in itertools.pairwise(layers):
        a._next[0] = b
    model.model.layers = layers
    install_bounded_kv_mlx(model, parse_bounded_kv_config("recall_qk"))
    rt = Runtime(model, Tokenizer())
    ids = [10 + i % 80 for i in range(1200)]
    stats = rt.generate(ids, explicit_query_end=8, max_tokens=2).stats
    assert stats["qk_index_bytes"] > 0 and stats["reverse_anchor_bytes"] > 0
    stats = rt.generate(ids, explicit_query_start=1192, max_tokens=2).stats
    assert stats["qk_index_bytes"] > 0 and stats["reverse_anchor_bytes"] == 0
    assert stats["prompt_cached_tokens"] == 0


def test_cli_stats_and_reset(monkeypatch):
    from types import SimpleNamespace

    from runtime_mlx import Runtime
    from runtime_mlx.cli import _chat_loop, _format_stats

    model = tiny("gemma")
    install_bounded_kv_mlx(model, CFG)
    rt = Runtime(model, Tokenizer())
    result = list(rt.stream_tokens(list(range(8, 68)), max_tokens=2))[-1]
    assert "recall=10 spans" in _format_stats(result)
    commands = iter(["/reset", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(commands))
    assert _chat_loop(SimpleNamespace(system=None), rt.stream_chat, rt.reset_bounded_session) == 0
    assert rt._bounded_session is None


@pytest.mark.parametrize("arch", ["gemma", "qwen"])
def test_server(arch):
    from types import SimpleNamespace

    from runtime_mlx import Runtime
    from runtime_mlx.server import Engine

    model = tiny(arch)
    install_bounded_kv_mlx(model, CFG)
    server = Engine.__new__(Engine)
    server.args = SimpleNamespace(prefill_chunk=8)
    server.rt = Runtime(model, Tokenizer())
    server.fmt = "lamq" if arch == "gemma" else "opgraph-packed-1"
    server.hf = server.rt.tokenizer
    server.eos_ids = {95}
    job = {
        "ids": list(range(8, 68)),
        "max_tokens": 2,
        "temp": 0.0,
        "top_p": 1.0,
        "starts_in_think": False,
        "explicit_query_start": 50,
        "effort": "none",
        "tool_names": set(),
        "use_cache": True,
    }
    for _ in range(2):
        usage, _ = server._run(job, lambda *args: None, lambda: False)
        assert usage["prompt_tokens"] == 60
    assert len(server.rt._bounded_session.archived_ids) == 50
    assert usage["prompt_tokens_details"]["cached_tokens"] == 50


@pytest.mark.parametrize("base", ["emeans", "stream"])
def test_adaptive_decode(base):
    from mlx import nn

    cfg = replace(CFG, base=base)
    field = BoundedAttnCacheMLX(cfg, nn.RoPE(4), max_position_embeddings=17, num_heads=4)
    k, v = mx.random.normal((2, 1, 2, 42, 8))
    q = mx.random.normal((1, 4, 42, 8))
    for i in range(42):
        raw = q[..., i : i + 1, :]
        incoming = k[..., i : i + 1, :]
        if i < 17:
            assert field.offset == i
        elif base == "emeans":
            assert field.offset == cfg.anchor + cfg.span + field.n
        else:
            assert field.offset == cfg.anchor + cfg.recent_window - 1
        if base == "stream":
            start = max(cfg.anchor, i + 1 - field.window)
            if i + 1 > cfg.exact_recall_threshold:
                keys = mx.concatenate([k[..., : cfg.anchor, :], k[..., start : i + 1, :]], axis=-2)
                vals = mx.concatenate([v[..., : cfg.anchor, :], v[..., start : i + 1, :]], axis=-2)
            else:
                keys, vals = k[..., : i + 1, :], v[..., : i + 1, :]
            if i < 17 and start > cfg.anchor:
                keys = mx.concatenate(
                    [field.rope(keys[..., : cfg.anchor, :]), field.rope(keys[..., cfg.anchor :, :], offset=start)], -2
                )
            else:
                keys = field.rope(keys)
            mask = None
        else:
            prefix, values, cursor = field._prefix(i >= 17)
            keys = mx.concatenate([*prefix, field.rope(incoming, offset=cursor)], -2)
            vals = mx.concatenate([*values, v[..., i : i + 1, :]], -2)
            mask = mx.repeat(field._bias(k, keys.shape[-2]), 2, axis=1)
        ref = mx.fast.scaled_dot_product_attention(
            field.rope(raw, offset=field.offset), keys, vals, scale=8**-0.5, mask=mask
        )
        read = field.update(incoming, v[..., i : i + 1, :])
        actual = field.attend(raw, read, 8**-0.5)
        np.testing.assert_allclose(np.array(actual), np.array(ref), atol=4e-5, rtol=0)


@pytest.mark.parametrize("arch", ["gemma", "qwen"])
def test_default_archive_and_reuse(arch):
    cfg = parse_bounded_kv_config("recall_multihop")
    session = BoundedRecallSessionMLX(tiny(arch, trained=2048), Tokenizer(), cfg)
    ids = [10 + i % 80 for i in range(4500)]
    stats = {}
    for extra in ([], [12, 13, 14]):
        assert len(list(session.stream_answer(ids + extra, max_tokens=2, stats_out=stats))) == 2
        assert stats["prompt_cached_tokens"] == (4372 if extra else 0)
        assert len(stats["recall_spans"]) == 10
        assert stats["index_bytes"] == (4372 + len(extra)) * 32
        assert stats["cold_token_bytes"] == (4372 + len(extra)) * 4


def test_load_gemma_pack_and_benchmark(tmp_path):
    import json
    from dataclasses import asdict
    from types import SimpleNamespace

    from mlx.utils import tree_flatten
    from tokenizers import Tokenizer as Backend
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    from runtime_cuda.cli import _mlx_benchmark_result
    from runtime_mlx import Runtime

    model = tiny("gemma")
    vocab = {"<unk>": 0, "<eos>": 1, "<bos>": 2, **{str(i): i for i in range(3, 96)}}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Backend(WordLevel(vocab, unk_token="<unk>")),
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
    )
    tokenizer.save_pretrained(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(asdict(model.args)))
    weights = dict(tree_flatten(model.parameters()))
    name = "model.layers.1.mlp.gate_proj.weight"
    rows, width = weights.pop(name).shape
    weights[name + ".codes"] = mx.random.randint(0, 2**31, (rows, width // 8)).astype(mx.uint32)
    weights[name + ".s_in"] = mx.ones(width, mx.int8)
    weights[name + ".scales"] = mx.full((rows,), 0.025, mx.float16)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    meta = {"format": "lamq-1", "matrices": {name: {"shape": [rows, width], "bits": 4}}, "tables": {}}
    (tmp_path / "lamq.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="global-kv"):
        Runtime.load(tmp_path, global_kv="bad")
    rt = Runtime.load(tmp_path, global_kv="bounded")
    assert rt._bounded_cfg.base == "stream"
    ids = list(range(8, 64))
    stats = list(rt.stream_tokens(ids, max_tokens=2))[-1].stats
    assert not stats["recall_triggered"] and stats["kv_bytes"] > 0
    args = SimpleNamespace(
        model=tmp_path,
        engine="auto",
        revision=None,
        max_tokens=2,
        temperature=0.0,
        top_p=1.0,
        tokens=ids,
        reasoning_effort="none",
        prefill_chunk=16,
        codec="full",
        top_k=0,
        seed=None,
        draft_block_size=None,
        drafter=None,
        global_kv="bounded_emeans",
    )
    result = _mlx_benchmark_result(args)
    assert result["bounded_base"] == "emeans" and result["prompt_tokens"] == ids
    rt = Runtime.load(tmp_path, global_kv="recall_qk2")
    stats = rt.generate(ids * 22, explicit_query_end=8, max_tokens=2).stats
    assert stats["qk_index_bytes"] > 0 and stats["reverse_anchor_bytes"] > 0


def test_rotated_input_interface():
    from mlx import nn

    cfg = replace(CFG, base="stream")
    rope = nn.RoPE(4, traditional=False, base=100000.0)
    cache = BoundedAttnCacheMLX(cfg, rope, max_position_embeddings=32)
    k, v = mx.random.normal((2, 1, 2, 8, 8))
    for i in range(8):
        assert cache.offset == i
        assert cache.make_mask(1) is None
        keys, values = cache.update_and_fetch(rope(k[..., i : i + 1, :], offset=i), v[..., i : i + 1, :])
        assert mx.array_equal(keys, rope(k[..., : i + 1, :])).item()
        assert mx.array_equal(values, v[..., : i + 1, :]).item()
