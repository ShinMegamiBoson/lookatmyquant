"""Branching, extending and retrying agent prompts on the packed serving paths."""

import inspect
import json
import threading
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from runtime_mlx import server
from runtime_mlx.runtime import Turbo4PromptCache


TOOL = {"name": "read", "description": "7 8 9", "parameters": {"type": "object"}}
SYSTEM = "1 2 3 " * 86


def request(user="4 5", system=SYSTEM):
    messages = [{"role": "user", "content": user}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    return {"messages": messages, "tools": [{"type": "function", "function": TOOL}]}


@pytest.fixture(scope="module")
def tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.WordLevel({str(i): i for i in range(16)}, unk_token="0"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    # This template requires a user turn and puts tools inside that turn.
    return PreTrainedTokenizerFast(tokenizer_object=backend, chat_template=(
        "{% if messages[-1].role != 'user' %}{{ raise_exception('expected user') }}{% endif %}"
        "{% for m in messages %}{% if m.role == 'user' %}"
        "{% for t in tools or [] %}{{ t.function.description }} {% endfor %}10 {% endif %}"
        "{{ m.content }} {% endfor %}{% if add_generation_prompt %}11 12{% endif %}"
    ))


def engine_for(backend, tokenizer, cache):
    from runtime_cuda.server import Engine as CudaEngine

    cls = server.Engine if backend == "mlx" else CudaEngine
    engine = object.__new__(cls)
    engine.args = SimpleNamespace(context=2048, max_tokens=3, temp=0., top_p=1., reasoning_effort="none")
    engine.fmt, engine.is_qwen4, engine.is_inkling = "turbo4-packed-1", False, False
    engine.rt = SimpleNamespace()
    engine.ids = {}
    engine.tok = engine.tokenizer = tokenizer
    engine.prompt_cache = cache
    return engine


@pytest.mark.parametrize("backend", ["mlx", "cuda"])
@pytest.mark.parametrize("endpoint", ["chat", "messages", "responses"])
def test_template_boundary_and_opt_out(tokenizer, endpoint, backend):
    req = request()
    if endpoint == "messages":
        req = server.anthropic_to_openai(dict(
            system=SYSTEM, messages=req["messages"][1:],
            tools=[dict(name="read", description=TOOL["description"], input_schema=TOOL["parameters"])],
        ))
    elif endpoint == "responses":
        req = server.responses_to_openai(dict(
            instructions=SYSTEM, input="4 5", tools=[dict(type="function", **TOOL)],
        ))
    engine = engine_for(backend, tokenizer, Turbo4PromptCache())
    job = engine.prepare(req)
    assert job["checkpoint_prefix"] == 262
    assert job["ids"] == [1, 2, 3] * 86 + [7, 8, 9, 10, 4, 5, 11, 12]
    with patch.object(tokenizer, "apply_chat_template", wraps=tokenizer.apply_chat_template) as render:
        assert engine.prepare(dict(req, cache_prompt=False))["checkpoint_prefix"] is None
        assert render.call_count == 1
        engine.prompt_cache = None
        assert engine.prepare(req)["checkpoint_prefix"] is None
        assert render.call_count == 2


def test_prefix_minimum_and_tools_only(tokenizer):
    engine = engine_for("mlx", tokenizer, Turbo4PromptCache())
    assert engine.prepare(request(system="2"))["checkpoint_prefix"] is None
    assert engine.prepare({"messages": [{"role": "user", "content": SYSTEM}]})["checkpoint_prefix"] is None
    tools_only = request(system=None)
    tools_only["tools"] = [{"type": "function", "function": dict(TOOL, description=SYSTEM)}]
    assert engine.prepare(tools_only)["checkpoint_prefix"] == 259
    messages = request()["messages"]
    ids = list(range(260))
    assert server.shared_prefix_length(messages, ids, lambda _: ids[:256]) == 256
    assert server.shared_prefix_length(messages, ids, lambda _: ids[:-1]) is None
    assert server.shared_prefix_length(messages[:1], ids, lambda _: pytest.fail("system only")) is None


def assert_branches(tokenizer, cache, generate, backend="mlx"):
    engine = engine_for(backend, tokenizer, cache)
    first = engine.prepare(request())
    other = engine.prepare(request("6 2 4"))
    length = first["checkpoint_prefix"]
    assert length == other["checkpoint_prefix"] == 262
    ids = first["ids"]
    for tokens, expected in [(ids, 0), (ids + [4, 3], len(ids) - 1), (other["ids"], length),
                             (other["ids"], len(other["ids"]) - 1), (ids, length)]:
        stats = {}
        actual = generate(tokens, cache, length, stats)
        assert stats["prompt_cached_tokens"] == expected
        assert len(cache) == 2
        assert actual == generate(tokens, None, None, {})
    cache.clear()


@pytest.mark.parametrize("backend", ["mlx", "cuda"])
def test_qwen4_drafted_prefixes(tmp_path, tokenizer, backend):
    torch = pytest.importorskip("torch")
    from test_qwen4_runtime import _make_mini_qwen4_fixture

    whole, _, draft = _make_mini_qwen4_fixture(tmp_path)
    if backend == "mlx":
        pytest.importorskip("mlx.core")
        from runtime_mlx.qwen4 import Qwen4DrafterMLX, Qwen4MLXModel, Qwen4PromptCache, stream_qwen4 as stream
        model, drafter, cache = Qwen4MLXModel(whole), Qwen4DrafterMLX(draft), Qwen4PromptCache()
    else:
        from runtime_cuda.qwen4 import Qwen4CUDAModel, Qwen4DrafterCUDA, stream_qwen4_cuda as stream
        from runtime_mlx.prompt_cache_disk import CudaPromptCache
        model, drafter, cache = Qwen4CUDAModel(whole, device="cpu"), Qwen4DrafterCUDA(draft, device="cpu"), CudaPromptCache()

    def generate(ids, cache, checkpoint, stats):
        return list(stream(model, ids, max_tokens=3, drafter=drafter, prompt_cache=cache,
                           checkpoint_prefix=checkpoint, stats_out=stats, eos_ids={999}))

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with closing(model):
            assert_branches(tokenizer, cache, generate, backend)
    finally:
        torch.set_num_threads(threads)


def test_qwen4_streamed_prefill_groups_cold_reads(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from test_qwen4_runtime import _make_mini_qwen4_fixture
    from runtime_mlx.qwen4 import Qwen4MLXModel

    _, split, _ = _make_mini_qwen4_fixture(tmp_path, v4_layout=True)
    with closing(Qwen4MLXModel(split, cold_cache_mb=0)) as model:
        layer = model.layers[0].mlp
        assert layer._streamed_sides
        x = mx.array(np.random.default_rng(4).standard_normal((1, 512, layer.H)).astype("f"))
        store = model.cold_store
        before = store.bytes_read
        actual = np.array(layer(x))
        grouped = store.bytes_read - before
        # The old path split the same routing decisions every 256 slots.
        run = layer._stream_experts

        def old_chunks(x, part, weights, shared):
            n, k = part.shape
            step = 256 // k
            slices = [slice(i, i + step) for i in range(0, n, step)]
            return mx.concatenate([run(x[s], part[s], weights[s], shared[s], n * k) for s in slices])

        before = store.bytes_read
        with patch.object(layer, "_stream_experts", side_effect=old_chunks):
            expected = np.array(layer(x))
        assert 0 < grouped < store.bytes_read - before
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("drafting", [False, True])
def test_inkling_serial_and_dspark(tmp_path, tokenizer, drafting):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.inkling import PromptCache, stream_dspark, stream_serial
    from runtime_mlx.test_inkling import Inkling2LoopPackedMLX, build_mini_packed_dir

    build_mini_packed_dir(tmp_path)
    model = Inkling2LoopPackedMLX(tmp_path)

    class DraftContext:
        target_layer_ids = (1, 5, 7, 10)
        block_size = 6

        def reset(self):
            self.length = 0

        def push_context(self, taps, start_pos):
            assert self.length == start_pos
            self.length += len(taps)
            self.f_rnn = mx.array(self.length)

        def context_state(self):
            return self.length

        def restore_context(self, state):
            self.length = state

    draft = DraftContext()

    def generate(ids, cache, checkpoint, stats):
        if drafting:
            out = list(stream_dspark(model, draft, ids, max_tokens=1, eos_ids=(), prompt_cache=cache,
                                     checkpoint_prefix=checkpoint, stats_out=stats))
            assert draft.length == len(ids)
            return out
        return list(stream_serial(model, ids, max_tokens=2, eos_ids=(), prompt_cache=cache,
                                  checkpoint_prefix=checkpoint, stats_out=stats))

    assert_branches(tokenizer, PromptCache(), generate)


def test_inkling_stacked(tmp_path, tokenizer):
    pytest.importorskip("mlx.core")
    from runtime_mlx.inkling.stacked import Inkling2StackedMLX, StackedPromptCache, stream_stacked
    from runtime_mlx.test_inkling_stacked import _tiny_bundle

    manifest, *_ = _tiny_bundle(tmp_path, np.random.default_rng(701))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with Inkling2StackedMLX(tmp_path, cache_bytes=150_000) as model:
        def generate(ids, cache, checkpoint, stats):
            return list(stream_stacked(model, ids, max_tokens=2, prompt_cache=cache,
                                       checkpoint_prefix=checkpoint, stats_out=stats))

        assert_branches(tokenizer, StackedPromptCache(), generate)


def test_inkling_triton(tmp_path, tokenizer):
    from runtime_cuda.inkling.generate import prefill_prompt
    from runtime_mlx.prompt_cache_disk import CudaPromptCache

    def generate(ids, cache, checkpoint, stats):
        state = []
        model = SimpleNamespace(packed_dir=tmp_path, prefill=lambda part, _: state.extend(part))
        live = SimpleNamespace(global_kv_mode="fp16", global_kv_plan_str="", shared_loop_kv=False,
                               adapter_id=None, snapshot_cpu=state.copy, restore_from_snapshot=state.extend)
        _, reused = prefill_prompt(model, live, ids, cache, checkpoint_prefix=checkpoint)
        assert state == ids
        stats["prompt_cached_tokens"] = reused
        return state

    assert_branches(tokenizer, CudaPromptCache(), generate, "cuda")


@pytest.mark.parametrize("flags,auth", [
    (["--prompt-cache", "0"], False), (["--no-prefix-cache"], False),
    (["--host", "0.0.0.0"], False), ([], True), (["--prompt-cache-gb", "0"], False),
])
def test_local_only(flags, auth, monkeypatch):
    from deepseek_v41 import cli, server as deepseek

    monkeypatch.delenv("LAMQ_API_KEY", raising=False)
    if auth:
        monkeypatch.setenv("LAMQ_API_KEY", "test")
    args = cli._parser("serve", False).parse_args(["model", *flags])
    model = SimpleNamespace(config=SimpleNamespace(max_seq_len=1024))
    assert deepseek.Engine(model, args).prompt_cache is None
    assert server._memory_prompt_cache(args, Turbo4PromptCache) is None


def test_deepseek_chunk_sizes():
    from deepseek_v41.runtime import BundleRuntime

    class Counter(BundleRuntime):
        ops = SimpleNamespace(host_ids=np.asarray)
        sync = staticmethod(lambda _: None)

        def __call__(self, ids, pos):
            spans.append((pos, ids.shape[1]))

    assert inspect.signature(BundleRuntime.prefill).parameters["chunk_size"].default == 512
    spans = []
    Counter().prefill(range(1111))
    assert spans == [(0, 512), (512, 512), (1024, 87)]
    spans.clear()
    Counter().prefill(range(7), start_pos=8, chunk_size=3)
    assert spans == [(8, 3), (11, 3), (14, 1)]


@pytest.fixture(params=["mlx", "cuda"])
def deepseek_model(request, tmp_path):
    from deepseek_v41.prompt import DSML
    from test_deepseek_v41_runtime import _bundle

    root = _bundle(tmp_path)
    tokenizer = root / "tokenizer.json"
    spec = json.loads(tokenizer.read_text())
    vocab = spec["model"]["vocab"]
    vocab[DSML] = vocab.pop("55")
    tokenizer.write_text(json.dumps(spec, ensure_ascii=False))
    manifest = root / "manifest.json"
    meta = json.loads(manifest.read_text())
    meta["config"]["max_seq_len"] = 2048
    manifest.write_text(json.dumps(meta))
    if request.param == "mlx":
        pytest.importorskip("mlx.core")
        from runtime_mlx.deepseek_v41 import MLXRuntime

        with MLXRuntime(root) as model:
            yield model
    else:
        torch = pytest.importorskip("torch")
        from runtime_cuda.deepseek_v41 import CUDARuntime

        with CUDARuntime(root, device_map="cpu", dtype=torch.float32) as model:
            yield model


def test_deepseek_server_and_resumed_state(deepseek_model, monkeypatch):
    from deepseek_v41 import cli, server as deepseek

    monkeypatch.delenv("LAMQ_API_KEY", raising=False)
    model = deepseek_model
    engine = deepseek.Engine(model, cli._parser("serve", False).parse_args(["model", "-n", "3"]))
    cache = engine.prompt_cache
    assert cache.max_entries == 2 and cache.max_bytes == 1 << 30
    a = request()
    b = request("6 2")
    extended = dict(a, messages=a["messages"] + [
        {"role": "assistant", "content": "2"}, {"role": "user", "content": "7"},
    ])
    first = engine.prepare(a)
    ids = first["prepared"][0]
    header = first["checkpoint_prefix"]
    assert header > 258
    assert engine.prepare(b)["prepared"][0][:header] == ids[:header]
    assert engine.prepare(extended)["prepared"][0][:len(ids)] == ids
    original = model._stream_ids
    emitted = []

    def record(*args, **kwargs):
        with closing(original(*args, **kwargs)) as tokens:
            for token in tokens:
                emitted.append(token)
                yield token

    monkeypatch.setattr(model, "_stream_ids", record)

    def run(req, expected):
        emitted.clear()
        job = engine.prepare(req)
        usage, _ = engine.run(job, lambda *_: None, lambda: False)
        assert usage["prompt_tokens_details"]["cached_tokens"] == expected
        return emitted.copy()

    assert run(a, 0)
    assert len(cache) == 2 and 0 < cache.nbytes <= cache.max_bytes
    for req, expected in [(extended, len(ids) - 1), (b, header), (a, header), (a, len(ids) - 1)]:
        assert run(req, expected) == run(dict(req, cache_prompt=False), 0)
    assert len(cache) == 2
    cache.max_bytes = 1
    cache.clear()
    assert run(a, 0) and len(cache) == cache.nbytes == 0

    # Restore after overwriting every live buffer, including an odd compression tail.
    prefix = [1, 7, 5, 4, 8, 5, 1, 5, 2, 3, 1]
    model.prefill(prefix)
    snap = model.snapshot_state()
    assert snap.nbytes > 0 and snap.position == len(prefix)
    ref = np.asarray(model.prefill([3, 7, 9], start_pos=len(prefix)))
    for _ in range(2):
        model.prefill([8] * 19)
        model.restore_state(snap)
        actual = model.prefill([3, 7, 9], start_pos=len(prefix))
        np.testing.assert_array_equal(np.asarray(actual), ref)


def test_deepseek_vision_skips_cache(monkeypatch):
    from deepseek_v41 import cli, server as deepseek
    from test_deepseek_v41_tools import Script

    monkeypatch.delenv("LAMQ_API_KEY", raising=False)
    model = Script()
    engine = deepseek.Engine(model, cli._parser("serve", False).parse_args(["model"]))
    with patch.object(deepseek, "prepare_inputs", return_value=([1, 2, 3], {"images": [object()]}, None)):
        job = engine.prepare(request())
    assert job["prompt_cache"] is job["checkpoint_prefix"] is None
    usage, _ = engine.run(job, lambda *_: None, lambda: False)
    assert usage["prompt_tokens_details"]["cached_tokens"] == 0


@pytest.mark.parametrize("backend", ["mlx", "cuda"])
def test_embedding_lru(tmp_path, backend):
    from deepseek_v41 import disk_stores

    if backend == "mlx":
        mx = pytest.importorskip("mlx.core")
        from runtime_mlx.deepseek_v41.disk_stores import DiskEmbedStore

        def floats(rows):
            return np.asarray(rows.astype(mx.float32))
    else:
        pytest.importorskip("torch")
        from runtime_cuda.deepseek_v41.disk_stores import DiskEmbedStore

        def floats(rows):
            return rows.float().numpy()

    path = tmp_path / "rows.bin"
    values = np.arange(8200, dtype=np.float32).reshape(-1, 2)
    (values.view(np.uint32) >> 16).astype(np.uint16).tofile(path)
    reference = (values.view(np.uint32) & 0xffff0000).view(np.float32)
    with DiskEmbedStore(path, 2) as store, patch.object(disk_stores, "_read", wraps=disk_stores._read) as read:
        ids = [[8, 2, 3, 2, 9]]
        for _ in range(2):
            np.testing.assert_array_equal(floats(store(ids)), reference[ids])
        assert [call.args[1:] for call in read.call_args_list] == [(8, 8), (8, 32)]
        assert store.bytes_read == 16
        store(list(range(len(values))))
        assert len(store.fd.hot) == 4096
        store([0, 4099])
        assert store.bytes_read == values.size * 2 + 4
    assert not store.fd.hot


@pytest.mark.parametrize("backend", ["mlx", "cuda"])
def test_deepseek_drafted_prefix(tmp_path, backend):
    from deepseek_v41.runtime import PromptCache
    from test_deepseek_v41_runtime import _bundle, _companions

    root = _bundle(tmp_path)
    draft, _ = _companions(root)
    if backend == "mlx":
        pytest.importorskip("mlx.core")
        from runtime_mlx.deepseek_v41 import MLXRuntime as Runtime
        options = {}
    else:
        torch = pytest.importorskip("torch")
        from runtime_cuda.deepseek_v41 import CUDARuntime as Runtime
        options = dict(device_map="cpu", dtype=torch.float32)
    with Runtime(root, dspark_dir=draft, dspark_variant="raw", **options) as model:
        cache = PromptCache()
        assert model.has_drafter
        for prompt, expected in [("1 2 3 4 5", 0), ("1 2 3 4 5 6", 4), ("1 2 7 8", 2)]:
            stats = {}
            warm = list(model.stream_generate(prompt, raw=True, max_tokens=6, stats_out=stats,
                                              prompt_cache=cache, checkpoint_prefix=2))
            cold = list(model.stream_generate(prompt, raw=True, max_tokens=6))
            assert warm == cold and stats["prompt_cached_tokens"] == expected


def test_turbo4_mlx(tokenizer):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.turbo4.engine import Turbo4MLXEngine

    engine = object.__new__(Turbo4MLXEngine)
    engine.mtp = {"has_3layer_fuse": True}
    engine.causal_depths = [mx.arange(i + 1) for i in range(16)]
    seen = []

    def reset():
        engine.K_list, engine.V_list = [mx.zeros((1, 0, 1))], [mx.zeros((1, 0, 1))]
        engine.S_list, engine.conv_list = [mx.zeros(1)], [mx.zeros(1)]
        engine.mtp_K = engine.mtp_V = mx.zeros((1, 0, 1))
        engine.base_pos = 0

    def target(tokens, count, need_arg, **kwargs):
        seen.extend(tokens[:count].tolist())
        h = (mx.cumsum(tokens[:count]) + engine.S_list[0]).reshape(-1, 1)
        engine._last_h10, engine._last_h20 = h + 1, h + 2
        engine.S_list[0] = h[-1]
        engine.conv_list[0] = tokens[count - 1:count]
        engine.K_list[0] = mx.concatenate([engine.K_list[0], h[None]], axis=1)
        engine.V_list[0] = mx.concatenate([engine.V_list[0], (h + 1)[None]], axis=1)
        engine.base_pos += count
        return h, h[-1] if need_arg else None

    def draft(h, shifted, pos, depths, *, h10_in, h20_in, **kwargs):
        assert pos == engine.mtp_K.shape[1]
        pair = h + h10_in + h20_in + shifted[:, None]
        engine.mtp_K = mx.concatenate([engine.mtp_K, pair[None]], axis=1)
        engine.mtp_V = engine.mtp_K + 1
        return shifted[-1:], pair[-1:], None, None

    engine.reset_state, engine._target_prefill_chunk, engine._mtp_step = reset, target, draft

    def generate(ids, cache, checkpoint, stats):
        seen.clear()
        first, *_ = engine.prefill(ids, prompt_cache=cache, checkpoint_prefix=checkpoint, stats_out=stats)
        assert seen == ids[stats["prompt_cached_tokens"]:]
        assert engine.base_pos == engine.mtp_pos == len(ids)
        return first, engine.K_list[0].tolist(), engine.mtp_K.tolist(), engine.mtp_V.tolist()

    assert_branches(tokenizer, Turbo4PromptCache(), generate)


@pytest.mark.parametrize("step", [1, 64])
def test_turbo4_cuda(tmp_path, monkeypatch, tokenizer, step):
    torch = pytest.importorskip("torch")
    from runtime_cuda.tests.test_turbo4_longctx import _install_cpu_prefill_kernels, engine

    model = engine.__wrapped__(tmp_path, monkeypatch)
    calls = _install_cpu_prefill_kernels(model)
    model.max_seq = 512
    model.K_all, model.V_all = (model.embed_w.new_zeros((8, 1, 512, 1)) for _ in range(2))
    model.mtp_K, model.mtp_V = (model.embed_w.new_zeros((1, 512, 1)) for _ in range(2))
    live = (model.K_all, model.V_all, model.S_all, model.conv_all, model.mtp_K, model.mtp_V)
    addresses = [x.data_ptr() for x in live]

    def generate(ids, cache, checkpoint, stats):
        calls.clear()
        for buf in live:
            buf.zero_()
        first = model.prefill(ids, prefill_chunk=step, prompt_cache=cache, checkpoint_prefix=checkpoint, stats_out=stats)
        assert model.base_pos_buf.item() == model.mtp_pos_buf.item() == len(ids)
        assert sum(calls["target_qkv"]) == 8 * (len(ids) - stats["prompt_cached_tokens"])
        assert [x.data_ptr() for x in live] == addresses
        assert torch.isfinite(model.S_all).all()
        return first, [x.tolist() for x in live], model.step0_tok4_buf.tolist()

    cache = Turbo4PromptCache()
    assert_branches(tokenizer, cache, generate, "cuda")
    tiny = Turbo4PromptCache(max_bytes=1)
    model.prefill([1, 2, 3], prefill_chunk=step, prompt_cache=tiny)
    assert len(tiny) == tiny.nbytes == 0



@pytest.mark.parametrize("backend", ["mlx", "cuda"])
def test_turbo4_request_bypass_and_usage(tokenizer, backend, monkeypatch):
    from runtime_cuda import server as cuda_server

    engine = engine_for(backend, tokenizer, Turbo4PromptCache())
    engine.args.prefill_chunk = -1
    engine.hf = tokenizer
    engine.lock = threading.Lock()
    engine.eos = engine.eos_ids = set()
    engine.supports_prefill_chunk = True
    engine.model = engine.drafter = engine.draft_block_size = None
    if backend == "mlx":
        pytest.importorskip("mlx.core")
        run = engine._run
    else:
        run = engine.run

    for enabled in (True, False):
        def stream(*args, **kwargs):
            if enabled:
                assert kwargs["prompt_cache"] is engine.prompt_cache
                assert kwargs["checkpoint_prefix"] == 262
                kwargs["stats_out"]["prompt_cached_tokens"] = 262
            else:
                assert kwargs.get("prompt_cache") is kwargs.get("checkpoint_prefix") is None
            yield [1] if backend == "mlx" else 1

        engine.rt._token_batches = stream
        monkeypatch.setattr(cuda_server, "stream_tokens", stream)
        job = engine.prepare(dict(request(), cache_prompt=enabled))
        usage, _ = run(job, lambda *_: None, lambda: False)
        assert usage["prompt_tokens_details"]["cached_tokens"] == (262 if enabled else 0)


def test_turbo4_replayed_turn_excludes_generation_opener():
    # A replayed assistant answer can omit the original thinking opener.
    tok = SimpleNamespace(token_to_id=lambda name: 9 if name == "<|im_end|>" else None)
    cache = Turbo4PromptCache(tokenizer=tok)
    ids = [1, 2, 3, 4, 9, 6, 7, 8]
    for start, end, save in cache.chunks(ids, 4, 0, cache, 3):
        if save:
            cache.store(ids[:end], end, lambda: end, shared=end == 3)
    assert len(cache) == 2 and cache.nbytes == 8
    assert cache.match([1, 2, 3, 4, 9, 6, 11, 12], None) == (5, 5)
    assert cache.match([1, 2, 3, 10, 9, 6, 11, 12], None) == (3, 3)


def test_cache_budget_evicts_before_copy_and_counts_full_snapshots():
    cache = Turbo4PromptCache(max_bytes=10)
    cache.store([1], 3, lambda: "header", shared=True)
    cache.store([1, 2], 5, lambda: "first")
    cache.store([1, 2, 3], 6, lambda: "extension")
    assert cache.nbytes == 9
    cache.store([1, 3], 11, lambda: pytest.fail("oversized allocation"))
    assert cache.nbytes == 9
    assert cache.match([1, 3, 4], None) == (1, "header")
    cache.store([4, 5], 9, lambda: "other")
    assert len(cache) == 1 and cache.nbytes == 9
    assert cache.match([1, 2, 3, 4], None) == (0, None)


def test_deepseek_mlx_snapshot_releases_compression_chunk():
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.deepseek_v41 import MLXRuntime

    model = object.__new__(MLXRuntime)
    model.position, model.batch = 1025, 1
    model.engram_hash = model._verify_tail = None
    mx.synchronize()
    baseline = mx.get_active_memory()
    rows = mx.ones((1, 1025, 1024))
    mx.eval(rows)
    model.cache = {"compressor": (rows[:, -1:], rows[:, :0])}
    snap = model.snapshot_state()
    model.cache.clear()
    del rows
    mx.synchronize()
    assert snap.nbytes == 4096
    assert mx.get_active_memory() - baseline < 1 << 20
