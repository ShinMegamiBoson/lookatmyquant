"""Regression tests for the shared runtime audit. Only tiny synthetic weights and caches."""

import argparse
import json
import socket
import threading
from contextlib import contextmanager
from http.client import HTTPConnection
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import patch

import numpy as np
import pytest
from runtime_cuda import server as cuda_server
from runtime_mlx import prompt_cache_disk as disk
from runtime_mlx import server


def _cuda_cache(capacity, chunk=1024, window=1024):
    from runtime_cuda.inkling.model import Inkling2Cache, Inkling2Config

    cfg = Inkling2Config(hidden_size=8, num_hidden_layers=1, loop_start=0, loop_end=1,
                         loop_passes=1, local_layer_ids=(0,), head_dim=4, num_key_value_heads=1,
                         sliding_window_size=window)
    return Inkling2Cache(cfg, capacity, "cpu", global_kv_mode="fp16", prefill_chunk=chunk)


@pytest.mark.parametrize("route", ["greedy", "sampled", "explicit"])
def test_prefill_preserves_window(monkeypatch, route):
    torch = pytest.importorskip("torch")
    import runtime_cuda
    from runtime_cuda.inkling import generate
    from runtime_cuda.inkling.model import Inkling2LoopPacked

    cache = _cuda_cache(4608)
    cache.uses_two_tier_kv = True
    ring = cache.kv[0][0, 0, :, 0]
    seen = []

    def hidden(ids, cache, pos):
        # The real kernel writes a whole chunk before attention reads the earliest query's history.
        ring[pos % len(ring)] = ids.half()
        start = cache.seq_len
        history = torch.arange(max(0, start - 1023), start)
        assert torch.equal(ring[history % len(ring)], history % 997)
        seen.append(len(ids))
        return ids[:, None].float()

    model = object.__new__(Inkling2LoopPacked)
    model.device = torch.device("cpu")
    model.make_cache = lambda *a, **kw: cache
    model.hidden = hidden
    model.logits = lambda x: x
    ids = [i % 997 for i in range(4096)]
    if route == "explicit":
        assert model.prefill(ids, cache, chunk=2048, all_logits=True).flatten().tolist() == ids
    elif route == "greedy":
        monkeypatch.setattr(generate, "GreedyDecodeGraph", lambda *args: None)
        assert list(generate.stream_serial(model, ids, max_tokens=1)) == [[0]]
    else:
        assert list(runtime_cuda._triton_tokens(SimpleNamespace(target=model), ids, 1, set(), None, 0.5, 1, {})) == [0]
    assert seen == [1024] * 4


@pytest.mark.parametrize(("length", "new_chunk"), [(511, 1024), (2501, 512), (2501, 2048)])
def test_retry_smaller_cache(length, new_chunk):
    torch = pytest.importorskip("torch")
    source = _cuda_cache(4608)
    source.seq_len = length
    pos = torch.arange(length)
    for part in pos.split(1024):
        source.kv[0][0, 0, part % 2048, 0] = (part % 997).half()
    snapshot = source.snapshot_cpu()
    assert snapshot["tensors"]["kv.0"].shape[2] == min(length, 2048)
    dest = _cuda_cache(max(1024, length + 1), chunk=new_chunk)
    dest.restore_from_snapshot(snapshot)
    valid = pos[-1024:]
    rows = dest.kv[0][0, 0, :, 0]
    assert torch.equal(rows[valid % len(rows)], valid % 997)
    assert dest.seq_len == dest.pos.item() == length
    if length == 511:
        # Snapshots made before geometry metadata included the uninitialized tail.
        del snapshot["meta"]["ring_capacity"]
        snapshot["tensors"]["kv.0"] = source.kv[0]
        dest.restore_from_snapshot(snapshot)
        assert torch.equal(rows[valid], valid)


def test_latin_input_and_sampling():
    torch = pytest.importorskip("torch")
    import runtime_cuda
    from runtime_cuda.inkling_cuda.drafter import sample_logits

    target = SimpleNamespace(
        device=torch.device("cpu"), order=torch.tensor([0, 2]), embed=torch.empty(200058, 1),
        make_cache=lambda n: None,
        prefill=lambda ids, cache: torch.tensor([[0., -torch.inf, 1.]]),
    )
    model = SimpleNamespace(target=target, context_limit=10, engine="triton")
    assert list(runtime_cuda.stream_tokens(model, [200001], max_tokens=1, temperature=0.7, blocked_token=2)) == [0]
    with pytest.raises(ValueError, match="vocabulary"):
        list(runtime_cuda.stream_tokens(model, [200058], max_tokens=1))
    for row in ([1., torch.nan], [torch.inf, 0.], [-torch.inf, -torch.inf], [1., -torch.inf]):
        with pytest.raises(FloatingPointError):
            sample_logits(torch.tensor([row]), torch.tensor([0.1]), 1., blocked_token=0)


def test_qwen_adapter_invalidates_prefix(tmp_path):
    torch = pytest.importorskip("torch")
    from runtime_cuda.qwen4.model import (
        Qwen4CUDAModel,
        _pack_revision,
        stream_qwen4_cuda,
    )

    weight = tmp_path / "layer_00_packed.safetensors"
    weight.write_bytes(b"v1")
    model = object.__new__(Qwen4CUDAModel)
    model.packed_dir = tmp_path
    model._weight_revision, model._adapter_id = _pack_revision(tmp_path), None
    model.active_router_mode, model.ple_reader = "stock", None
    model.config, model.device = SimpleNamespace(eos_token_id=1), torch.device("cpu")
    model.lm_head, model._caches = SimpleNamespace(), []
    layer = SimpleNamespace(n=1, m=1, device="cpu", user_loras=[])
    model.named_lora_targets = lambda: [("proj", layer)]
    model.make_cache = lambda **kw: SimpleNamespace(
        kv_mode="fp16", snapshot_cpu=lambda: {"k": torch.ones(1)}, restore_from_snapshot=lambda data: None,
    )

    def prefill(ids, cache, *, save_prefix, **kwargs):
        if save_prefix:
            save_prefix(None)
        return torch.tensor([[[0., 1.]]]), None

    model.prefill = prefill
    prompts = disk.CudaPromptCache(min_tokens=1, cache_dir=tmp_path / "prefix")

    def reused():
        stats = {}
        assert list(stream_qwen4_cuda(model, [1, 2, 3], max_tokens=1, prompt_cache=prompts, stats_out=stats)) == [[1]]
        return stats["prompt_cached_tokens"]

    assert (reused(), reused()) == (0, 2)
    prompts.clear()
    assert reused() == 2
    for scale in (1, 2):
        model.attach_adapter([SimpleNamespace(weights={"proj": (np.ones((1, 1)), np.ones((1, 1)), scale)})])
        assert (reused(), reused()) == (0, 2)
    model.clear_adapters()
    assert reused() == 0
    assert _pack_revision(tmp_path) == model._weight_revision
    weight.write_bytes(b"other weights")
    model._weight_revision = _pack_revision(tmp_path)
    assert reused() == 0


def _load_inkling(tmp_path, *, split=False, adapter=False):
    pytest.importorskip("mlx.core")
    from runtime_mlx.inkling.model import Inkling2Config, PackedMoE, SplitPackedMoE

    parser = argparse.ArgumentParser()
    server.add_serve_args(parser)
    args = parser.parse_args([str(tmp_path)])
    args.adapter = ["adapter"] if adapter else None
    moe = SplitPackedMoE if split else PackedMoE
    layer = SimpleNamespace(user_loras={}, moe=object.__new__(moe))
    model = SimpleNamespace(cfg=Inkling2Config(), layers=[layer], split=None)
    tok = SimpleNamespace(convert_tokens_to_ids=lambda name: 1)

    def attach(*args, **kwargs):
        layer.user_loras["q_lin"] = [object()]
        return {"adapters": 1, "matched_matrices": 1}

    rt = SimpleNamespace(model=model, tokenizer=tok, drafter=None, attach_adapter=attach)
    engine = object.__new__(server.Engine)
    with (patch("runtime_mlx.runtime.detect_format", return_value="inkling2-packed"),
          patch("runtime_mlx.runtime.Runtime.load", return_value=rt),
          patch("runtime_mlx.inkling.ContinuousBatchScheduler")):
        engine._load(args)
    return engine


def test_adapter_serial_fallback(tmp_path):
    assert _load_inkling(tmp_path).scheduler is not None
    engine = _load_inkling(tmp_path, adapter=True)
    assert engine.m.layers[0].user_loras
    assert engine.scheduler is None and engine.max_concurrent == 1


def test_split_serial_fallback(tmp_path):
    engine = _load_inkling(tmp_path, split=True)
    assert engine.scheduler is None and engine.max_concurrent == 1
    from runtime_mlx.inkling.batch import ContinuousBatchScheduler

    with pytest.raises(ValueError, match="unified"):
        ContinuousBatchScheduler(engine.m, auto_start=False)


def _pool(sliding=20, global_blocks=48):
    pytest.importorskip("mlx.core")
    from runtime_mlx.inkling.batch import Inkling2Config, PagedInklingPool

    cfg = Inkling2Config(num_hidden_layers=2, loop_start=0, loop_end=1, loop_passes=1, local_layer_ids=(0,))
    return PagedInklingPool(cfg, init_global_blocks=global_blocks, init_sliding_blocks=sliding,
                            max_global_blocks=global_blocks, max_sliding_blocks=sliding, max_conv_slots=2)


def test_sliding_prefix_eviction():
    pool = _pool()
    from runtime_mlx.inkling.batch import BatchSequence

    ids = list(range(32 * pool.block_size))
    seq = BatchSequence(1, ids, pool)
    for i in range(0, len(ids), pool.block_size):
        seq.ensure_capacity_for(pool.block_size)
        seq.commit_tokens(ids[i:i + pool.block_size])
    assert len(seq.g_blocks) == 32 and len(seq.s_blocks) == 18
    assert len(pool.s_free) == 2
    assert not pool.match_prefix(ids[:16 * pool.block_size + 1])[0]
    shared = BatchSequence(2, [*ids, 5], pool)
    assert shared.reused_tokens == len(ids) and shared.s_blocks == seq.s_blocks
    seq.ensure_capacity_for(1)
    seq.commit_tokens([8], register_prefix=False)
    assert all(pool.s_ref[b] > 0 for b in shared.s_blocks)
    shared.release()
    seq.release()
    # Recompute expired rows and deduplicate the global prefix without resurrecting stale slots.
    replay = BatchSequence(3, ids[:pool.block_size], pool)
    replay.ensure_capacity_for(pool.block_size)
    replay.commit_tokens(replay.prompt_ids)
    replay.release()
    hit = BatchSequence(4, ids[:pool.block_size + 1], pool)
    assert hit.reused_tokens == pool.block_size
    hit.release()
    assert not any(pool.s_ref) and not any(pool.g_ref)
    blocks = [pool.alloc_sliding_block() for _ in range(pool.max_sliding_blocks)]
    assert len(set(blocks)) == pool.max_sliding_blocks
    assert not pool.match_prefix([*ids, 5])[0]


@pytest.mark.parametrize(("sliding", "global_blocks"), [(20, 60), (60, 22)])
def test_batch_reserves_decode_space(sliding, global_blocks):
    pool = _pool(sliding, global_blocks)
    from runtime_mlx.inkling.batch import ContinuousBatchScheduler

    scheduler = object.__new__(ContinuousBatchScheduler)
    scheduler.pool, scheduler.max_batch, scheduler.dspark_max_batch = pool, 3, 0
    scheduler._lock = threading.Lock()
    scheduler._wakeup, scheduler._next_id = threading.Event(), 1
    scheduler._pending, scheduler._prefilling, scheduler._decoding = [], [], []
    job = {"ids": [1] * (18 * 64), "max_tokens": 65, "temp": 0}
    for _ in range(2):
        scheduler.submit(job, lambda: False)
    scheduler._admit_pending()
    assert len(scheduler._prefilling) == len(scheduler._pending) == 1
    scheduler._decoding.append(scheduler._prefilling.pop())
    scheduler._admit_pending()
    assert not scheduler._prefilling
    scheduler._decoding.clear()
    scheduler._admit_pending()
    assert len(scheduler._prefilling) == 1 and not scheduler._pending


def _flash():
    pytest.importorskip("mlx.core")
    from runtime_mlx.inkling import split

    flash = object.__new__(split.L18FlashMemory)
    flash.store = None
    flash.emb_dim = flash.hidden_size = 2
    flash.special_set = {split.TOK_MSG_USER, split.TOK_MSG_MODEL, split.TOK_CONTENT_TEXT, split.TOK_CONTENT_THINK}
    flash.pkm_margin = flash.tree_margin = 0.
    zero = np.zeros((2, 2), dtype=np.float32)
    eye = np.eye(2, dtype=np.float32)
    flash.ram = {
        "pkm.w_q_prompt": eye, "pkm.w_q": zero, "pkm.w_gate_tok": zero, "pkm.tok_gate_bias": 0.,
        "pkm.think_scale": 1., "pkm.w_v": zero, "pkm.w_gamma": zero, "pkm.film_scale": 0.,
        "pkm.out_scale": 0., "pkm.w_gate_prompt": zero, "pkm.prompt_gate_bias": 10.,
        "pkm.w_v_prompt": eye, "pkm.w_gamma_prompt": zero, "pkm.prompt_film_scale": 0.,
        "pkm.prompt_out_scale": 1., "tree.w_gate_w": zero[:1], "tree.w_gate_b": 0.,
    }
    flash._pkm_lookup = lambda h, w: (h @ w, 0)
    return flash


@pytest.mark.parametrize("end", [6, 8])
def test_flash_is_causal(end):
    flash = _flash()
    from runtime_mlx.inkling.split import TOK_MSG_MODEL, TOK_MSG_USER, L18State

    ids = [TOK_MSG_USER, 1, TOK_MSG_MODEL, 2, TOK_MSG_USER, 3, TOK_MSG_MODEL, 4][:end]
    h = np.arange(len(ids) * 2, dtype=np.float32).reshape(-1, 2)
    expected = h.copy()
    expected[3] += h[1]
    if end == 8:
        expected[7] += h[5]
    for cut in range(1, len(ids) + 1):
        state = L18State(2)
        result = np.concatenate([flash.apply_np(h[i:i + cut], ids[i:i + cut], state)
                                 for i in range(0, len(ids), cut)])
        np.testing.assert_allclose(result, expected, rtol=1e-6)


def _flash_model():
    from runtime_mlx.inkling.model import Inkling2Cache, Inkling2Config
    from runtime_mlx.inkling.split import L18State

    cfg = Inkling2Config(hidden_size=2, num_hidden_layers=1, loop_start=0, loop_end=1, loop_passes=1)

    def make_cache():
        cache = Inkling2Cache(cfg)
        cache.l18_state = L18State(2)
        return cache

    return SimpleNamespace(cfg=cfg, make_cache=make_cache)


@pytest.mark.parametrize("tree", [False, True])
def test_flash_commits_accepted_path(tree):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.inkling.split import TOK_CONTENT_THINK, TOK_MSG_MODEL, TOK_MSG_USER

    flash, cache = _flash(), _flash_model().make_cache()
    flash(mx.array([[2., 3.], [0., 0.]]), [42, TOK_MSG_MODEL], cache)
    cache.begin_spec_verify()
    spec = {"parents": (-1, 0, 0, 2)} if tree else None
    result = flash(mx.ones((4, 2)), [TOK_CONTENT_THINK, TOK_MSG_USER, 17, TOK_MSG_USER], cache,
                   tree_spec=spec)
    assert cache.l18_state.seen_model and not cache.l18_state.in_thinking
    if tree:
        np.testing.assert_allclose(np.asarray(result[2]), [3., 4.])
        cache.commit_tree_verify([0, 2], 4)
    else:
        cache.commit_spec_verify(1, 4)
    state = cache.l18_state
    assert state.seen_model and state.in_thinking and state.prompt_h_count == 1
    np.testing.assert_array_equal(state.prompt_h_sum, [2., 3.])
    np.testing.assert_array_equal(state.cached_prompt_e, [2., 3.])
    assert not cache._spec_l18
    cache.begin_spec_verify()
    flash(mx.ones((2, 2)), [TOK_MSG_USER, 23], cache)
    cache.commit_spec_verify(2, 2)
    assert not cache.l18_state.seen_model and cache.l18_state.prompt_h_count == 1


def _disk_cache(path, model):
    cache = disk.DiskPromptCache(path, min_tokens=1)
    cache._owner = (model, None)
    return cache


def test_flash_disk_roundtrip(tmp_path):
    mx = pytest.importorskip("mlx.core")
    model = _flash_model()
    prompts = _disk_cache(tmp_path, model)
    cache = model.make_cache()
    cache.router_mode = "he"
    cache.seq_len = cache.l18_state.prompt_h_count = 1
    cache.keys[0] = cache.values[0] = mx.ones((1, 1, 1, 2))
    cache.l18_state.prompt_h_sum[:] = [1. + 2 ** -37, 3.]
    prompts._store([1], cache)
    base = _disk_cache(tmp_path, model)._match([1, 2], False)["cache"]
    assert base.l18_state.cached_prompt_e is None
    np.testing.assert_array_equal(base.l18_state.prompt_h_sum, cache.l18_state.prompt_h_sum)
    cache.seq_len = 3
    cache.keys[0] = cache.values[0] = mx.ones((1, 1, 3, 2))
    cache.l18_state.seen_model = cache.l18_state.in_thinking = True
    cache.l18_state.cached_prompt_e = np.array([1., 3.], np.float32)
    prompts._store([1, 2, 3], cache)
    reloaded = _disk_cache(tmp_path, model)
    assert len(reloaded._disk_index) == 2
    hit = reloaded._match([1, 2, 3, 4], False)["cache"]
    assert hit.router_mode == "he" and hit.seq_len == 3
    assert hit.l18_state.seen_model and hit.l18_state.in_thinking and hit.l18_state.prompt_h_count == 1
    np.testing.assert_array_equal(hit.l18_state.prompt_h_sum, cache.l18_state.prompt_h_sum)
    np.testing.assert_array_equal(hit.l18_state.cached_prompt_e, cache.l18_state.cached_prompt_e)
    for path in tmp_path.glob("*.meta.json"):
        path.write_text(json.dumps({**json.loads(path.read_text()), "version": 1}))
    assert _disk_cache(tmp_path, model)._match([1, 2, 3, 4], False) is None


@pytest.mark.parametrize("backend", ["cuda", "slot"])
@pytest.mark.parametrize("failure", ["metadata", "tensor"])
def test_disk_commit_cleanup(tmp_path, monkeypatch, backend, failure):
    if backend == "slot":
        mx = pytest.importorskip("mlx.core")
        model = _flash_model()
        cache = model.make_cache()
        cache.seq_len = 1

        def open_cache():
            return _disk_cache(tmp_path, model)

        def save(prompts):
            prompts._store([1], cache)

        writer = mx
        name = "save_safetensors"
    else:
        torch = pytest.importorskip("torch")
        from safetensors import torch as writer

        def open_cache():
            return disk.CudaPromptCache(cache_dir=tmp_path, min_tokens=1)

        def save(prompts):
            prompts.store([1], {"tensors": {"k": torch.ones(1)}, "meta": {}})

        name = "save_file"

    prompts = open_cache()
    original = disk.os.replace

    def fail_metadata(src, dest):
        if dest.name.endswith(".meta.json"):
            raise OSError("disk full")
        original(src, dest)

    def fail_tensor(*args):
        from pathlib import Path

        Path(args[0] if backend == "slot" else args[1]).write_bytes(b"partial")
        raise OSError("disk full")

    with monkeypatch.context() as mp:
        if failure == "metadata":
            mp.setattr(disk.os, "replace", fail_metadata)
        else:
            mp.setattr(writer, name, fail_tensor)
        save(prompts)
    assert not list(tmp_path.iterdir())
    save(open_cache())
    committed = set(tmp_path.iterdir())
    assert len(committed) == 2
    other = tmp_path / "model.safetensors"
    other.write_bytes(b"weights")
    stem = f"{backend}_1234567890_abc123ef"
    for filename in [f"{stem}.safetensors", f".{stem}.safetensors.tmp",
                     f".{stem}.safetensors.1234abcd.tmp.safetensors", f".{stem}.meta.json.1234abcd.tmp"]:
        (tmp_path / filename).write_bytes(b"orphan")
    open_cache()
    assert set(tmp_path.iterdir()) == committed | {other}


def test_drafter_partial_window():
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.inkling.drafter import DSparkDrafterMLX

    drafter = object.__new__(DSparkDrafterMLX)
    drafter.num_kv_heads = drafter.num_layers = 1
    drafter._kv_dim = drafter.head_dim = 4
    drafter.window, drafter.block_size, drafter.local_layers = 1024, 8, {0}
    drafter.ctx_k, drafter.ctx_v, drafter._ctx_cur, drafter._ctx_cap = [None], [None], [0], [0]
    drafter.fuse_alpha, drafter.head_dflare_norm = mx.ones((2, 4)), mx.ones(4)
    drafter.rope_theta, drafter.eps = 10000., 1e-6
    drafter.layers = [{"dflare_norm": mx.ones(4), "k_norm_ctx": mx.ones(4),
                       "kv_ctx_proj": lambda ctx, **kw: mx.concatenate([ctx, ctx], axis=1)}]
    taps = mx.arange(2304 * 16, dtype=mx.float32).reshape(2304, 4, 4) % 13
    for start in (0, 768, 1536):
        drafter.push_context(taps[start:start + 768], start)
        if start == 0:
            first = np.array(drafter.ctx_v[0][:, :, :768])
        elif start == 768:
            assert drafter._ctx_cur == [1536]
            np.testing.assert_array_equal(np.asarray(drafter.ctx_v[0][:, :, :768]), first)
            tail = np.array(drafter.ctx_k[0][:, :, 512:1536])
    assert drafter._ctx_cur == [1792] and drafter.ctx_len == 2304
    np.testing.assert_array_equal(np.asarray(drafter.ctx_k[0][:, :, :1024]), tail)


@pytest.mark.parametrize("mode", ["dense", "autodyn16", "autospec"])
def test_turbo_context_boundary(mode):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.turbo4.engine import Turbo4MLXEngine

    engine = object.__new__(Turbo4MLXEngine)
    engine.max_position_embeddings = engine.max_seq = 64
    engine.mtp = {}
    engine._last_logp4 = engine._last_step1_prob = None

    def prefill(ids, **kw):
        engine.base_pos = len(ids)
        return 1, None, None

    def step(root):
        engine.base_pos += 1
        return mx.array([int(root.item()) + 1]), None

    engine.prefill, engine._target_t1_step = prefill, step
    assert list(engine.stream_tokens([1] * 63, max_tokens=1, mode=mode)) == [[1]]
    assert list(engine.stream_tokens([1] * 61, max_tokens=3, mode=mode)) == [[1], [2], [3]]
    with pytest.raises(ValueError, match="exceeds"):
        list(engine.stream_tokens([1] * 63, max_tokens=2, mode=mode))
    if mode != "dense":
        # Both speculative loops can reach the boundary after the previous round commits.
        run = engine._stream_autodyn16 if mode == "autodyn16" else engine._stream_autospec_zb
        assert list(run([1] * 61, max_tokens=3, eos=set(), stats_out=None)) == [[1], [2], [3]]


class _Tokenizer:
    vocab: ClassVar = {1: "thought", 2: "answer", 3: '{"name":"add","arguments":{"x":1}}', 4: "more",
             5: "<tool_call>", 6: "</tool_call>", 7: "<think>", 8: "</think>", 9: "eos"}

    def __init__(self, special=True):
        self.special = special

    def convert_tokens_to_ids(self, label):
        if self.special:
            return next((i for i, s in self.vocab.items() if s == label), -1)
        return -1

    def decode(self, ids, **kwargs):
        return "".join(self.vocab[i] for i in ids)


@pytest.mark.parametrize("special", [False, True])
def test_qwen_tool_frames(special):
    def parse(ids, *, thinking=False):
        parser = server.Qwen4OutputParser(_Tokenizer(special), {9}, {"add"}, starts_in_think=thinking)
        events = [event for t in ids for event in parser.feed(t)]
        return events + parser.close(), parser.finish

    for ids in ([5, 3], [5, 3, 9], [5, 3, 8, 9]):
        assert parse(ids) == ([], "stop")
    for ids, thinking in [([1, 5, 3, 6, 4, 8, 2, 9], True), ([7, 1, 5, 3, 6, 4, 8, 2], False)]:
        events, finish = parse(ids, thinking=thinking)
        assert finish == "stop" and not any(k == "tool" for k, v in events)
        assert "".join(v for k, v in events if k == "content") == "answer"
        assert "more" in "".join(v for k, v in events if k == "reasoning")
    events, finish = parse([5, 3, 6, 9])
    assert finish == "tool_calls" and len(events) == 1
    assert events[0][1]["function"]["name"] == "add"


@contextmanager
def _http(engine, *, remote=False):
    handler = server.make_handler(engine, "test", api_key="test-key" if remote else None, loopback=not remote)
    with server.BoundedHTTPServer(("127.0.0.1", 0), handler) as srv:
        thread = threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True)
        thread.start()

        def post(endpoint, payload, *, half_close=False):
            conn = HTTPConnection(*srv.server_address, timeout=3)
            try:
                headers = {"Content-Type": "application/json"}
                if remote:
                    headers["Authorization"] = "Bearer test-key"
                conn.request("POST", endpoint, json.dumps(payload), headers)
                if half_close:
                    conn.sock.shutdown(socket.SHUT_WR)
                response = conn.getresponse()
                return response.status, response.read()
            finally:
                conn.close()

        try:
            yield post
        finally:
            srv.shutdown()
            thread.join()


@pytest.mark.parametrize("engine_cls", [server.Engine, cuda_server.Engine])
@pytest.mark.parametrize("remote", [True, False])
def test_template_image_policy(engine_cls, remote):
    seen = []

    def prepare(req):
        seen.append((req["_remote_image_client"], req["cache_prompt"]))
        raise server.RequestError(400, "stop before loading images")

    engine = object.__new__(engine_cls)
    engine.nano = SimpleNamespace(prepare=prepare)
    engine.tok = engine.tokenizer = SimpleNamespace(render=str)
    with _http(engine, remote=remote) as post:
        for endpoint, payload in [("/apply-template", {}), ("/v1/chat/completions", {}),
                                  ("/v1/responses", {"input": "hi"})]:
            payload.update(_remote_image_client=not remote, cache_prompt=True)
            status, body = post(endpoint, payload)
            assert status == 400, body
    assert seen == [(remote, not remote)] * 3


def test_responses_image_sources():
    content = [
        {"type": "input_image", "image_url": "https://example.org/a"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AQ=="}},
    ]
    req = server.responses_to_openai({"input": [{"role": "user", "content": content}]})
    images = []
    server.normalize_messages(req["messages"], images=images)
    assert images == ["https://example.org/a", "data:image/jpeg;base64,AA==", "data:image/png;base64,AQ=="]


@pytest.mark.parametrize("finish", ["length", "stop"])
def test_responses_stream_items(finish):
    def run(job, emit, gone):
        for kind, text in [("content", "A"), ("reasoning", "R"), ("content", "B"),
                           ("reasoning", "S"), ("content", "C"), ("content", "D")]:
            emit(kind, text)
        return {}, finish

    with _http(SimpleNamespace(prepare=lambda req: req, run=run)) as post:
        status, body = post("/v1/responses", {"input": "hi", "stream": True})
    assert status == 200
    events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith(b"data: ")]
    terminal = "incomplete" if finish == "length" else "completed"
    assert events[-1]["type"] == f"response.{terminal}"
    response = events[-1]["response"]
    assert response["status"] == terminal and response["output_text"] == "ABCD"
    items = [event["item"] for event in events if event["type"] == "response.output_item.done"]
    assert items == response["output"]
    assert [it["status"] for it in items] == ["completed"] * 4 + [terminal]
    assert [(it.get("content") or it["summary"])[0]["text"] for it in items] == ["A", "R", "B", "S", "CD"]
    if finish == "length":
        assert response["incomplete_details"]["reason"] == "max_output_tokens"


def test_half_closed_client():
    def run(job, emit, gone):
        if gone():
            raise server.ClientGone()
        emit("content", "received")
        return {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}, "stop"

    with _http(SimpleNamespace(prepare=lambda req: {}, run=run)) as post:
        status, body = post("/v1/chat/completions", {"messages": []}, half_close=True)
    assert status == 200 and json.loads(body)["choices"][0]["message"]["content"] == "received"


@pytest.mark.parametrize("engine_cls", [server.Engine, cuda_server.Engine])
def test_null_completion_limit(engine_cls):
    engine = object.__new__(engine_cls)
    engine.args = SimpleNamespace(context=4096, max_tokens=2000, temp=0., top_p=1.)
    engine.fmt, engine.rt, engine.ids = "lamq", SimpleNamespace(), {}
    engine.is_qwen4, engine.supports_sampling_filters = False, True
    engine.tokenize = lambda text: [1]
    engine._render = lambda *args, **kw: ("text", set(), False, "off")
    engine._apply_template = lambda *args, **kw: ("text", "off", set())
    for preferred, legacy, expected in [(None, 1, 1), (3, 1, 3), (None, None, 2000)]:
        job = engine.prepare({"max_completion_tokens": preferred, "max_tokens": legacy})
        assert job["max_tokens"] == expected
    with pytest.raises(server.RequestError):
        engine.prepare({"max_completion_tokens": None, "max_tokens": False})


@pytest.mark.parametrize("backend", ["mlx", "cuda"])
@pytest.mark.parametrize("exit_kind", ["normal", "cancel", "exception"])
@pytest.mark.parametrize("disabled_by", ["server", "client"])
def test_private_recall_session(monkeypatch, backend, exit_kind, disabled_by):
    tok = _Tokenizer()
    args = SimpleNamespace(prompt_cache=0 if disabled_by == "server" else None, prefill_chunk=-1)
    job = {"ids": [1, 2], "max_tokens": 1, "temp": 0., "temperature": 0., "top_p": 1.,
           "starts_in_think": False, "seed": None, "tool_names": set(), "effort": "off",
           "blocked_token": None, "use_cache": disabled_by == "server"}
    previous = object()
    observed = []

    def stream(owner, ids, **kw):
        assert getattr(owner, attr) is None
        setattr(owner, attr, list(ids))
        observed.append(owner is runtime)
        if exit_kind == "exception":
            raise ValueError("stopped")
        yield [2] if backend == "mlx" else 2

    if backend == "mlx":
        pytest.importorskip("mlx.core")
        from runtime_mlx.runtime import Runtime

        runtime = Runtime(SimpleNamespace(_bounded_cfg=object()), tok)
        attr = "_bounded_session"
        monkeypatch.setattr(Runtime, "_token_batches", stream)
        engine = object.__new__(server.Engine)
        engine.args, engine.fmt, engine.rt, engine.hf, engine.eos_ids = args, "lamq", runtime, tok, {9}
        run = engine._run
    else:
        from runtime_cuda import LoadedModel

        runtime = LoadedModel(object(), None, "test", "lamq_torch", 0)
        attr = "bounded_session"
        monkeypatch.setattr(cuda_server, "stream_tokens", stream)
        engine = object.__new__(cuda_server.Engine)
        engine.model, engine.tokenizer, engine.args, engine.eos = runtime, tok, args, {9}
        engine.lock, engine.bounded, engine.is_inkling, engine.is_qwen4 = threading.Lock(), True, False, False
        engine.prompt_cache = engine.drafter = engine.draft_block_size = None
        engine.supports_prefill_chunk = True
        run = engine.run
    setattr(runtime, attr, previous)

    def emit(*event):
        if exit_kind == "cancel":
            raise server.ClientGone()

    if exit_kind == "normal":
        run(job, emit, lambda: False)
    else:
        with pytest.raises(server.ClientGone if exit_kind == "cancel" else ValueError):
            run(job, emit, lambda: False)
    assert observed == [False] and getattr(runtime, attr) is previous
    assert server._recall_runtime(runtime, {"use_cache": True}, SimpleNamespace(prompt_cache=1)) is runtime


def test_long_prefill_leaves_room_for_decoders(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.inkling import batch

    pool = _pool(sliding=38, global_blocks=64)
    model = SimpleNamespace(cfg=batch.Inkling2Config(), layers=[], lm_head=SimpleNamespace(order_np=[7]))
    with patch.object(batch, "PagedInklingPool", return_value=pool):
        scheduler = batch.ContinuousBatchScheduler(model, max_batch=2, prefill_step=8192, auto_start=False)

    def forward(model, ids, pool, seqs, K, **kwargs):
        batch._prepare_batch_meta(pool, seqs, K)
        return mx.ones((len(seqs), 1, 1)), None

    monkeypatch.setattr(batch, "forward_batched", forward)
    for length in (18 * 64, 32 * 64):
        job = {"ids": list(range(length)), "max_tokens": 4, "temp": 0., "top_p": 1., "top_k": 0}
        scheduler.submit(job, lambda: False)
    scheduler._admit_pending()
    assert scheduler._run_prefill_quantum(scheduler._prefilling[0]) == 18 * 64
    second = scheduler._prefilling[0]
    assert scheduler._run_prefill_quantum(second) == 64  # Reused 18 blocks, leaving one private tail.
    assert second.reused_tokens == 18 * 64
    scheduler._run_decode_step()
    assert len(scheduler._decoding[0].seq.generated) == 2
    while scheduler._prefilling:
        assert scheduler._run_prefill_quantum(second) > 0
    for _ in range(3):
        scheduler._run_decode_step()
    assert not scheduler._decoding and not any(pool.g_ref) and not any(pool.s_ref)


def test_inkling_adapter_prefix_identity(tmp_path):
    pytest.importorskip("mlx.core")
    from runtime_mlx.inkling.model import Inkling2LoopPackedMLX

    model = object.__new__(Inkling2LoopPackedMLX)
    model.layers = []
    model.make_cache = _flash_model().make_cache

    def forward(ids, cache):
        cache.seq_len += len(ids)
        return 0, cache

    model.forward_argmax = model.forward_prefill_chunk = forward
    prompts = disk.DiskPromptCache(tmp_path, min_tokens=1)

    def reused():
        return prompts.prefill(model, [1, 2, 3], ordered=False)[-1]

    assert (reused(), reused()) == (0, 2)
    with patch("runtime_mlx.inkling.model._match_adapters", return_value=({}, {})):
        for _ in range(2):
            model.attach_adapter([])
            assert (reused(), reused()) == (0, 2)
    model.clear_adapters()
    assert reused() == 2  # Original base snapshot is safe to reuse.


def test_disk_drafter_after_compaction(tmp_path):
    mx = pytest.importorskip("mlx.core")
    model = _flash_model()
    prompts = _disk_cache(tmp_path, model)
    cache = model.make_cache()
    for start, end in [(0, 5), (3, 9)]:
        cache.seq_len = end
        rows = mx.arange(start, end, dtype=mx.float16).reshape(1, 1, -1, 1)
        state = {"ctx_k": [rows], "ctx_v": [rows + 1], "_ctx_cur": [end - start],
                 "_ctx_cap": [end - start], "ctx_len": end, "f_rnn": None}
        prompts._store(list(range(end)), cache, SimpleNamespace(context_state=lambda snapshot=state: snapshot))
    hit = _disk_cache(tmp_path, model)._match(list(range(10)), True)
    assert hit["drafter"]["ctx_len"] == 9
    assert hit["drafter"]["ctx_k"][0][0, 0, :6, 0].tolist() == list(range(3, 9))
