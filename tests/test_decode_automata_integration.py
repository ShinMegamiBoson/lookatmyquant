"""Offline decoder checks with miniature caches and no downloaded weights."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from runtime_mlx.decode_automata import (
    AUTOMATON_PROFILE_CHOICES,
    get_profile,
    resolve_automaton_profile,
)

ROOT = Path(__file__).resolve().parents[1]


def test_core_imports_without_tensor_or_tokenizer_packages():
    # -S removes site packages. Also reject attempted optional imports, even if caught.
    code = """
import sys
class BlockBackendImports:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in {'mlx', 'mlx_lm', 'torch', 'numpy', 'transformers'}:
            raise AssertionError(name)
sys.meta_path.insert(0, BlockBackendImports())
from runtime_mlx.decode_automata import RowAutomaton, resolve_automaton_profile
row = RowAutomaton(resolve_automaton_profile('stock'), None, 2, 0)
row.step(1)
assert row.telemetry()['generated_tokens'] == 1
"""
    subprocess.run([sys.executable, "-S", "-c", code], cwd=ROOT, check=True)


@pytest.mark.parametrize(("family", "name"), [
    ("qwen35", "qwen35_4b_v5"),
    ("qwen4", "qwen4_35b_a3b_v5"),
    ("inkling", "inkling_2_mini_v5"),
    ("inkling2", "inkling_2_mini_v5"),
    ("qwen3", "qwen3_8b_v5"),
])
def test_auto_and_explicit_profiles_share_the_registered_policy(family, name):
    profile = get_profile(name)
    assert resolve_automaton_profile("auto", model_family=family) is profile
    assert resolve_automaton_profile(name) is profile


def test_profile_bypass_and_errors():
    assert resolve_automaton_profile(None) is None
    assert resolve_automaton_profile("off") is None
    assert resolve_automaton_profile("stock") is get_profile("stock")
    with pytest.raises(ValueError, match="family"):
        resolve_automaton_profile("auto", model_family="unknown")
    with pytest.raises(ValueError, match="profile"):
        resolve_automaton_profile("typo")


def test_both_cli_parsers_accept_the_same_profile_choices():
    import argparse

    from runtime_cuda import cli as cuda_cli
    from runtime_mlx.cli import build_parser

    parser = build_parser()
    for args in (["generate", "pack", "-p", "hi"], ["chat", "pack"], ["serve", "pack"]):
        assert parser.parse_args(args).automaton_profile is None
        for choice in AUTOMATON_PROFILE_CHOICES:
            assert parser.parse_args([*args, "--automaton-profile", choice]).automaton_profile == choice
    cuda_parser = argparse.ArgumentParser()
    cuda_cli.add_benchmark_command(cuda_parser.add_subparsers())
    args = ["benchmark", "pack", "--tokens", "1"]
    assert cuda_parser.parse_args(args).automaton_profile is None
    for choice in AUTOMATON_PROFILE_CHOICES:
        assert cuda_parser.parse_args([*args, "--automaton-profile", choice]).automaton_profile == choice


@pytest.fixture(autouse=True)
def _cpu_only():
    try:
        import mlx.core as mx
    except ImportError:
        yield
        return
    with mx.stream(mx.cpu):
        previous = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            yield
        finally:
            mx.set_default_device(previous)


class _Tokenizer:
    """ASCII plus the native channel switches."""

    chat_template = "simple"
    tags = ("<think>", "</think>", "<|content_thinking|>", "<|end_message|>",
            "<|message_model|>", "<|content_text|>", "<|im_end|>", "<tool_call>")
    pieces = tuple(chr(i) for i in range(128)) + tags
    eos_token_id = pieces.index("<|im_end|>")

    def apply_chat_template(self, messages, *, tokenize=True, enable_thinking=False, **kwargs):
        text = messages[-1]["content"] + ("<think>" if enable_thinking else "</think>")
        return self.encode(text) if tokenize else text

    def get_vocab(self):
        return {piece: i for i, piece in enumerate(self.pieces)}

    def encode(self, text, **kwargs):
        ids = []
        while text:
            piece = next((tag for tag in self.tags if text.startswith(tag)), text[0])
            ids.append(self.pieces.index(piece))
            text = text[len(piece):]
        return ids

    def decode(self, ids, **kwargs):
        return "".join(self.pieces[i] for i in ids)


class _CacheTrace:
    """A tiny model whose logits expose the live cursor, branch history and recurrent state."""

    def __init__(self, backend, family):
        from types import SimpleNamespace
        self.family = family
        self.torch = backend == "cuda"
        self.xp = pytest.importorskip("torch" if self.torch else "mlx.core")
        xp = self.xp

        def zeros(shape):
            return xp.zeros(shape, dtype=xp.float32)

        if family == "qwen35":
            from mlx_lm.models.cache import ArraysCache, KVCache
            self.cache = [ArraysCache(2), KVCache()]
            self.cache[0][0] = zeros((1, 3, 1))
            self.cache[0][1] = zeros((1, 1, 1, 1))
        elif family == "qwen4":
            from runtime_cuda.qwen4.codec import Qwen4Config
            cfg = Qwen4Config(num_hidden_layers=2, layer_types=("linear_attention", "full_attention"),
                              linear_key_head_dim=2, linear_value_head_dim=2, linear_num_key_heads=1,
                              linear_num_value_heads=1, num_key_value_heads=1, head_dim=2,
                              hidden_size=4, indexer_head_dim=2, ple_layer_ids=(1,), eos_token_id=0)
            if self.torch:
                from runtime_cuda.qwen4.model import Qwen4Cache
                self.cache = Qwen4Cache(cfg, device="cpu", max_seq=256)
            else:
                import numpy as np

                from runtime_mlx.qwen4.model import Qwen4CacheMLX
                c = self.cache = Qwen4CacheMLX(cfg, max_seq=256)
                c.gdn_rec[0], c.gdn_conv[0] = zeros((1, 1, 2, 2)), zeros((1, 3, 6))
                c.k_cache[1], c.v_cache[1] = zeros((1, 1, 256, 2)), zeros((1, 1, 256, 2))
                c.qsa_k_raw[1], c.qsa_k_cmp[1] = zeros((1, 8, 2)), zeros((1, 64, 2))
                c.ple_conv[0], c.ple_ctx[0] = zeros((1, 6, 16)), np.zeros((1, 2), dtype=int)
        elif self.torch:
            self.cache = SimpleNamespace(seq_len=0, pos=xp.zeros(1, dtype=xp.int32),
                                         conv_state=[[zeros((4,)), zeros((4,))]],
                                         canonical_slot=[0], slot_ring=[True],
                                         kv=[zeros((2, 1, 4, 1))], k2v1_slots=[None])
        else:
            self.cache = SimpleNamespace(seq_len=0, kv_len=[0], kv_start=[0], kv_cap=[4],
                                         kv_is_sliding=[True], kv_f16=[zeros((2, 1, 4, 1))],
                                         conv_states=[[zeros((1,)) for _ in range(4)]])

    def router_assignments(self):
        return {0: [1, 3], 1: [0, 2]}

    def feed(self, token):
        xp, c = self.xp, self.cache
        if self.family == "qwen35":
            rec, kv = c
            cell = xp.array([token], dtype=xp.float32).reshape(1, 1, 1, 1)
            rec[0][:, kv.offset % 3, :] = token
            rec[1][:] = (rec[1] * 3 + token) % 241
            keys, vals = kv.update_and_fetch(cell, cell + 1)
            state = [rec[0].sum(), rec[1].sum(), keys.sum(), vals.sum()]
        elif self.family == "qwen4":
            i = c.seen_tokens
            c.gdn_conv[0][:, i % 3] = token
            c.gdn_rec[0][:] = (c.gdn_rec[0] * 3 + token) % 241
            c.ple_conv[0][:, i % 6] = token
            c.ple_ctx[0][:, i % 2] = token
            c.k_cache[1][:, :, i], c.v_cache[1][:, :, i] = token, token + 1
            c.qsa_k_raw[1][:, i % 8] = token
            if (i + 1) % 4 == 0:
                c.qsa_k_cmp[1][:, i // 4] = token
            c.seen_tokens += 1
            state = [c.gdn_conv[0].sum(), c.gdn_rec[0].sum(), c.ple_conv[0].sum(),
                     int(c.ple_ctx[0].sum()), c.k_cache[1][:, :, :i+1].sum(),
                     c.v_cache[1][:, :, :i+1].sum(), c.qsa_k_raw[1].sum(),
                     c.qsa_k_cmp[1][:, :(i+1)//4].sum()]
        else:
            i = c.seq_len
            if self.torch:
                c.kv[0][:, :, i % 4, :] = token
                c.conv_state[0][0][i % 4], c.conv_state[0][1][(i + 1) % 4] = token, token + 1
                c.pos.add_(1)
                state = [c.kv[0].sum(), c.conv_state[0][0].sum(), c.conv_state[0][1].sum(), c.pos.sum()]
            else:
                c.kv_f16[0][:, :, i % 4, :] = token
                c.conv_states[0][i % 4][:] = token
                c.kv_len[0], c.kv_start[0] = min(i + 1, 4), max(0, i - 3)
                state = [c.kv_f16[0].sum(), *[v.sum() for v in c.conv_states[0]],
                         c.kv_len[0], c.kv_start[0]]
            c.seq_len += 1
        if hasattr(c, "automaton_routes"):
            c.automaton_routes.update({k: xp.tensor(v) for k, v in self.router_assignments().items()})
        # Distinct output coordinates make corruption of one cache component observable.
        values = [float(x) for x in state]
        values.extend([0.] * (len(_Tokenizer.pieces) - len(values)))
        return xp.tensor(values) if self.torch else xp.array(values)


def _small_policy(family):
    from dataclasses import replace
    base = resolve_automaton_profile("auto", model_family=family)
    return replace(
        base, soft_exit_margin_toks=0,
        stack=replace(base.stack, first_checkpoint_toks=2, checkpoint_interval_toks=64,
                      min_rewind_backtrack_toks=1),
        loop_detector=replace(base.loop_detector, gdn_tap_stride=1, router_tap_stride=1,
                              periodic_min_period=2, periodic_max_period=4, periodic_min_reps=3,
                              periodic_min_span=8),
    )


@pytest.mark.parametrize(("backend", "family"), [
    ("mlx", "qwen35"), ("mlx", "qwen4"), ("mlx", "inkling"),
    ("cuda", "qwen4"), ("cuda", "inkling"),
])
def test_transaction_replays_only_surviving_tokens(backend, family, monkeypatch):
    tok = _Tokenizer()
    profile = _small_policy(family)
    prompt = tok.encode(profile.think_open)
    prefix = tok.encode("ok\n")
    branch = "xy" * 5
    draws = iter(prefix + tok.encode(branch))
    tracing = _CacheTrace(backend, family)
    before_stop = []

    def next_token(logits):
        token = next(draws, tok.eos_token_id)
        if token == tok.eos_token_id:
            before_stop.append(logits)
        return token

    if backend == "mlx":
        from runtime_mlx.automaton_mlx import _Sampler, stream_automaton
        xp = tracing.xp

        def draw(self, logits, action, history):
            return xp.array(next_token(logits)), xp.array(0.)

        monkeypatch.setattr(_Sampler, "draw", draw)
        def forward(model, cache, tokens, in_think):
            for token in tokens:
                logits = model.feed(token)
            return logits
        stats = {}
        stream = stream_automaton(tracing, tok, prompt, profile=profile, model_family=family,
                                  max_tokens=256, cache=tracing.cache, forward=forward,
                                  eos_ids={tok.eos_token_id}, stats_out=stats)
    else:
        from runtime_cuda.automaton_cuda import _CUDAAutomatonController
        ctl = _CUDAAutomatonController(profile, tok, prompt, 256, model_family=family)
        monkeypatch.setattr(ctl.sampler, "draw", lambda logits, *args: (next_token(logits), 0.))
        logits = tracing.feed(prompt[0])
        stream = ctl.stream(tracing.cache, logits, tracing.feed, stop_ids={tok.eos_token_id})
    tokens = [token for chunk in stream for token in chunk]
    telemetry = stats["automaton"] if backend == "mlx" else ctl.telemetry()
    assert tokens[-1] == tok.eos_token_id
    assert telemetry["pushes"] >= 1
    assert telemetry["checkpoint_restores"] > 0
    assert any(event["kind"] == "POP_AND_INJECT" for event in telemetry["events"])
    assert telemetry["tokens_erased"] >= 8
    if family in ("qwen4", "qwen35"):
        assert telemetry["gdn_drift"]["taps"] > 0
    if family in ("qwen4", "inkling"):
        assert telemetry["router_drift"]["taps"] > 0
    clean = _CacheTrace(backend, family)
    for token in [*prompt, *tokens[:-1]]:
        expected = clean.feed(token)
    actual, = before_stop
    xp = tracing.xp
    if backend == "cuda":
        assert xp.equal(actual.view(xp.uint8), expected.view(xp.uint8))
    else:
        assert xp.array_equal(actual.view(xp.uint8), expected.view(xp.uint8)).item()
    assert float(xp.abs(actual - expected).max()) == 0.


def test_mlx_lm_qwen3_kv_only_runtime():
    mx = pytest.importorskip("mlx.core")
    from mlx_lm.models.qwen3 import Model, ModelArgs

    from runtime_mlx import Runtime

    tok = _Tokenizer()
    mx.random.seed(123)
    model = Model(ModelArgs(model_type="qwen3", hidden_size=32, num_hidden_layers=2,
                            intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
                            rms_norm_eps=1e-6, vocab_size=len(tok.pieces), max_position_embeddings=512,
                            head_dim=8, tie_word_embeddings=True, rope_theta=10000.))
    runtime = Runtime(model, tok, format_name="mlx_lm")
    result = runtime.generate(tok.encode("</think> Ready"), automaton_profile="auto", max_tokens=4)
    telemetry = result.stats["automaton"]
    assert telemetry["profile"] == "qwen3_8b_v5"
    assert telemetry["pushes"] > 0 and telemetry["sampled_tokens"] > 0
    assert telemetry["gdn_drift"]["taps"] == 0


@pytest.mark.parametrize("top_p", [0., .7, 1.])
def test_seeded_patches_and_entropy_match_across_backends(top_p):
    import math
    torch = pytest.importorskip("torch")
    mx = pytest.importorskip("mlx.core")
    from runtime_cuda.automaton_cuda import _CUDAActionSampler
    from runtime_mlx.automaton_mlx import _Sampler
    from runtime_mlx.decode_automata import AutomatonAction

    action = AutomatonAction(logit_patches=((0, -math.inf), (2, 1.), (2, -.5)))
    scores = [8., 1., 1., .25]
    ms = _Sampler(.8, top_p, 3, 0., 47)
    cs = _CUDAActionSampler(.8, top_p, 3, 47, 0.)
    seen = torch.zeros(4, dtype=torch.bool)
    for step in range(12):
        token, entropy = ms.draw(mx.array(scores), action, [1] * step)
        cuda_token, cuda_entropy = cs.draw(torch.tensor(scores), action, step, seen, None)
        assert int(token) == cuda_token != 0
        assert cuda_entropy == pytest.approx(float(entropy), abs=1e-6)
        assert 0 < cuda_entropy < math.log(3)
    cached = cs.device_patch(action.logit_patches, torch.device("cpu"))
    assert cached is cs.device_patch(tuple(pair for pair in action.logit_patches), torch.device("cpu"))


@pytest.mark.parametrize("family", ["qwen4", "inkling"])
def test_cuda_public_stream_on_cpu(family):
    from types import SimpleNamespace
    torch = pytest.importorskip("torch")
    from runtime_cuda import stream_tokens

    tok = _Tokenizer()
    trace = _CacheTrace("cuda", family)

    class Model:
        device = torch.device("cpu")
        config = SimpleNamespace(vocab_size=len(tok.pieces), eos_token_id=tok.eos_token_id)
        cfg = SimpleNamespace(loop_passes=1)
        order = torch.arange(len(tok.pieces))
        loop_k = 1
        loop_conf_thresh = 0.

        def make_cache(self, *args, **kwargs):
            trace.cache.capacity = 2048
            trace.cache.uses_two_tier_kv = False
            return trace.cache

        def prefill(self, ids, cache, **kwargs):
            for token in ids:
                scores = trace.feed(int(token))
            if family == "qwen4":
                return scores.reshape(1, 1, -1), None
            return scores.reshape(1, -1)

        def decode_step(self, ids, cache, **kwargs):
            return self.prefill(ids, cache, **kwargs)

        def logits(self, hidden, **kwargs):
            return hidden

        def forward(self, ids, cache, **kwargs):
            return self.prefill(ids.flatten(), cache)[0]

    engine = "triton" if family == "inkling" else "qwen4"
    model = SimpleNamespace(engine=engine, target=Model(), context_limit=256)
    stats = {}
    policy = resolve_automaton_profile("auto", model_family=family)
    prompt = tok.encode(policy.think_open)
    result = list(stream_tokens(model, prompt, automaton_profile="auto", tokenizer=tok,
                                max_tokens=1, eos_ids={tok.eos_token_id}, stats_out=stats))
    assert result == tok.encode(policy.think_close)
    assert stats["automaton"]["force_exits"] == 1
    assert stats["automaton"]["profile"] == policy.name
    assert stats["generated_tokens"] == 1


def _qwen35_config():
    return {
        "vocab_size": len(_Tokenizer.pieces), "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "max_position_embeddings": 512,
        "linear_num_key_heads": 2, "linear_num_value_heads": 2, "linear_key_head_dim": 8, "linear_value_head_dim": 8,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0,
                         "partial_rotary_factor": 0.5, "mrope_section": [1, 1, 0]},
    }


def _torch_qwen35():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        cfg = Qwen3_5TextConfig(**_qwen35_config(), layer_types=["linear_attention", "full_attention"])
        return Qwen3_5ForCausalLM(cfg).eval()


def _mlx_qwen35():
    mx = pytest.importorskip("mlx.core")
    from mlx_lm.models.qwen3_5 import Model, ModelArgs

    from runtime_mlx import Runtime

    mx.random.seed(7)
    cfg = dict(_qwen35_config(), model_type="qwen3_5_text", full_attention_interval=2)
    model = Model(ModelArgs(model_type="qwen3_5", text_config=cfg))
    model.eval()
    return Runtime(model, _Tokenizer(), format_name="opgraph-packed-1")


@pytest.mark.parametrize("name", ["auto", "qwen35_4b_v5_adaptive"])
def test_qwen35_generate_cli_and_python(name, monkeypatch, capsys):
    import json

    from runtime_mlx import cli

    runtime = _mlx_qwen35()
    monkeypatch.setattr(cli.Runtime, "load", lambda *args, **kwargs: runtime)
    options = {"automaton_profile": name, "thinking": True, "max_tokens": 4, "top_k": 5, "seed": 21, "temp": 0.8}
    expected = runtime.generate("Hi", **options)
    chat = runtime.chat([{"role": "user", "content": "Hi"}], **options)
    assert chat.token_ids == expected.token_ids
    assert cli.main(["generate", "pack", "-p", "Hi", "--thinking", "--automaton-profile", name,
                     "--max-tokens", "4", "--temp", "0.8", "--top-k", "5", "--seed", "21", "--json"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["text"] == expected.text
    assert expected.token_ids[:1] == runtime.tokenizer.encode("</think>")
    assert output["automaton"]["profile"] == resolve_automaton_profile(name, model_family="qwen35").name
    assert output["automaton"]["sampled_tokens"] > 0


@pytest.mark.parametrize("name", ["auto", "qwen35_4b_v5_adaptive"])
def test_torch_qwen35_stream_on_cpu(name, tmp_path):
    from runtime_cuda import LoadedModel, stream_tokens

    tok = _Tokenizer()
    (tmp_path / "config.json").write_text('{"max_position_embeddings": 512}')
    model = LoadedModel(_torch_qwen35(), tmp_path, "local", "lamq_torch", 0, tokenizer=tok)
    stats = {}
    output = list(stream_tokens(model, tok.encode("Hi<think>"), max_tokens=4, automaton_profile=name,
                                eos_ids={tok.eos_token_id}, temperature=.8, top_k=5, seed=21,
                                prefill_chunk=2, stats_out=stats))
    assert output[:1] == tok.encode("</think>")
    assert stats["automaton"]["profile"] == resolve_automaton_profile(name, model_family="qwen35").name
    assert stats["automaton"]["sampled_tokens"] > 0


def test_mlx_qwen35_bitwise_rewind_and_auto_parity():
    mx = pytest.importorskip("mlx.core")
    from mlx_lm.models.cache import make_prompt_cache

    from runtime_mlx.automaton_mlx import _MLXHybridCheckpointBank

    runtime = _mlx_qwen35()
    prompt = runtime.encode_prompt("Hi", thinking=True)
    auto = runtime.generate(prompt, automaton_profile="auto", max_tokens=8)
    explicit = runtime.generate(prompt, automaton_profile="qwen35_4b_v5", max_tokens=8)
    assert auto.token_ids == explicit.token_ids and auto.token_ids

    def advance(cache, tokens):
        logits = runtime.model(mx.array([tokens]), cache=cache)[0, -1]
        mx.eval(logits)
        return logits

    def same_bits(actual, expected):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        assert mx.array_equal(actual.view(mx.uint8), expected.view(mx.uint8)).item()
        assert mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32)).max().item() == 0.0

    cache = make_prompt_cache(runtime.model)
    clean = make_prompt_cache(runtime.model)
    first, reference = advance(cache, prompt), advance(clean, prompt)
    bank = _MLXHybridCheckpointBank()
    bank.save(0, cache, 0, first)
    for token in (31, 72, 49):
        advance(cache, [token])
    frame = bank.restore(0, cache)
    same_bits(frame.logits, reference)
    for token in (58, 19, 84):
        same_bits(advance(cache, [token]), advance(clean, [token]))
    # Check every recurrent buffer and every visible attention row after divergence and replay.
    for layer, ref in zip(cache, clean, strict=True):
        if hasattr(layer, "keys"):
            assert layer.offset == ref.offset
            same_bits(layer.keys[..., :layer.offset, :], ref.keys[..., :ref.offset, :])
            same_bits(layer.values[..., :layer.offset, :], ref.values[..., :ref.offset, :])
        else:
            for actual, expected in zip(layer.cache, ref.cache, strict=True):
                same_bits(actual, expected)


def test_torch_qwen35_rewind_restores_real_recurrent_and_attention_state():
    torch = pytest.importorskip("torch")
    from runtime_cuda.automaton_cuda import _CausalCache

    model = _torch_qwen35()
    cache = _CausalCache()

    def feed(ids):
        with torch.no_grad():
            output = model(input_ids=torch.tensor([ids]), use_cache=True, **cache.kwargs)
            cache.update(output)
            return output.logits

    feed([1, 3, 2, 5])
    saved = cache.clone_state()
    assert cache.gdn_rec
    expected = feed([4])
    feed([8, 10, 9])
    cache.restore_state(saved)
    torch.testing.assert_close(feed([4]), expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["mlx", "cuda"])
def test_qwen35_server_profile_without_http(device, tmp_path, monkeypatch):
    from runtime_mlx.cli import build_parser

    (tmp_path / "config.json").write_text('{"max_position_embeddings": 512}')
    (tmp_path / "artifact.json").write_text("{}")
    args = build_parser().parse_args(["serve", str(tmp_path), "--device", device, "--context", "128",
                                      "--automaton-profile", "auto", "--top-k", "4", "--seed", "7"])
    if device == "cuda":
        model = _torch_qwen35()
        from runtime_cuda import server

        monkeypatch.setattr("runtime_cuda.lamq_torch.load_lamq_torch", lambda *a, **kw: (model, _Tokenizer()))
        engine = server.Engine(args)
        run = engine.run
    else:
        runtime = _mlx_qwen35()
        from runtime_mlx import server

        monkeypatch.setattr("runtime_mlx.Runtime.load", lambda *a, **kw: runtime)
        engine = server.Engine.__new__(server.Engine)
        engine._load(args)
        run = engine._run
    try:
        req = {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4}
        job = engine.prepare(req)
        usage, finish = run(job, lambda *_: None, lambda: False)
        assert usage["automaton"]["profile"] == "qwen35_4b_v5"
        assert usage["automaton"]["force_exits"] == 1
        assert usage["completion_tokens"] == 4
        assert finish in ("stop", "length")
    finally:
        engine.close()


def test_cuda_generate_cli_on_cpu(tmp_path, monkeypatch, capsys):
    import json

    from runtime_mlx.cli import main

    model = _torch_qwen35()
    from tokenizers import Tokenizer, models

    tok = _Tokenizer()
    tok.backend_tokenizer = Tokenizer(models.WordLevel(tok.get_vocab()))
    (tmp_path / "config.json").write_text('{"max_position_embeddings": 512}')
    (tmp_path / "artifact.json").write_text("{}")
    monkeypatch.setattr("runtime_cuda.lamq_torch.load_lamq_torch", lambda *a, **kw: (model, tok))
    assert main(["generate", str(tmp_path), "--device", "cuda", "-p", "Hi", "--thinking", "--json",
                 "--automaton-profile", "qwen35_4b_v5_adaptive", "--max-tokens", "4",
                 "--temp", "0.8", "--top-k", "5", "--seed", "21"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["automaton"]["profile"] == "qwen35_4b_v5_adaptive"
    assert result["automaton"]["sampled_tokens"] == 1


@pytest.mark.parametrize("family", ["qwen4", "inkling"])
def test_mlx_packed_public_stream_on_cpu(family):
    from types import SimpleNamespace
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx import Runtime
    from runtime_mlx.automaton_common import mlx_router_assignments

    trace = _CacheTrace("mlx", family)
    tok = _Tokenizer()

    class Model:
        config = SimpleNamespace(eos_token_id=tok.eos_token_id)
        lm_head = SimpleNamespace(cap=None, scatter_to_vocab=lambda x: x)

        def make_cache(self, **kwargs):
            return trace.cache

        def prefill(self, ids, cache, **kwargs):
            for token in ids:
                scores = trace.feed(int(token))
            return scores.reshape(1, 1, -1), cache

        forward_ordered_logits = forward_argmax = prefill

        def forward(self, ids, cache):
            routes = mlx_router_assignments.get()
            if routes is not None:
                routes[self].append(mx.array([1, 2]))
            return self.prefill(ids, cache)

        def __call__(self, ids, cache, **kwargs):
            return self.forward(ids.flatten().tolist(), cache)[0]

    runtime = Runtime(Model(), tok, format_name="qwen4-packed-1" if family == "qwen4" else "inkling2-packed")
    policy = _small_policy(family)
    out = runtime.generate(tok.encode(policy.think_open), automaton_profile=policy,
                           max_tokens=5, max_thinking_tokens=0)
    assert out.token_ids[:1] == tok.encode(policy.think_close)
    assert out.stats["automaton"]["profile"] == policy.name
    assert out.stats["automaton"]["router_drift"]["taps"] > 0
    assert mlx_router_assignments.get() is None


@pytest.mark.parametrize("backend", ["mlx", "cuda"])
def test_adaptive_sampler_cools_and_filters_low_probability_tokens(backend):
    import math

    from runtime_mlx.decode_automata import (
        AutomatonAction,
        SamplingDirective,
        compute_edt_temperature,
    )

    directive = SamplingDirective(edt_enabled=True, edt_t_min=.25, temp_scale=.8, min_p=.9)
    action = AutomatonAction(sampling=directive)
    values = [2., 1., 0.]

    def entropy(temperature):
        weights = [math.exp(v / temperature) for v in values]
        return -sum(w / sum(weights) * math.log(w / sum(weights)) for w in weights)

    expected = entropy(compute_edt_temperature(.8, entropy(1.), directive))
    if backend == "mlx":
        mx = pytest.importorskip("mlx.core")
        from runtime_mlx.automaton_mlx import _Sampler

        sampler = _Sampler(.8, 1., 0, 0., 19)
        draws = [sampler.draw(mx.array(values), action, [1] * step) for step in range(8)]
    else:
        torch = pytest.importorskip("torch")
        from runtime_cuda.automaton_cuda import _CUDAActionSampler

        sampler = _CUDAActionSampler(.8, 1., 0, 19, 0.)
        draws = [sampler.draw(torch.tensor(values), action, step, None, None) for step in range(8)]
    for token, measured in draws:
        assert int(token) == 0
        assert float(measured) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("extra", [
    ["--drafter", "draft"], ["--mtp"], ["--draft-steps", "3"], ["--mode", "linear"],
    ["--global-kv", "bounded"], ["--global-kv", "bounded_recall_pq_8k"],
    ["--image", "example.png"], ["--memory-preset", "all"], ["--device", "cuda", "--engine", "native"],
])
def test_incompatible_cli_flags_fail_before_model_load(extra, capsys):
    from runtime_mlx.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["generate", "pack", "-p", "Hi", "--automaton-profile", "auto", *extra])
    assert exc.value.code == 2
    assert "--automaton-profile is incompatible" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["off", "stock"])
def test_disabled_profile_preserves_existing_options(name):
    from runtime_cuda.cli import automaton_options, validate_draft_args
    from runtime_mlx.cli import build_parser

    args = build_parser().parse_args(["generate", "pack", "--automaton-profile", name, "--mtp", "--draft-steps", "3"])
    validate_draft_args(args)
    assert not automaton_options(args)
    assert args.drafter == "mtp" and args.draft_block_size == 3


def test_mismatched_policy_fails_for_strings_and_resolved_objects():
    from runtime_mlx.automaton_common import active_profile

    for profile in ("qwen35_4b_v5_adaptive", get_profile("qwen35_4b_v5_adaptive")):
        with pytest.raises(ValueError, match="requires qwen35"):
            active_profile(profile, "inkling2")


def test_profile_selection_never_runs_model_generated_programs():
    from runtime_mlx.decode_automata import (
        CacheOpKind,
        RowAutomaton,
        compile_alphabet,
        list_profiles,
    )

    tok = _Tokenizer()
    literal = tok.encode("<card_py>6 * 7</card_py>")
    for name in list_profiles():
        policy = get_profile(name)
        alphabet = compile_alphabet(tok, policy, tools_enabled=True)
        row = RowAutomaton(policy, alphabet, 32768, 0, tok.encode(policy.think_open))
        for token in literal:
            action = row.step(token)
            assert action.cache_op.kind in (CacheOpKind.NONE, CacheOpKind.PUSH)
        assert row.history == literal
        assert row.notify_terminal(tok.eos_token_id).cache_op.kind == CacheOpKind.NONE
    for name in ("qwen35_4b_v5_verify", "inkling_2_mini_exec_py", "qwen35_4b_native_python_tool"):
        with pytest.raises(ValueError, match="Unknown automaton profile"):
            resolve_automaton_profile(name)


def test_serving_tool_calls_only_relaxes_the_tag_mask():
    from runtime_mlx.automaton_common import runtime_alphabet

    tok = _Tokenizer()
    policy = resolve_automaton_profile("auto", model_family="qwen35")
    guarded = runtime_alphabet(tok, policy)
    tool_id = tok.get_vocab()["<tool_call>"]
    assert guarded is runtime_alphabet(tok, policy)
    assert tool_id in guarded.forbidden_in_think_ids
    assert tool_id not in runtime_alphabet(tok, policy, tools_enabled=True).forbidden_in_think_ids


def test_auto_uses_only_the_last_chat_turn():
    from runtime_mlx.automaton_common import RuntimeRowAutomaton, runtime_alphabet

    tok = _Tokenizer()
    policy = get_profile("inkling_2_mini_v5")
    alphabet = runtime_alphabet(tok, policy)
    ids = tok.encode("<|content_thinking|>old<|end_message|><|message_model|><|content_text|>")
    row = RuntimeRowAutomaton(policy, alphabet, 128, 0., ids, thinking=True)
    assert not row.in_think
    assert not row.initial_action().cache_op.force_exit


def test_turbo4_mlx_profile_preserves_rewind_point():
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx import Runtime
    from runtime_mlx.turbo4.engine import Turbo4MLXEngine

    tok = _Tokenizer()
    engine = Turbo4MLXEngine.__new__(Turbo4MLXEngine)
    engine.max_seq = 256
    engine.mtp = None
    engine.base_pos = 0
    engine.S_list = [mx.ones((1, 2, 2))]
    engine.conv_list = [mx.ones((2, 3))]
    engine.K_list = [mx.zeros((1, 0, 2))]
    engine.V_list = [mx.zeros((1, 0, 2))]
    logits = mx.array([[float(i == 65) for i in range(len(tok.pieces))]])

    def advance(n):
        engine.base_pos += n
        engine.S_list[0] = engine.S_list[0] + n
        engine.conv_list[0] = engine.conv_list[0] + n
        for arrays in (engine.K_list, engine.V_list):
            arrays[0] = mx.concatenate((arrays[0], mx.ones((1, n, 2))), axis=1)

    def prefill(inputs, count, need_arg, return_h_lm):
        assert need_arg and return_h_lm and inputs.size == 16
        advance(count)
        return None, logits

    def step(token, return_h_lm):
        assert return_h_lm and token.size == 1
        advance(1)
        return logits, None

    engine.reset_state = lambda: None
    engine._target_prefill_chunk = prefill
    engine._target_t1_step = step
    engine._lm_logits_1d = lambda h: h[0]
    runtime = Runtime(engine, tok, format_name="turbo4-packed-1")
    result = runtime.generate([65, 66], max_tokens=3, automaton_profile="auto", thinking=False)
    assert result.stats["automaton"]["profile"] == "qwen35_4b_v5"
    assert result.token_ids == [65] * 3
    saved = engine.clone_state()
    for _ in range(2):
        advance(2)
        engine.restore_state(saved)
        assert engine.base_pos == 5
        assert engine.K_list[0].shape == engine.V_list[0].shape == (1, 5, 2)
        assert bool(mx.all(engine.S_list[0] == 6)) and bool(mx.all(engine.conv_list[0] == 6))


@pytest.mark.parametrize("chunk", [1, 4])
def test_turbo4_cuda_profile_on_cpu(chunk):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from runtime_cuda import stream_tokens
    from runtime_cuda.turbo4 import Turbo4CUDAEngine

    tok = _Tokenizer()
    engine = Turbo4CUDAEngine.__new__(Turbo4CUDAEngine)
    engine.max_seq = engine.context_limit = 256
    engine.device = torch.device("cpu")
    engine.vocab_size = len(tok.pieces)
    engine.draft_tok_buf = torch.zeros(1, dtype=torch.int32)
    engine.S_all, engine.conv_all = torch.zeros(2, 1, 2, 2), torch.zeros(2, 3)
    engine.mtp_pos_buf = torch.zeros(1, dtype=torch.int32)
    engine.base_pos_buf = torch.zeros_like(engine.mtp_pos_buf)
    engine.t1_anc3 = torch.zeros(1, 3)
    scores = torch.zeros(1, engine.vocab_size)
    scores[0, 65] = 1.

    def advance():
        engine.base_pos_buf.add_(1)
        engine.S_all.add_(1)
        engine.conv_all.add_(1)
        return scores

    engine.dense_graph = SimpleNamespace(replay=advance)
    engine._forward_target_body = lambda *a, **kw: advance()
    engine._prefill_target_chunk = lambda *a, **kw: (None, None, None, scores)
    model = SimpleNamespace(engine="turbo4", target=engine, context_limit=256)
    stats = {}
    result = list(stream_tokens(model, [65, 66], max_tokens=3, automaton_profile="auto",
                                tokenizer=tok, thinking=False, prefill_chunk=chunk, stats_out=stats))
    assert result == [65] * 3
    assert stats["automaton"]["profile"] == "qwen35_4b_v5"
    saved = engine.clone_state()
    advance()
    engine.restore_state(saved)
    assert all(torch.equal(x, y) for x, y in zip(engine.clone_state(), saved, strict=True))


def test_inkling_end_message_is_not_an_end_of_generation_fallback():
    from runtime_mlx.automaton_common import RuntimeRowAutomaton, runtime_alphabet

    tok = _Tokenizer()
    tok.eos_token_id = None
    policy = get_profile("inkling_2_mini_v5")
    alphabet = runtime_alphabet(tok, policy)
    row = RuntimeRowAutomaton(policy, alphabet, 16, 0, tok.encode(policy.think_open))
    assert alphabet.eos_id != alphabet.think_close_id
    tokens, terminal = row.injection(row.initial_action().cache_op, set())
    assert list(tokens) == tok.encode(policy.forced_think_exit_text)
    assert not terminal


def test_torch_disabled_profiles_preserve_stock_tokens_and_stats(tmp_path):
    from runtime_cuda import LoadedModel, stream_tokens

    model = _torch_qwen35()
    tok = _Tokenizer()
    (tmp_path / "config.json").write_text('{"max_position_embeddings": 512}')
    loaded = LoadedModel(model, tmp_path, "local", "lamq_torch", 0, tokenizer=tok)

    def run(**options):
        stats = {}
        tokens = list(stream_tokens(loaded, tok.encode("Hi"), max_tokens=3, stats_out=stats, **options))
        assert "automaton" not in stats
        return tokens

    stock = run()
    loaded.automaton_profile = "auto"
    assert run(automaton_profile="off") == run(automaton_profile="stock") == stock
