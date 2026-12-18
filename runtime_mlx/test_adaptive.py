"""Buffered generation tests. No downloads or pretrained weights."""

import json
import weakref
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import runtime_cuda
from runtime_mlx import Chunk, Runtime, adaptive, cli
from runtime_mlx.adaptive import COMPACT_MODE, generate_adaptive


@pytest.fixture
def pack(tmp_path, monkeypatch):
    (tmp_path / "artifact.json").write_text("{}")
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {
        "model_type": "qwen3_5_text", "num_hidden_layers": 4, "num_key_value_heads": 2,
        "head_dim": 8, "full_attention_interval": 2, "max_position_embeddings": 2048,
    }}))
    monkeypatch.delenv("LAMQ_Q35_KV", raising=False)
    monkeypatch.setattr(adaptive, "_available_bytes", lambda device: 8 << 30)
    return tmp_path


class Tokenizer:
    chat_template = "template"
    eos_token_id = 95

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **options):
        self.calls.append((messages, options))
        return [2, 21, 23, 21, 95, 6]

    def encode(self, text, **options):
        self.calls.append((text, options))
        return [5, 7, 8]

    def decode(self, ids, **kwargs):
        return " ".join(map(str, ids))


@pytest.fixture
def mlx(pack, monkeypatch):
    fixture = SimpleNamespace(path=pack, tokenizer=Tokenizer(), streams=[], loads=[], closed=[],
                              answers=[("discarded", [7, 9], "length"), ("selected", [8], "stop")])
    fixture.models = []

    class Model:
        def close(self):
            fixture.closed.append("model")

    def load(path, **kwargs):
        assert path == pack
        if fixture.models:
            assert fixture.models[0]() is None, "first weights still resident"
        fixture.loads.append(kwargs)
        model = Model()
        model.cycle = model
        fixture.models.append(weakref.ref(model))
        return Runtime(model, fixture.tokenizer)

    def stream(self, ids, **kwargs):
        fixture.streams.append((ids.copy(), kwargs))
        ids.clear()  # Even a consuming backend must not change the next input.
        text, tokens, reason = fixture.answers.pop(0)
        try:
            yield Chunk(text=text, token_ids=tokens)
            if isinstance(reason, Exception):
                raise reason
            yield Chunk(text="", finish_reason=reason, prompt_tokens=6, generation_tokens=len(tokens),
                        stats={"recall_triggered": False})
        finally:
            fixture.closed.append("stream")

    monkeypatch.setattr(Runtime, "load", load)
    monkeypatch.setattr(Runtime, "stream_tokens", stream)
    return fixture


@pytest.mark.parametrize("tokens,stop", [([3], "stop"), ([], "stop"), ([3, 4], "stop"), ([3], "length")])
def test_only_actual_length_limit_can_retry(mlx, tokens, stop):
    mlx.answers[0] = ("unformatted output", tokens, stop)
    result = generate_adaptive(mlx.path, "input", max_tokens=2)
    assert result.text == "unformatted output"
    report = result.stats["retry_full_context"]
    assert report["fallback"] == "not_needed"
    assert len(report["attempts"]) == 1
    assert report["generated_tokens"] == len(tokens) + (stop == "stop")
    assert mlx.closed == ["stream", "model"]
    assert mlx.models[0]() is None


@pytest.mark.parametrize("both_capped", [False, True])
def test_retry_once_exact_template_sampling_and_stats(mlx, both_capped):
    if both_capped:
        mlx.answers[1] = ("selected", [8, 7], "length")
    result = generate_adaptive(mlx.path, "input", max_tokens=2, system="system message",
                               temp=0.6, top_p=0.8, thinking=True, prefill_chunk=7, explicit_query_start=3)
    assert result.text == "selected"
    assert result.token_ids == ([8, 7] if both_capped else [8])
    assert mlx.tokenizer.calls == [
        ([{"role": "system", "content": "system message"}, {"role": "user", "content": "input"}],
         {"tokenize": True, "add_generation_prompt": True, "enable_thinking": True})
    ]
    sampling = {"max_tokens": 2, "temp": 0.6, "top_p": 0.8, "top_k": 0, "seed": None, "thinking": True, "prefill_chunk": 7}
    ids = [2, 21, 23, 21, 95, 6]
    assert mlx.streams == [(ids, dict(sampling, explicit_query_start=3)), (ids, sampling)]
    assert [load.get("global_kv") for load in mlx.loads] == [COMPACT_MODE, None]
    assert mlx.closed == ["stream", "model"] * 2
    report = result.stats["retry_full_context"]
    assert report["reason"] == "generation_limit" and report["fallback"] == "used"
    assert report["generated_tokens"] == 4
    first, second = report["attempts"]
    assert first["finish_reason"] == "length" and first["mode"] == COMPACT_MODE
    assert second["finish_reason"] == ("length" if both_capped else "stop")
    assert second["mode"] == "full"
    assert report["seconds"] >= first["seconds"] + second["seconds"] > 0


@pytest.mark.parametrize("memory", [True, False])
def test_insufficient_capacity_preserves_first(mlx, monkeypatch, memory):
    if memory:
        monkeypatch.setattr(adaptive, "_available_bytes", lambda device: 0)
    result = generate_adaptive(mlx.path, [2] * (4 if memory else 2048), max_tokens=2)
    assert result.text == "discarded"
    report = result.stats["retry_full_context"]
    assert report["fallback"] == "skipped"
    assert ("insufficient memory" if memory else "context limit") in report["detail"]
    assert mlx.closed == ["stream", "model"]


def test_retry_failure_preserves_first_and_counts_partial_work(mlx):
    mlx.answers[1] = ("partial", [1], MemoryError("allocation failed"))
    ids = [2, 4, 7, 5, 3]
    result = generate_adaptive(mlx.path, ids, max_tokens=2, anchor_query_tokens=1)
    assert result.text == "discarded" and result.token_ids == [7, 9]
    assert mlx.streams[0][0] == mlx.streams[1][0] == ids == [2, 4, 7, 5, 3]
    assert mlx.streams[0][1]["explicit_query_end"] == 1
    assert "explicit_query_end" not in mlx.streams[1][1]
    report = result.stats["retry_full_context"]
    assert report["fallback"] == "failed" and "MemoryError" in report["detail"]
    assert report["generated_tokens"] == 3
    assert report["attempts"][1]["finish_reason"] == "error"
    assert mlx.closed == ["stream", "model"] * 2


def test_first_failure_propagates_and_closes(mlx):
    mlx.answers[0] = ("partial", [1], RuntimeError("failure"))
    with pytest.raises(RuntimeError, match="failure"):
        generate_adaptive(mlx.path, "input", max_tokens=2)
    assert mlx.closed == ["stream", "model"]


def test_reload_failure_at_exact_context_limit(mlx, monkeypatch):
    load = Runtime.load

    def fail_full(path, **kwargs):
        if "global_kv" not in kwargs:
            raise RuntimeError("sensitive backend message")
        return load(path, **kwargs)

    monkeypatch.setattr(Runtime, "load", fail_full)
    result = generate_adaptive(mlx.path, [3] * 2047, max_tokens=2)
    assert result.text == "discarded"
    report = result.stats["retry_full_context"]
    assert report["fallback"] == "failed" and report["detail"] == "RuntimeError"
    assert report["attempts"][1]["generated_tokens"] == 0
    assert mlx.closed == ["stream", "model"] and mlx.models[0]() is None


def test_cli_warns_when_memory_prevents_retry(mlx, monkeypatch, capsys):
    monkeypatch.setattr(adaptive, "_available_bytes", lambda device: 0)
    assert cli.main(["generate", str(mlx.path), "--retry-full-context", "--max-tokens", "2", "-p", "input"]) == 0
    out, err = capsys.readouterr()
    assert out == "discarded\n"
    assert "skipped" in err and "insufficient memory" in err


def test_cuda_capacity_respects_process_limit_and_reserved_cache(monkeypatch):
    cuda = pytest.importorskip("torch").cuda
    monkeypatch.setattr(cuda, "mem_get_info", lambda device: (300, 1000))
    monkeypatch.setattr(cuda, "memory_allocated", lambda device: 200)
    monkeypatch.setattr(cuda, "memory_reserved", lambda device: 400)
    monkeypatch.setattr(cuda, "get_per_process_memory_fraction", lambda device: 0.4)
    assert adaptive._available_bytes("cuda:2") == 200
    monkeypatch.setattr(cuda, "get_per_process_memory_fraction", lambda device: 1.0)
    assert adaptive._available_bytes("cuda:2") == 500


@pytest.mark.parametrize("use_json", [True, False])
def test_cli_exposes_only_selected_answer(mlx, capsys, use_json):
    assert cli.main(["generate", str(mlx.path), "--max-tokens", "2", "-p", "input", "--retry-full-context",
                     "--global-kv", COMPACT_MODE, "--seed", "-3", "--top-k", "5", "--stats",
                     *(["--json"] if use_json else [])]) == 0
    assert [(opts["seed"], opts["top_k"]) for _, opts in mlx.streams] == [(-3, 5), (-3, 5)]
    out, err = capsys.readouterr()
    assert "discarded" not in out + err
    if use_json:
        payload = json.loads(out)
        assert payload["text"] == "selected"
        assert payload["retry_full_context"]["fallback"] == "used"
    else:
        assert out == "selected\n"
        assert "fallback=used" in err and "generation_limit" in err and "full=2 tokens" in err


@pytest.mark.parametrize("extra", [
    ["--global-kv", "bounded"], ["--image", "photo"], ["--drafter", "other"], ["--revision", "other"],
    ["--automaton-profile", "auto"], ["--device", "cuda", "--engine", "native"],
])
def test_cli_rejects_incompatible_options(mlx, capsys, extra):
    with pytest.raises(SystemExit) as exc:
        cli.main(["generate", str(mlx.path), "-p", "input", "--retry-full-context", *extra])
    assert exc.value.code == 2 and not mlx.loads
    assert "error:" in capsys.readouterr().err


def test_wrong_format_and_family_rejected_before_loading(mlx):
    (mlx.path / "config.json").write_text('{"model_type":"qwen4"}')
    with pytest.raises(ValueError, match="Qwen3.5 or Gemma 4"):
        generate_adaptive(mlx.path, "input")
    (mlx.path / "artifact.json").unlink()
    (mlx.path / "manifest.json").write_text('{"format":"turbo4-packed-1"}')
    with pytest.raises(ValueError, match="opgraph-packed-1 or lamq"):
        generate_adaptive(mlx.path, "input")
    assert not mlx.loads


def test_cuda_one_load_clean_session_raw_prompt_and_final_stop(pack, monkeypatch, capsys):
    from runtime_cuda.cli import main

    tokenizer, events, streams = Tokenizer(), [], []
    target = SimpleNamespace(device="cuda:2")
    loaded = runtime_cuda.LoadedModel(target, pack, pack, "lamq_torch", 2, global_kv=COMPACT_MODE)

    @contextmanager
    def open_model(path, **kwargs):
        assert kwargs["device"] == "cuda:2" and kwargs["global_kv"] == COMPACT_MODE
        events.append("open")
        try:
            yield loaded, tokenizer
        finally:
            events.append("close")

    def stream(model, ids, stats_out, **options):
        assert model.target is target
        streams.append((ids.copy(), options))
        if model is loaded:
            model.bounded_session = SimpleNamespace(close_query_graphs=lambda: events.append("graphs"))
            ids.clear()
            yield from (13, 14)
        else:
            assert model.global_kv is model.bounded_cfg is model.bounded_session is None
            assert loaded.global_kv == COMPACT_MODE and loaded.bounded_session is None
            yield from (17, 95)
            pytest.fail("read past end token")

    monkeypatch.setattr(runtime_cuda, "open_model", open_model)
    monkeypatch.setattr(runtime_cuda, "stream_tokens", stream)
    assert main(["generate", str(pack), "--device", "cuda:2", "--retry-full-context", "--raw", "-p", "raw",
                 "--json", "--seed", "42", "--temp", "0.7", "--top-k", "5", "--max-tokens", "2"]) == 0
    assert tokenizer.calls == [("raw", {"add_special_tokens": False})]
    assert streams[0] == streams[1]
    assert streams[0][0] == [5, 7, 8]
    assert streams[0][1]["seed"] == 42 and streams[0][1]["top_k"] == 5 and streams[0][1]["temperature"] == 0.7
    assert events == ["open", "graphs", "close"]
    payload = json.loads(capsys.readouterr().out)
    assert payload["text"] == "17" and payload["finish_reason"] == "stop"
    assert payload["retry_full_context"]["generated_tokens"] == 4


@pytest.mark.parametrize("arch", ["qwen", "gemma"])
def test_tiny_mlx_retry_matches_ordinary_generation(pack, monkeypatch, arch):
    pytest.importorskip("mlx.core")
    import numpy as np
    from mlx_lm.tokenizer_utils import TokenizerWrapper

    from runtime_mlx import fast_q35, model
    from runtime_mlx.test_bounded_recall import Tokenizer as TinyTokenizer
    from runtime_mlx.test_bounded_recall import tiny

    class TestTokenizer(TinyTokenizer, Tokenizer):
        chat_template = None
        eos_token_id = 100  # Outside the tiny vocabulary to force a length stop.

        def get_vocab(self):
            return {}

    length = 9000 if arch == "gemma" else 1200

    def load(path, **kwargs):
        return tiny(arch, trained=length + 2), TokenizerWrapper(TestTokenizer())

    if arch == "gemma":
        (pack / "artifact.json").rename(pack / "lamq.json")
        (pack / "config.json").write_text(json.dumps(vars(tiny(arch, trained=length + 2).args)))
    monkeypatch.setattr(model if arch == "gemma" else fast_q35, "load", load)
    ids = np.random.default_rng(12).integers(8, 90, size=length).tolist()
    result = generate_adaptive(pack, ids, explicit_query_start=length - 8, max_tokens=2)
    report = result.stats["retry_full_context"]
    assert report["fallback"] == "used", report
    assert report["attempts"][0]["recall_triggered"]
    if arch == "gemma":
        assert 0 < report["attempts"][0]["recall_tokens"] < length - 8
    reference = Runtime.load(pack).generate(ids, max_tokens=2, prefill_chunk=512)
    assert result.token_ids == reference.token_ids


@pytest.mark.parametrize("arch", ["qwen", "gemma"])
def test_tiny_torch_retry_matches_ordinary_generation(pack, monkeypatch, arch):
    """Exercise both Torch cache paths on CPU. Only the device check and loader are simulated."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import numpy as np

    from runtime_cuda.tests.test_bounded_recall import tiny

    target = tiny(arch, trained=2048)
    target.config.eos_token_id = 100
    target.config.save_pretrained(pack)
    tokenizer = Tokenizer()
    tokenizer.eos_token_id = 100
    handle = runtime_cuda.LoadedModel(target, pack, pack, "lamq_torch", 0, tokenizer=tokenizer)
    monkeypatch.setattr(runtime_cuda.LoadedModel, "device", property(lambda self: "cuda:0"))

    @contextmanager
    def open_model(path, global_kv, **options):
        handle.global_kv = global_kv
        yield handle, tokenizer

    monkeypatch.setattr(runtime_cuda, "open_model", open_model)
    ids = np.random.default_rng(12).integers(8, 90, size=1200).tolist()
    result = generate_adaptive(pack, ids, device="cuda", explicit_query_start=1192, max_tokens=2)
    report = result.stats["retry_full_context"]
    assert report["fallback"] == "used", report
    assert report["attempts"][0]["recall_triggered"]
    assert handle.bounded_session is None
    handle.global_kv = None
    assert result.token_ids == list(runtime_cuda.stream_tokens(handle, ids, max_tokens=2, prefill_chunk=512))
