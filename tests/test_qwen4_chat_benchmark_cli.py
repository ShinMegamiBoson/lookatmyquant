"""Multi-turn CUDA chat and raw-token MLX benchmarks through the public CLIs."""
from contextlib import contextmanager
import json

import pytest

import runtime_cuda
from runtime_cuda import cli as cuda_cli
from runtime_mlx import cli as lamq
from test_qwen4_table_cli import split_pack


@pytest.mark.parametrize("entry,device", [(lamq.main, ["--device", "cuda"]), (cuda_cli.main, [])])
def test_cuda_chat_keeps_model_and_history(entry, device, split_pack, monkeypatch, capsys):
    from tokenizers.pre_tokenizers import Whitespace

    model_dir, _, table = split_pack
    opened, turns = [], []
    real_open, real_stream = runtime_cuda.open_model, runtime_cuda.stream_tokens

    @contextmanager
    def observe_open(*args, **kwargs):
        with real_open(*args, **kwargs) as (model, tokenizer):
            assert model.target.active_router_mode == "stock" and model.target.ple_reader.dir == table
            tokenizer.backend_tokenizer.pre_tokenizer = Whitespace()
            tokenizer.chat_template = "{% for m in messages %}{{ m.content }} {% endfor %}"
            opened.append((model, tokenizer))
            yield model, tokenizer

    def observe_tokens(model, ids, **kwargs):
        assert model is opened[0][0]
        tokens = []
        turns.append((ids, tokens))
        for token in real_stream(model, ids, **kwargs):
            tokens.append(token)
            yield token

    monkeypatch.setattr(runtime_cuda, "open_model", observe_open)
    monkeypatch.setattr(runtime_cuda, "stream_tokens", observe_tokens)
    replies = iter(["42", "77", "/reset", "9", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(replies))
    assert entry(["chat", str(model_dir), *device, "--system", "3", "--max-tokens", "1", "--stats",
                  "--router-mode", "stock", "--ple-table", str(table)]) == 0
    assert len(opened) == 1
    model, tokenizer = opened[0]
    assert model.target is None
    assert turns[0][0] == [3, 42] and len(turns[0][1]) == 1
    reply = tokenizer.decode(turns[0][1], skip_special_tokens=True)
    assert reply and turns[1][0] == tokenizer.encode(f"3 42 {reply} 77", add_special_tokens=False)
    assert turns[2][0] == [3, 9]
    assert capsys.readouterr().err.count("gen=1 tok") == 3


@pytest.mark.parametrize("prompt_args", [["--prompt", "42"], ["--tokens", "42"]])
def test_mlx_benchmark_streams_exact_ids_and_timings(split_pack, prompt_args, tmp_path, monkeypatch, capsys):
    pytest.importorskip("mlx.core")
    from runtime_mlx import qwen4

    model_dir, _, table = split_pack
    streamed_ids = []
    real_stream = qwen4.stream_qwen4

    def observe(model, ids, **kwargs):
        assert model.active_router_mode == "stock" and model.ple_reader.dir == table
        assert ids == [42] and kwargs["prefill_chunk"] == 2
        for chunk in real_stream(model, ids, **kwargs):
            streamed_ids.extend(chunk)
            yield chunk

    monkeypatch.setattr(qwen4, "stream_qwen4", observe)
    output = tmp_path / "result.json"
    assert lamq.main(["benchmark", str(model_dir), *prompt_args, "--device", "mlx", "--router-mode", "stock",
                      "--ple-table", str(table), "--max-tokens", "3", "--prefill-chunk", "2",
                      "--json", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report == json.loads(capsys.readouterr().out)
    assert report["engine"] == "mlx" and report["prompt_tokens"] == [42]
    assert report["generated_tokens"] == streamed_ids and len(streamed_ids) == 3
    assert report["text"] == " ".join(map(str, streamed_ids))
    for metric in ("load_seconds", "prefill_seconds", "time_to_first_token_seconds", "decode_tokens_per_second"):
        assert report[metric] > 0


def test_mlx_benchmark_reports_generated_stop_token(split_pack, tmp_path, capsys):
    pytest.importorskip("mlx.core")
    model_dir, _, table = split_pack
    for file in model_dir.iterdir():
        if file.name != "generation_config.json":
            (tmp_path / file.name).symlink_to(file)
    # Every possible first token ends this run, regardless of hardware.
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": list(range(256))}))
    assert lamq.main(["benchmark", str(tmp_path), "--device", "mlx", "--tokens", "42",
                      "--ple-table", str(table), "--max-tokens", "8"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report["generated_tokens"]) == 1
    assert report["time_to_first_token_seconds"] > 0 and report["decode_tokens_per_second"] is None


@pytest.mark.parametrize("command,flags", [
    (["chat", "model", "--device", "cuda"], ["--mode", "linear"]),
    (["chat", "model", "--device", "cuda"], ["--max-thinking-tokens", "8"]),
    (["benchmark", "model", "--device", "mlx", "--tokens", "42"], ["--check-telemetry"]),
    (["benchmark", "model", "--device", "mlx", "--tokens", "42"], ["--engine", "triton"]),
    (["benchmark", "model", "--device", "mlx", "--tokens", "42"], ["--revision", "main"]),
    (["benchmark", "model", "--device", "mlx", "--tokens", "42"], ["--seed", str(1 << 64)]),
    (["benchmark", "model", "--device", "mlx", "--tokens", "42"], ["--draft-block-size", "0"]),
])
def test_rejects_unsupported_options(command, flags, capsys):
    with pytest.raises(SystemExit) as exc:
        lamq.main([*command, *flags])
    assert exc.value.code == 2 and flags[0] in capsys.readouterr().err
