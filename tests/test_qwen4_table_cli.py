"""Public Qwen4 fact-table selection and metadata-only inspection."""

import json
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from safetensors.numpy import save_file

from runtime_cuda import cli as cuda_cli
from runtime_cuda import server as cuda_server
from runtime_cuda.qwen4.codec import QWEN4_FULL_TABLE_REPO
from runtime_mlx import cli as lamq
from runtime_mlx import server as mlx_server


def write_json(path, data):
    path.write_text(json.dumps(data))


# Exercise the parsers users actually enter and follow the option to the backend.
COMMANDS = [
    (lamq.main, ["generate", "-p", "hi"], "mlx"),
    (lamq.main, ["generate", "-p", "hi", "--device", "cuda"], "cuda"),
    (lamq.main, ["chat"], "mlx"),
    (lamq.main, ["chat", "--device", "cuda"], "cuda"),
    (lamq.main, ["serve"], "mlx-server"),
    (lamq.main, ["serve", "--device", "cuda"], "cuda-server"),
    (lamq.main, ["benchmark", "--prompt", "hi"], "cuda"),
    (lamq.main, ["benchmark", "--prompt", "hi", "--device", "mlx"], "mlx"),
    (cuda_cli.main, ["generate", "-p", "hi"], "cuda"),
    (cuda_cli.main, ["chat"], "cuda"),
    (cuda_cli.main, ["benchmark", "--prompt", "hi"], "cuda"),
    (cuda_cli.main, ["benchmark", "--prompt", "hi", "--device", "mlx"], "mlx"),
    (cuda_cli.main, ["serve"], "cuda-server"),
    (mlx_server.main, [], "mlx-server"),
    (cuda_server.main, [], "cuda-server"),
]


@pytest.mark.parametrize("main,command,backend", COMMANDS)
def test_conflicting_flags_are_a_parser_error(main, command, backend, capsys):
    for flags in (["--full-table", "--ple-table", "another/table"],
                  ["--ple-table", "another/table", "--full-table"]):
        with pytest.raises(SystemExit) as exc:
            main([*command, "model", *flags])
        assert exc.value.code == 2
        message = capsys.readouterr().err
        assert "--ple-table" in message and "--full-table" in message
        assert "not allowed" in message


@pytest.mark.parametrize("main,command,backend", COMMANDS)
@pytest.mark.parametrize("flag,expected", [
    (["--ple-table", "some/table"], "some/table"),
    (["--full-table"], QWEN4_FULL_TABLE_REPO),
])
def test_command_forwards_options_to_backend(main, command, backend, flag, expected, tmp_path, monkeypatch, capsys):
    write_json(tmp_path / "manifest.json", {"format": "qwen4-packed-1-split"})
    if backend == "mlx-server" or (backend == "mlx" and "benchmark" in command):
        pytest.importorskip("mlx.core")
    target = {
        "mlx": "runtime_mlx.Runtime.load", "mlx-server": "runtime_mlx.Runtime.load",
        "cuda": "runtime_cuda.open_model", "cuda-server": "runtime_cuda.server.open_model",
    }[backend]
    load = Mock(side_effect=ValueError("Unknown router mode 'missing'; available: stock, fast"))
    monkeypatch.setattr(target, load)
    try:
        code = main([*command, str(tmp_path), "--router-mode", "missing", "--ple-ram-mb", "8", *flag])
    except SystemExit as exc:
        code = exc.code
    assert code == 2
    assert "Unknown router mode 'missing'; available: stock, fast" in capsys.readouterr().err
    load.assert_called_once()
    kw = load.call_args.kwargs
    assert (kw["ple_table"], kw["router_mode"], kw["ple_ram_mb"]) == (expected, "missing", 8.0)


def info(main, path, capsys):
    assert main(["info", str(path)]) == 0
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("main", [lamq.main, cuda_cli.main])
def test_local_info_table_selection_and_sizes(main, tmp_path, capsys, monkeypatch):
    def no_download(*args, **kwargs):
        pytest.fail("Inspecting a local pack must never fetch its declared fact table")

    monkeypatch.setattr("huggingface_hub.snapshot_download", no_download)
    write_json(tmp_path / "manifest.json", {
        "format": "qwen4-packed-1", "gpu_weight_bytes": 6_000_000_000, "ple_gb": 6.88,
        "ple_table_repo": "external/full-table",
    })
    write_json(tmp_path / "ple_ngram_meta.json", {"format": "v2"})
    got = info(main, tmp_path, capsys)
    assert got["format"] == "qwen4-packed-1" and got["ram_weights_gb"] == 6
    assert got["ple_table_mode"] == "full 16-bit BF16 (external)"
    assert got["ple_table_repo"] == "external/full-table" and got["ple_gb"] is None
    (tmp_path / "ple_ngram.bin").write_bytes(b"data")
    got = info(main, tmp_path, capsys)
    assert got["ple_table_mode"] == "compact compressed (local)" and got["ple_gb"] == 6.88

    (tmp_path / "ple_ngram.bin").unlink()
    write_json(tmp_path / "ple_ngram_meta.json", {"format": "bf16_sharded", "shards": ["part.bin"]})
    (tmp_path / "part.bin").write_bytes(b"\x00" * 256)
    got = info(main, tmp_path, capsys)
    assert got["ple_table_mode"] == "full 16-bit BF16 (local)" and got["ple_gb"] == 256 / 1e9


@pytest.mark.parametrize("main", [lamq.main, cuda_cli.main])
@pytest.mark.parametrize("with_manifest", [False, True])
def test_split_info_checks_steering_header(main, with_manifest, tmp_path, capsys):
    if with_manifest:
        write_json(tmp_path / "manifest.json", {"format": "qwen4-packed-1-split", "router_modes": ["stock"]})
    steering = tmp_path / "steering.safetensors"
    save_file({f"split.routers.{m}.layer_00": np.ones(2, np.float32) for m in ("fast", "stock", "balanced")}, steering)
    (tmp_path / "layer_00_cold.bin").write_bytes(b"cold")
    (tmp_path / "layer_00_packed.safetensors").write_bytes(b"hot")
    (tmp_path / "embed_packed.safetensors").write_bytes(b"streamed embedding")
    got = info(main, tmp_path, capsys)
    assert got["format"] == "qwen4-packed-1-split"
    assert got["ram_weights_gb"] == (steering.stat().st_size + 3) / 1e9
    assert got["cold_experts_gb"] == 4 / 1e9
    assert sorted(got["router_modes"]) == ["balanced", "fast", "stock"]
    assert got["ple_table_mode"] == "none"


@pytest.mark.parametrize("main", [lamq.main, cuda_cli.main])
def test_hub_info_reads_only_model_metadata(main, tmp_path, capsys, monkeypatch):
    write_json(tmp_path / "manifest.json", {"format": "qwen4-packed-1-split", "ple_table_repo": "external/table"})
    files = {"steering.safetensors": 2_000, "layer_00_cold.bin": 8_000_000_000}
    api = Mock()
    api.model_info.return_value.siblings = [SimpleNamespace(rfilename=k, size=v) for k, v in files.items()]
    api.parse_safetensors_file_metadata.return_value.tensors = {"split.routers.balanced.layer_00": object()}
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    monkeypatch.setattr("huggingface_hub.HfApi", lambda: api)
    download = Mock(return_value=str(tmp_path))
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    got = info(main, "example/model", capsys)
    download.assert_called_once()
    kw = download.call_args.kwargs
    assert kw["repo_id"] == "example/model"
    assert set(kw["allow_patterns"]) == {"manifest.json", "config.json", "split.json", "ple_ngram_meta.json"}
    api.parse_safetensors_file_metadata.assert_called_once_with("example/model", "steering.safetensors", revision=tmp_path.name)
    assert got["cold_experts_gb"] == 8 and got["router_modes"] == ["balanced"]
    assert got["ple_table_repo"] == "external/table" and got["ple_table_mode"] == "full 16-bit BF16 (external)"


@pytest.fixture(scope="module")
def split_pack(tmp_path_factory):
    torch = pytest.importorskip("torch")
    from test_qwen4_runtime import _make_mini_qwen4_fixture
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    root = tmp_path_factory.mktemp("public-qwen4")
    nthreads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _, split, drafter = _make_mini_qwen4_fixture(root)
        tokenizer = Tokenizer(models.WordLevel({str(i): i for i in range(256)}, unk_token="0"))
        hf_tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="0", eos_token="248")
        hf_tokenizer.chat_template = "{{ messages[-1]['content'] }}"
        hf_tokenizer.save_pretrained(split)
        table = root / "external"
        table.mkdir()
        (table / "rows.bin").write_bytes(bytes(512 * 32 * 2))
        write_json(table / "ple_ngram_meta.json", {
            "format": "bf16_sharded", "dtype": "bfloat16", "num_rows": 512, "dim": 32,
            "rows_per_shard": 512, "shards": ["rows.bin"], "total_bytes": 512 * 32 * 2,
        })
        yield split, drafter, table
    finally:
        torch.set_num_threads(nthreads)


def test_open_model_selects_external_table(split_pack):
    from runtime_cuda import open_model

    split, _, table = split_pack
    with open_model(split, ple_table=table, router_mode="stock") as (opened, tokenizer):
        assert opened.target.ple_reader.dir == table
        assert opened.target.active_router_mode == "stock"


def test_cuda_package_loader_accepts_table_path(split_pack):
    from runtime_cuda.qwen4 import load_qwen4_cuda

    split, _, table = split_pack
    model, _ = load_qwen4_cuda(split, device="cpu", ple_table=table)
    try:
        assert model.ple_reader.dir == table
    finally:
        model.close()


@pytest.mark.parametrize("entry", ["load", "runtime", "runtime-with-drafter"])
def test_mlx_public_load_selects_external_table(entry, split_pack):
    pytest.importorskip("mlx.core")
    from runtime_mlx import Runtime, load

    split, drafter, table = split_pack
    if entry == "load":
        model, _ = load(split, ple_table=table, router_mode="stock")
    else:
        rt = Runtime.load(split, drafter=drafter if entry == "runtime-with-drafter" else None,
                          ple_table=table, router_mode="stock")
        model = rt.model
    try:
        assert model.ple_reader.dir == table
        assert model.active_router_mode == "stock"
    finally:
        model.close()


@pytest.mark.parametrize("device", ["cuda", "mlx"])
def test_generate_full_table_and_unknown_router(device, split_pack, monkeypatch, capsys):
    if device == "mlx":
        pytest.importorskip("mlx.core")
    split, _, table = split_pack
    download = Mock(return_value=str(table))
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    args = ["generate", str(split), "-p", "42", "--raw", "--max-tokens", "1", "--json", "--device", device]
    assert lamq.main([*args, "--full-table", "--router-mode", "stock"]) == 0
    assert json.loads(capsys.readouterr().out)["generation_tokens"] == 1
    download.assert_called_once_with(QWEN4_FULL_TABLE_REPO)
    download.reset_mock()
    try:
        code = lamq.main([*args, "--router-mode", "typo", "--full-table"])
    except SystemExit as exc:
        code = exc.code
    assert code == 2
    message = capsys.readouterr().err
    assert "typo" in message and "stock" in message and "sweetspot" in message
    download.assert_not_called()
    download.side_effect = OSError("offline")
    with pytest.raises(SystemExit) as missing_table:
        lamq.main([*args, "--full-table"])
    assert missing_table.value.code == 2
    error = capsys.readouterr().err
    assert QWEN4_FULL_TABLE_REPO in error and "local cache" in error and "Traceback" not in error


@pytest.mark.parametrize("main", [cuda_server.main, mlx_server.main])
def test_standalone_server_generates_with_selected_table(main, split_pack, monkeypatch):
    if main is mlx_server.main:
        pytest.importorskip("mlx.core")
    split, _, table = split_pack
    download = Mock(return_value=str(table))
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    monkeypatch.delenv("LAMQ_API_KEY", raising=False)

    def complete(port):
        client = HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            body = {"messages": [{"role": "user", "content": "42"}], "max_tokens": 1}
            client.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            response = client.getresponse()
            result = json.loads(response.read())
            assert response.status == 200, result
            assert result["usage"]["completion_tokens"] == 1
        finally:
            client.close()

    def serve_one(server):
        server.timeout = 10
        with ThreadPoolExecutor(max_workers=1) as clients:
            request = clients.submit(complete, server.server_port)
            server.handle_request()
            request.result(timeout=10)

    monkeypatch.setattr(mlx_server.BoundedHTTPServer, "serve_forever", serve_one)
    assert main([str(split), "--full-table", "--router-mode", "stock", "--context", "16",
                 "--port", "0", "--no-warmup"]) == 0
    download.assert_called_once_with(QWEN4_FULL_TABLE_REPO)
