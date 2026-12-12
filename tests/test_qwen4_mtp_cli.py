"""Exercise both public entry points with a locally served native MTP fixture."""
import json
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatch
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from runtime_cuda import cli as cuda_cli
from runtime_cuda.qwen4.codec import QWEN4_MTP_REPO
from runtime_mlx import cli as lamq
from runtime_mlx import server
from test_qwen4_table_cli import split_pack  # noqa: F401
from test_qwen4_vision import companion, picture, text_pack  # noqa: F401


@pytest.fixture(scope="module")
def native_pack(tmp_path_factory):
    root = tmp_path_factory.mktemp("public-mtp")
    with ZipFile(Path(__file__).parent / "fixtures" / "qwen4_mtp" / "rtr3.zip") as bundle:
        bundle.extractall(root)
    return root / "rtr3"


@pytest.fixture
def hub_bundle(native_pack, monkeypatch):
    """Replace remote transport only. Parse and run the actual downloaded bundle."""
    files = [p.name for p in native_pack.iterdir()]
    listing = [SimpleNamespace(rfilename=name, lfs=None) for name in files]
    monkeypatch.setattr("huggingface_hub.HfApi.model_info",
                        lambda *a, **kw: SimpleNamespace(sha="test-revision", siblings=listing))
    requested = []

    def download(repo_id, *, allow_patterns=None, **_kw):
        assert repo_id == QWEN4_MTP_REPO
        if allow_patterns is not None:
            assert all(any(fnmatch(name, p) for p in allow_patterns) for name in files)
        requested.append(repo_id)
        return str(native_pack)

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    return requested


@pytest.mark.parametrize("entry", [lamq.main, cuda_cli.main])
def test_mtp_info(entry, native_pack, capsys):
    manifest = json.loads((native_pack / "manifest.json").read_text())
    assert entry(["info", str(native_pack)]) == 0
    info = json.loads(capsys.readouterr().out)
    for key in ("format", "base_model", "mtp_revision", "tier", "sha256", "weight_bytes", "serialized_bytes"):
        assert info[key] == manifest[key]


@pytest.mark.parametrize("command", ["generate", "serve", "benchmark"])
def test_mtp_alias_and_width_parser(command):
    parser = lamq.build_parser()
    extra = ["--tokens", "42"] if command == "benchmark" else []
    for choice, expected in ((["--mtp"], "mtp"), (["--drafter", "mtp"], "mtp"),
                             (["--drafter", "auto"], "auto"), (["--drafter", QWEN4_MTP_REPO], QWEN4_MTP_REPO)):
        base = [command, "model", *extra, *choice]
        assert parser.parse_args(base).drafter == expected
        assert parser.parse_args(base).draft_block_size is None
        for flag in ("--draft-block-size", "--draft-steps"):
            assert parser.parse_args([*base, flag, "1"]).draft_block_size == 1
    with pytest.raises(SystemExit):
        parser.parse_args([command, "model", *extra, "--mtp", "--drafter", "another/bundle"])
    assert parser.parse_args([command, "model", *extra, "--no-mtp"]).drafter is False
    with pytest.raises(SystemExit):
        parser.parse_args([command, "model", *extra, "--mtp", "--no-mtp"])


@pytest.mark.parametrize("device", ["cuda", "mlx"])
def test_public_drafter_dispatch(device, split_pack, native_pack):
    target, eagle, table = split_pack
    for directory, wide, steps in ((eagle, False, 2), (native_pack, True, 3)):
        if device == "mlx":
            pytest.importorskip("mlx.core")
            from runtime_mlx import Runtime

            rt = Runtime.load(target, drafter=directory, ple_table=table)
            try:
                assert (rt.drafter.needs_wide_hidden, rt.drafter.default_draft_steps) == (wide, steps)
            finally:
                rt.model.close()
        else:
            from runtime_cuda import open_model, stream_tokens

            with open_model(target, drafter=directory, ple_table=table) as (model, _):
                assert (model.drafter.needs_wide_hidden, model.drafter.default_draft_steps) == (wide, steps)
                plain = list(stream_tokens(model, [42], max_tokens=8, drafter=None))
                assert list(stream_tokens(model, [42], max_tokens=8)) == plain


@pytest.mark.parametrize("device", ["cuda", "mlx"])
def test_generate_and_serve_mtp(device, split_pack, hub_bundle, monkeypatch, capsys):
    target, _, table = split_pack
    if device == "mlx":
        pytest.importorskip("mlx.core")
        from runtime_mlx import qwen4
        stream_name = "stream_qwen4"
        entry = lamq.main
    else:
        from runtime_cuda import qwen4
        stream_name = "stream_qwen4_cuda"
        entry = cuda_cli.main

    calls = []
    stream = getattr(qwen4, stream_name)

    def observe(*args, **kwargs):
        drafter = kwargs.get("drafter")
        if drafter is not None:
            calls.append((drafter.needs_wide_hidden, kwargs["draft_steps"]))
        yield from stream(*args, **kwargs)

    monkeypatch.setattr(qwen4, stream_name, observe)
    options = [str(target), "--device", device, "--ple-table", str(table)]
    generate = ["generate", *options, "--raw", "-p", "42", "--json", "--max-tokens", "8"]
    assert entry(generate) == 0
    expected = json.loads(capsys.readouterr().out)
    assert entry([*generate, "--drafter", "mtp", "--draft-steps", "1"]) == 0
    actual = json.loads(capsys.readouterr().out)
    assert actual["text"] == expected["text"] and actual["generation_tokens"] == expected["generation_tokens"]

    def complete(port):
        connection = HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            request = {"messages": [{"role": "user", "content": "42"}], "max_tokens": 8}
            connection.request("POST", "/v1/chat/completions", json.dumps(request), {"Content-Type": "application/json"})
            reply = connection.getresponse()
            body = json.load(reply)
            assert reply.status == 200, body
            assert body["usage"]["completion_tokens"] == expected["generation_tokens"]
        finally:
            connection.close()

    def serve_one(http_server):
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(complete, http_server.server_port)
            http_server.handle_request()
            future.result(timeout=30)

    monkeypatch.delenv("LAMQ_API_KEY", raising=False)
    monkeypatch.setattr(server.BoundedHTTPServer, "serve_forever", serve_one)
    assert entry(["serve", *options, "--mtp", "--draft-block-size", "5", "--port", "0",
                  "--context", "24", "--no-warmup"]) == 0
    assert calls == [(True, 1), (True, 5)]
    assert hub_bundle == [QWEN4_MTP_REPO, QWEN4_MTP_REPO]


@pytest.mark.parametrize("device", ["cuda", "mlx"])
def test_native_mtp_after_vision_projector(device, text_pack, companion, native_pack, tmp_path, capsys):
    if device == "mlx":
        pytest.importorskip("mlx.core")
    image = tmp_path / "image.png"
    picture(16, 24).save(image)
    args = ["generate", str(text_pack), "--device", device, "--image", str(image), "--vision", str(companion),
            "--vision-mode", "stream", "--raw", "-p", "41", "--prefill-chunk", "2", "--max-tokens", "10", "--json"]
    assert lamq.main(args) == 0
    expected = json.loads(capsys.readouterr().out)
    assert lamq.main([*args, "--drafter", str(native_pack), "--draft-steps", "4"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["vision_stats"]["visual_tokens"] == 6
    assert result["text"] == expected["text"] and result["generation_tokens"] == expected["generation_tokens"]
