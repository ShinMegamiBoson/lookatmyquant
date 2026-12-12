"""Model-declared Qwen4 companions on the public loading, generation and serving paths."""
from contextlib import contextmanager
import json
from unittest.mock import Mock, patch

import pytest

from runtime_cuda.qwen4.codec import QWEN4_MTP_REPO
from runtime_mlx import cli as lamq
from test_qwen4_mtp_cli import native_pack  # noqa: F401
from test_qwen4_table_cli import split_pack  # noqa: F401


@pytest.fixture
def targets(tmp_path, split_pack, native_pack):
    split, eagle, table = split_pack
    packs = {}
    for kind, original in (("whole", split.parent / "qwen4_whole"), ("split", split)):
        pack = tmp_path / kind
        pack.mkdir()
        for file in original.iterdir():
            if file.name != "manifest.json":
                (pack / file.name).symlink_to(file)
        for pattern in ("tokenizer*", "*.jinja"):
            for file in split.glob(pattern):
                if not (pack / file.name).exists():
                    (pack / file.name).symlink_to(file)
        manifest = json.loads((original / "manifest.json").read_text())
        manifest["mtp_repo"] = "../companion"
        (pack / "manifest.json").write_text(json.dumps(manifest))
        packs[kind] = pack
    (tmp_path / "companion").symlink_to(native_pack, target_is_directory=True)
    return packs, eagle, table


@contextmanager
def opened(device, target, table, **options):
    if device == "mlx":
        pytest.importorskip("mlx.core")
        from runtime_mlx import Runtime

        rt = Runtime.load(target, ple_table=table, **options)
        try:
            yield rt
        finally:
            rt.model.close()
    else:
        from runtime_cuda import open_model

        with open_model(target, ple_table=table, **options) as (model, _):
            yield model


@pytest.mark.parametrize("device", ["cuda", "mlx"])
def test_manifest_selection(device, targets, monkeypatch):
    packs, eagle, table = targets
    monkeypatch.setattr("huggingface_hub.snapshot_download", Mock(side_effect=AssertionError("unexpected Hub access")))
    for kind, options, expected_steps in (
        ("whole", {}, 3), ("split", {}, None),
        ("whole", {"drafter": False}, None), ("whole", {"drafter": "none"}, None),
        ("split", {"drafter": "mtp"}, 3), ("split", {"drafter": "auto"}, 3),
        ("whole", {"drafter": eagle}, 2),
    ):
        with opened(device, packs[kind], table, **options) as runtime:
            assert getattr(runtime.drafter, "default_draft_steps", None) == expected_steps

    path = packs["whole"] / "manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["mtp_repo"]
    path.write_text(json.dumps(manifest))
    with opened(device, packs["whole"], table) as runtime:
        assert runtime.drafter is None


@pytest.mark.parametrize("device", ["cuda", "mlx"])
@pytest.mark.parametrize("cache_state", ["missing", "partial", "complete"])
def test_offline_default(device, cache_state, targets, native_pack, tmp_path, monkeypatch, capsys):
    packs, _, table = targets
    cached = cache_state == "complete"
    partial = tmp_path / "partial"
    partial.mkdir()
    for metadata in ("manifest.json", "layer_00_meta.json"):
        (partial / metadata).symlink_to(native_pack / metadata)
    path = packs["whole"] / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["mtp_repo"] = "example/native-drafter"
    path.write_text(json.dumps(manifest))
    from httpx import ConnectError

    api = Mock()
    api.model_info.side_effect = ConnectError("network disconnected")
    monkeypatch.setattr("huggingface_hub.HfApi", lambda: api)
    def offline(repo_id, **kwargs):
        assert repo_id == manifest["mtp_repo"]
        if kwargs.get("local_files_only"):
            if cached:
                return str(native_pack)
            if cache_state == "partial":
                return str(partial)
            raise FileNotFoundError("no locally cached bundle")
        raise ConnectError("network disconnected")
    monkeypatch.setattr("huggingface_hub.snapshot_download", offline)
    with opened(device, packs["whole"], table) as runtime:
        assert (runtime.drafter is not None) == cached
    notice = capsys.readouterr().err
    assert (manifest["mtp_repo"] in notice) == (not cached)
    if not cached:
        assert "target alone" in notice
        with pytest.raises(OSError), opened(device, packs["whole"], table, drafter="mtp"):
            pass


@pytest.mark.parametrize("device", ["cuda", "mlx"])
def test_invalid_local_companion_is_reported(device, targets, tmp_path):
    packs, _, table = targets
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "manifest.json").write_text(json.dumps({"format": "unknown"}))
    path = packs["whole"] / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["mtp_repo"] = str(broken)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="drafter format"), opened(device, packs["whole"], table):
        pass


def test_missing_manifest_repo_uses_public_alias(split_pack, native_pack, monkeypatch):
    from runtime_cuda import open_model

    split, _, table = split_pack
    import runtime_cuda
    resolve = runtime_cuda.resolve_path
    sources = []
    def resolve_source(source, **options):
        if options.get("drafter"):
            sources.append(source)
            return native_pack
        return resolve(source, **options)
    monkeypatch.setattr(runtime_cuda, "resolve_path", resolve_source)
    with open_model(split, drafter="auto", ple_table=table) as (model, _):
        assert model.drafter.needs_wide_hidden
    assert sources == [QWEN4_MTP_REPO]


def test_offline_cached_target_by_repo_id(targets, monkeypatch, capsys):
    from runtime_cuda import open_model, stream_tokens

    packs, _, table = targets
    target_repo = "example/cached-target"
    manifest_path = packs["whole"] / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["mtp_repo"] = "example/missing-companion"
    manifest_path.write_text(json.dumps(manifest))
    api = Mock()
    api.model_info.side_effect = ConnectionError("disconnected")
    monkeypatch.setattr("huggingface_hub.HfApi", lambda: api)
    def cached(repo_id, *, local_files_only, revision):
        assert local_files_only and revision is None
        if repo_id == target_repo:
            return str(packs["whole"])
        raise FileNotFoundError("missing")
    monkeypatch.setattr("huggingface_hub.snapshot_download", cached)
    with open_model(target_repo, ple_table=table) as (model, _):
        assert model.drafter is None
        assert len(list(stream_tokens(model, [42], max_tokens=4))) == 4
    assert manifest["mtp_repo"] in capsys.readouterr().err


def test_serial_stream_accepts_zero_width_with_loaded_default(targets):
    from runtime_cuda import stream_tokens

    packs, _, table = targets
    with opened("cuda", packs["whole"], table) as model:
        assert model.drafter.needs_wide_hidden
        with patch.object(model.drafter, "step", side_effect=AssertionError("disabled drafter ran")):
            args = dict(drafter=None, max_tokens=8, eos_ids={-1})
            expected = list(stream_tokens(model, [42], **args))
            assert list(stream_tokens(model, [42], draft_block_size=0, **args)) == expected


@pytest.mark.parametrize("device", ["cuda", "mlx"])
def test_cli_default_sampled_generation_and_opt_out(device, targets, monkeypatch, capsys):
    packs, _, table = targets
    if device == "mlx":
        pytest.importorskip("mlx.core")
        from runtime_mlx import qwen4
        name = "stream_qwen4"
    else:
        from runtime_cuda import qwen4
        name = "stream_qwen4_cuda"
    stream = getattr(qwen4, name)
    calls = []
    def observe(*args, **kwargs):
        calls.append((kwargs["drafter"] is not None, kwargs["temp"], kwargs["top_p"], kwargs["top_k"], kwargs["seed"]))
        yield from stream(*args, **kwargs)
    monkeypatch.setattr(qwen4, name, observe)
    base = ["generate", str(packs["whole"]), "--device", device, "--ple-table", str(table), "--raw", "-p", "42",
            "--temp", "1", "--top-p", "0.95", "--top-k", "20", "--seed", "558", "--max-tokens", "8", "--json"]
    def generate(extra):
        assert lamq.main([*base, *extra]) == 0
        return json.loads(capsys.readouterr().out)["text"]
    assert generate(["--draft-steps", "3"]) == generate([])
    generate(["--no-mtp"])
    assert calls == [(True, 1, 0.95, 20, 558)] * 2 + [(False, 1, 0.95, 20, 558)]


@pytest.mark.parametrize("device", ["cuda", "mlx"])
def test_server_samples_with_implicit_companion(device, targets, monkeypatch):
    from contextlib import closing

    if device == "mlx":
        pytest.importorskip("mlx.core")
        from runtime_mlx.server import Engine
        from runtime_mlx.qwen4 import model as backend
    else:
        from runtime_cuda.server import Engine
        from runtime_cuda.qwen4 import model as backend
    packs, _, table = targets
    args = lamq.build_parser().parse_args(["serve", str(packs["whole"]), "--device", device, "--context", "24",
                                           "--ple-table", str(table), "--no-warmup", "--temp", "1",
                                           "--top-p", "0.95", "--top-k", "20"])
    verify = Mock(wraps=backend._verify_sampled)
    monkeypatch.setattr(backend, "_verify_sampled", verify)
    with closing(Engine(args)) as engine:
        assert engine.drafter.needs_wide_hidden
        request = {"messages": [{"role": "user", "content": "42"}], "max_tokens": 8, "seed": 558}
        job = engine.prepare(request)
        assert (job["top_p"], job["top_k"], job["seed"]) == (0.95, 20, 558)
        def generate():
            events = []
            usage, finish = engine.run(job, lambda *event: events.append(event), lambda: False)
            return events, usage["completion_tokens"], finish
        assert generate() == generate()
        assert verify.call_count >= 2
