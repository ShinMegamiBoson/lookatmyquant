"""Hub metadata should suffice even when no model weights have been cached."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from runtime_cuda import cli as cuda_cli
from runtime_mlx import cli as lamq


@pytest.mark.parametrize("main", [lamq.main, cuda_cli.main])
@pytest.mark.parametrize(("name", "fmt"), [
    ("split.json", "inkling2-split-v2"),
    ("manifest.json", "inkling2-packed-v1"),
    ("manifest.json", "inkling-stacked-mac-v1"),
    ("manifest.json", "inkling2-dspark-4bit-v1"),
    ("manifest.json", "qwen4-drafter-nvfp4r-1"),
    ("ple_ngram_meta.json", "bf16_sharded"),
])
def test_info_only_downloads_metadata(main, name, fmt, tmp_path, monkeypatch, capsys):
    (tmp_path / name).write_text(json.dumps({"format": fmt}))
    if fmt.startswith("inkling"):
        (tmp_path / "config.json").write_text('{"text_config":{"hidden_size":2304}}')
    api = Mock()
    api.model_info.return_value.siblings = [SimpleNamespace(rfilename="expert.bin", size=6_000_000_000)]
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    monkeypatch.setattr("huggingface_hub.HfApi", lambda: api)
    download = Mock(return_value=str(tmp_path))
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    main(["info", "example/pack"])
    info = json.loads(capsys.readouterr().out)
    assert info.get("manifest_format", info["format"]) == fmt
    if fmt.startswith(("inkling2-packed", "inkling2-split", "inkling-stacked")):
        assert info["hidden_size"] == 2304
        assert info["packed_bytes"] == 6_000_000_000
    download.assert_called_once()
    patterns = download.call_args.kwargs["allow_patterns"]
    assert name in patterns and all(pattern.endswith(".json") for pattern in patterns)
