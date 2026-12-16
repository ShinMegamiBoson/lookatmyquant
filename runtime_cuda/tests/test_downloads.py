from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from runtime_cuda.downloads import (
    DRAFTER_REVISION, DRAFTER_WEIGHTS, HF_PREFIX, MODEL_REVISIONS, resolve_path, resolve_with_hub_cache,
)


def test_download_selects_and_verifies_target_drafter(tmp_path):
    name = DRAFTER_WEIGHTS["5.4GB"]
    payload = b"test drafter"
    weight = tmp_path / name
    weight.write_bytes(payload)
    entry = SimpleNamespace(rfilename=name, lfs=SimpleNamespace(size=len(payload), sha256=sha256(payload).hexdigest()))
    response = SimpleNamespace(sha=DRAFTER_REVISION, siblings=[entry])
    with (patch("huggingface_hub.HfApi") as api,
          patch("huggingface_hub.snapshot_download", return_value=tmp_path) as download):
        api.return_value.model_info.return_value = response
        assert resolve_path("auto", drafter=True, target="5.4GB") == weight
        assert download.call_args.kwargs["revision"] == DRAFTER_REVISION
        assert name in download.call_args.kwargs["allow_patterns"]
        assert DRAFTER_WEIGHTS["8.9GB"] not in download.call_args.kwargs["allow_patterns"]
        weight.write_bytes(b"X" * len(payload))
        with pytest.raises(ValueError, match="SHA-256 verification failed"):
            resolve_path("auto", drafter=True, target="5.4GB")


@pytest.mark.parametrize("size", MODEL_REVISIONS)
def test_inkling_full_id_tracks_hub_but_short_name_stays_pinned(size, tmp_path):
    repo = HF_PREFIX + size
    with (patch("huggingface_hub.HfApi") as api,
          patch("huggingface_hub.snapshot_download", return_value=tmp_path) as download):
        api.return_value.model_info.return_value = SimpleNamespace(sha="current", siblings=[])

        def offline(_):
            raise OSError("offline")

        for source, revision, expected in (
            (repo, None, None), (size, None, MODEL_REVISIONS[size]),
            (repo, "chosen", "chosen"), (size, "chosen", "chosen"),
        ):
            resolve_path(source, revision=revision)
            api.return_value.model_info.assert_called_with(repo, revision=expected, files_metadata=True)
            assert download.call_args.kwargs["revision"] == "current"
            resolve_with_hub_cache(source, offline, revision=revision)
            download.assert_called_with(repo_id=repo, revision=expected, local_files_only=True)
