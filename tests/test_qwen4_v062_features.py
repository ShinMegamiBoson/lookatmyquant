"""Sharded Qwen4 fact tables and table source selection."""

import json
import os
from contextlib import closing
from unittest.mock import patch

import numpy as np
import pytest
import torch

from runtime_cuda.qwen4.codec import PLETableReader, QWEN4_FULL_TABLE_REPO, resolve_ple_table_dir


def _shards(path, rows, rows_per_shard):
    shards = []
    for i, block in enumerate(rows.split(rows_per_shard)):
        name = f"ple_ngram_shard_{i:02d}.bin"
        (path / name).write_bytes(block.view(torch.uint16).numpy().astype("<u2").tobytes())
        shards.append(name)
    meta = {
        "format": "bf16_sharded", "dtype": "bfloat16", "num_rows": len(rows),
        "dim": rows.shape[1], "rows_per_shard": rows_per_shard,
        "shards": shards, "total_bytes": rows.numel() * 2,
    }
    (path / "ple_ngram_meta.json").write_text(json.dumps(meta))
    return meta


@pytest.mark.parametrize("workers,budget", [(1, 0), (16, 512)])
def test_sharded_pread_matches_torch(tmp_path, workers, budget):
    rows = (torch.arange(63, dtype=torch.float32).reshape(9, 7) / 11 - 2).bfloat16()
    _shards(tmp_path, rows, 4)
    reader = PLETableReader(table_dir=tmp_path, ram_budget_mb=budget, io_workers=workers)
    fds = reader._shard_fds.copy()
    try:
        assert reader.pinned_bytes == 0
        ids = np.array([[8, 3, 0, 4], [4, 8, 7, 0]])
        with patch("os.pread", wraps=os.pread) as pread:
            actual = reader.lookup_rows(ids)
            assert pread.call_count == len(np.unique(ids)) == reader.disk_reads
        assert reader.disk_bytes == reader.disk_reads * 7 * 2
        assert actual.dtype == np.float32
        np.testing.assert_array_equal(actual, rows[ids].float().numpy())
        np.testing.assert_array_equal(reader.lookup_rows(np.array(8)), rows[-1].float().numpy())
        assert reader.lookup_rows(np.empty((2, 0), dtype=int)).shape == (2, 0, 7)
        with patch("os.pread", side_effect=AssertionError("invalid batch issued a read")):
            for bad_ids in ([-1, 3], [3, 9]):
                with pytest.raises(IndexError):
                    reader.lookup_rows(bad_ids)
            with pytest.raises(TypeError, match="integers"):
                reader.lookup_rows([-0.5])
    finally:
        reader.close()
        reader.close()
    for fd in fds:
        with pytest.raises(OSError):
            os.fstat(fd)


@pytest.mark.parametrize("field,value", [
    ("dtype", "float16"), ("rows_per_shard", 0), ("dim", 0), ("num_rows", -1),
    ("shards", []), ("total_bytes", 12),
])
def test_invalid_shard_metadata(tmp_path, field, value):
    meta = _shards(tmp_path, torch.zeros((5, 2), dtype=torch.bfloat16), 2)
    meta[field] = value
    (tmp_path / "ple_ngram_meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=field if field != "shards" else "shard"):
        PLETableReader(tmp_path)


@pytest.mark.parametrize("size", [None, 2, 6])
def test_invalid_last_shard_releases_every_open_file(tmp_path, size):
    meta = _shards(tmp_path, torch.zeros((5, 2), dtype=torch.bfloat16), 2)
    last = tmp_path / meta["shards"][-1]
    if size is None:
        last.unlink()
    else:
        last.write_bytes(bytes(size))
    fds = []
    open_fd = os.open

    def remember_open(*args):
        fd = open_fd(*args)
        fds.append(fd)
        return fd

    with patch("os.open", remember_open), pytest.raises((ValueError, FileNotFoundError), match=last.name):
        PLETableReader(tmp_path)
    assert len(fds) >= 2
    for fd in fds:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_production_shape_reads_64_bit_shard_offsets(tmp_path):
    # Sparse files exercise the published 40.96 GB layout without allocating its payload.
    num_rows, rows_per_shard, dim = 160_003_584, 20_000_448, 128
    row_bytes = dim * 2
    shards = [f"ple_ngram_shard_{i:02d}.bin" for i in range(8)]
    for i, name in enumerate(shards):
        with (tmp_path / name).open("wb") as f:
            f.truncate(rows_per_shard * row_bytes)
            for row, value in ((0, i), (rows_per_shard - 1, -8 - i)):
                f.seek(row * row_bytes)
                f.write(torch.full((dim,), value, dtype=torch.bfloat16).view(torch.uint16).numpy().tobytes())
    meta = {
        "format": "bf16_sharded", "dtype": "bfloat16", "num_rows": num_rows,
        "dim": dim, "rows_per_shard": rows_per_shard,
        "shards": shards, "total_bytes": 40_960_917_504,
    }
    (tmp_path / "ple_ngram_meta.json").write_text(json.dumps(meta))
    assert resolve_ple_table_dir(tmp_path) == tmp_path
    reader = PLETableReader(tmp_path)
    try:
        ids = np.array([[i * rows_per_shard, (i + 1) * rows_per_shard - 1] for i in range(8)])
        expected = np.array([[i, -8 - i] for i in range(8)], dtype=np.float32)
        np.testing.assert_array_equal(reader.lookup_rows(ids), np.repeat(expected[..., None], dim, axis=-1))
        assert reader.disk_bytes == 16 * row_bytes
    finally:
        reader.close()


def test_ple_source_resolution(tmp_path):
    pack = tmp_path / "model"
    pack.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    repo = {"ple_table_repo": QWEN4_FULL_TABLE_REPO}
    (pack / "manifest.json").write_text(json.dumps(repo))
    (pack / "ple_ngram_meta.json").write_text("{}")
    (pack / "ple_ngram.bin").touch()
    with patch("huggingface_hub.snapshot_download", return_value=str(external)) as download:
        assert resolve_ple_table_dir(pack, ple_table=external) == external
        assert resolve_ple_table_dir(pack) == pack
        assert resolve_ple_table_dir(pack, {}) == pack
        download.assert_not_called()
        assert resolve_ple_table_dir(pack, ple_table="org/override") == external
        download.assert_called_once_with("org/override")
        (pack / "ple_ngram.bin").unlink()
        assert resolve_ple_table_dir(pack, {}) is None
        assert resolve_ple_table_dir(pack, {"ple_table_repo": str(external)}) == external
        assert resolve_ple_table_dir(pack, {"ple_table_repo": "../external"}).resolve() == external
        assert resolve_ple_table_dir(pack, ple_table="") == external
        download.assert_called_with(QWEN4_FULL_TABLE_REPO)
    with patch("huggingface_hub.snapshot_download", side_effect=OSError("offline")):
        with pytest.raises(RuntimeError, match="org/override.*local cache"):
            resolve_ple_table_dir(pack, ple_table="org/override")
    (pack / "manifest.json").unlink()
    assert resolve_ple_table_dir(pack) is None


def test_prompt_cache_is_scoped_to_the_selected_fact_table(tmp_path):
    from runtime_cuda.qwen4 import Qwen4CUDAModel, stream_qwen4_cuda
    from runtime_mlx.prompt_cache_disk import CudaPromptCache
    from test_qwen4_runtime import _make_mini_qwen4_fixture

    pack, _, _ = _make_mini_qwen4_fixture(tmp_path)
    external = tmp_path / "external"
    external.mkdir()
    _shards(external, torch.zeros((512, 32), dtype=torch.bfloat16), 200)
    cache_dir = tmp_path / "prefixes"
    ids = [12, 31, 83, 4]
    for table, expected_hit in ((None, 0), (None, 3), (external, 0), (external, 3)):
        # A fresh instance must safely reuse snapshots from a previous process.
        cache = CudaPromptCache(cache_dir=cache_dir, min_tokens=1)
        with closing(Qwen4CUDAModel(pack, device="cpu", ple_table=table)) as model:
            stats = {}
            list(stream_qwen4_cuda(model, ids, max_tokens=1, prompt_cache=cache, stats_out=stats))
            assert stats["prompt_cached_tokens"] == expected_hit


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_failed_model_load_closes_shards_and_cold_experts(tmp_path, backend):
    from test_qwen4_runtime import _make_mini_qwen4_fixture

    if backend == "mlx":
        pytest.importorskip("mlx.core")
        from runtime_mlx.qwen4 import Qwen4MLXModel as model_class
        kwargs = {}
    else:
        from runtime_cuda.qwen4 import Qwen4CUDAModel as model_class
        kwargs = {"device": "cpu"}
    _, split, _ = _make_mini_qwen4_fixture(tmp_path)
    external = tmp_path / "table"
    external.mkdir()
    _shards(external, torch.zeros((512, 32), dtype=torch.bfloat16), 200)
    (split / "layer_00_packed.safetensors").unlink()
    opened = []
    open_fd = os.open

    def remember_open(path, *args, **kw):
        fd = open_fd(path, *args, **kw)
        if str(path).endswith(".bin"):
            opened.append(fd)
        return fd

    with patch("os.open", remember_open), pytest.raises((OSError, RuntimeError), match="layer_00_packed"):
        model_class(split, ple_table=external, **kwargs)
    assert len(opened) == 7  # three table shards and four layers of cold experts
    for fd in opened:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_fixed_rate_layers_in_mlx_periodic_split_pack(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.qwen4 import Qwen4MLXModel
    from test_qwen4_runtime import _make_mini_qwen4_fixture

    # A periodic pack can have entire layers that use only fixed-rate slabs.
    formats = ("rtr2", "rtr3", "rtr4", "rtr1") * 2
    whole, split, _ = _make_mini_qwen4_fixture(tmp_path, v4_layout=True, expert_formats=formats)
    with closing(Qwen4MLXModel(whole)) as reference, closing(Qwen4MLXModel(split, router_mode="stock")) as streamed:
        caches = [m.make_cache() for m in (reference, streamed)]
        for tokens in ([4, 55, 129, 195, 81, 3, 155, 194, 88, 77], [10], [11], [12]):
            ids = mx.array([tokens])
            expected = np.asarray(reference(ids, cache=caches[0]).astype(mx.float32))
            actual = np.asarray(streamed(ids, cache=caches[1]).astype(mx.float32))
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)


def test_named_table_in_global_luts_overrides_conventional_layer_name():
    from runtime_cuda.qwen4.codec import FMT_TO_ID, expert_lut_overrides

    fmt = "rtr2p5"
    local = {f"exp.gu.{fmt}.lut": np.array([1])}
    tables = {"layer_01.gu": np.array([2])}
    selected = expert_lut_overrides("gu", {fmt: {"lut_key": "layer_01.gu"}},
                                    np.array([FMT_TO_ID[fmt]]), local, tables)
    assert selected[fmt] is tables["layer_01.gu"]


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_whole_pack_rejects_an_unavailable_router_before_downloading(tmp_path, backend):
    if backend == "mlx":
        pytest.importorskip("mlx.core")
        from runtime_mlx.qwen4 import Qwen4PackedModelMLX as load
        kwargs = {}
    else:
        from runtime_cuda.qwen4 import Qwen4PackedModel as load
        kwargs = {"device": "cpu"}
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "qwen4-packed-1"}))
    (tmp_path / "config.json").write_text("{}")
    with patch("huggingface_hub.snapshot_download", side_effect=AssertionError("unexpected download")):
        with pytest.raises(ValueError, match="typo.*stock"):
            load(tmp_path, ple_table=QWEN4_FULL_TABLE_REPO, router_mode="typo", **kwargs)
