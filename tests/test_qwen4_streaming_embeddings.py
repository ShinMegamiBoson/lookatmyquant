"""Exact packed embedding lookup, file ownership, and opening memory on both runtimes."""
import json
import os
import resource
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def _embedding_class(backend):
    if backend == "torch":
        from runtime_cuda.qwen4.model import PackedQwen4Embed
        return lambda path: PackedQwen4Embed(path, {}, torch.device("cpu"))
    pytest.importorskip("mlx.core")
    from runtime_mlx.qwen4.model import PackedQwen4EmbedMLX
    return lambda path: PackedQwen4EmbedMLX(path, {})


def _lookup(backend, embed, ids):
    if backend == "torch":
        return embed(torch.from_numpy(ids)).float().numpy()
    import mlx.core as mx
    return np.array(embed(mx.array(ids)).astype(mx.float32))


def _write_meta(path, shape, buckets):
    (path / "embed_meta.json").write_text(json.dumps({"shape": shape, "buckets": buckets}))


def _write_dense(path, dtype, local_rows, dim):
    vocab = len(local_rows)
    weights = torch.linspace(-1.73, 2.17, vocab * dim).reshape(vocab, dim).to(dtype)
    weights[0, 0] = -0.0
    save_file({
        "b0.dense": weights, "b0.rows": torch.from_numpy(np.argsort(local_rows).astype(np.int32)),
        "row_to_local": torch.from_numpy(local_rows), "row_to_bucket": torch.zeros(vocab, dtype=torch.uint8),
    }, path / "embed_packed.safetensors")
    _write_meta(path, [vocab, dim], [{"bucket": 0, "rows": vocab, "fmt": "fp16"}])


@pytest.mark.parametrize("backend", ["torch", "mlx"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("identity", [True, False], ids=["identity", "permuted"])
def test_exact_rows(tmp_path, backend, dtype, identity):
    local = np.arange(9, dtype=np.int32)
    if not identity:
        local = np.roll(local, 3)
    _write_dense(tmp_path, dtype, local, dim=7)
    eager = load_file(tmp_path / "embed_packed.safetensors")
    weights = eager["b0.dense"][eager["row_to_local"].long()]
    ids = np.array([[8, 0, 3], [3, 5, 8]])
    want = weights[ids].float().numpy()
    embed = _embedding_class(backend)(tmp_path)
    try:
        assert (embed._stream.local_rows is None) == identity
        np.testing.assert_array_equal(np.asarray(embed.lookup(ids)).view(np.uint32), want.view(np.uint32))
        # Both runtime entry points feed BF16 activations to the model. Include
        # real F16 values that would expose any rounding before the raw decode.
        if backend == "torch":
            expected = weights[ids].bfloat16().float().numpy()
        else:
            import mlx.core as mx
            expected = np.array(mx.array(want, dtype=mx.bfloat16).astype(mx.float32))
        if dtype == torch.float16:
            assert np.any(want != expected)
        with patch("os.pread", wraps=os.pread) as reads:
            got = _lookup(backend, embed, ids)
        np.testing.assert_array_equal(got.view(np.uint32), expected.view(np.uint32))
        assert sorted((c.args[1], c.args[2]) for c in reads.call_args_list) == sorted(
            (14, embed._stream.base_offset + 14 * int(local[i])) for i in np.unique(ids)
        )
        assert _lookup(backend, embed, np.empty((2, 0), dtype=np.int64)).shape == (2, 0, 7)
        assert _lookup(backend, embed, np.array(0)).shape == (7,)
        for invalid in (-1, 9):
            with pytest.raises(IndexError):
                _lookup(backend, embed, np.array([invalid]))
    finally:
        embed.close()


@pytest.mark.parametrize("backend", ["torch", "mlx"])
@pytest.mark.parametrize("has_rows", [False, True])
def test_single_dense_bucket_without_redundant_maps(tmp_path, backend, has_rows):
    weights = torch.linspace(-1, 1, 20).reshape(5, 4).half()
    tensors = {"b0.dense": weights}
    if has_rows:
        tensors["b0.rows"] = torch.tensor([2, 4, 0, 1, 3], dtype=torch.int32)
    save_file(tensors, tmp_path / "embed_packed.safetensors")
    _write_meta(tmp_path, [5, 4], [{"fmt": "fp16"}])
    embed = _embedding_class(backend)(tmp_path)
    try:
        ids = np.array([4, 0, 3, 0])
        indices = np.argsort(tensors["b0.rows"].numpy())[ids] if has_rows else ids
        np.testing.assert_array_equal(np.asarray(embed.lookup(ids)), weights[indices].float().numpy())
    finally:
        embed.close()


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_quantized_multibucket_fallback(tmp_path, backend):
    # Interleave two dense rows and two four-bit rows, with a bucket-specific LUT.
    save_file({
        "row_to_bucket": torch.tensor([1, 0, 1, 0], dtype=torch.uint8),
        "row_to_local": torch.tensor([1, 1, 0, 0], dtype=torch.int32),
        "b0.rows": torch.tensor([3, 1], dtype=torch.int32),
        "b0.dense": torch.tensor([[2, 4, 6, 8], [-1, -3, -5, -7]], dtype=torch.bfloat16),
        "b1.rows": torch.tensor([2, 0], dtype=torch.int32),
        "b1.codes": torch.tensor([[0x21, 0x43], [0x01, 0x00]], dtype=torch.uint8),
        "b1.scales": torch.tensor([2, 4], dtype=torch.float16),
        "b1.s_in": torch.tensor([1, -1, 1, -1], dtype=torch.int8),
        "b1.lut": torch.arange(16).float(),
    }, tmp_path / "embed_packed.safetensors")
    _write_meta(tmp_path, [4, 4], [{"bucket": 0, "rows": 2, "fmt": "fp16"},
                                  {"bucket": 1, "rows": 2, "fmt": "lm4"}])
    expected = np.array([[2, -2, 2, -2], [-1, -3, -5, -7], [10, 2, -4, 0], [2, 4, 6, 8]])
    ids = np.array([[3, 1, 0], [2, 1, 2]])
    embed = _embedding_class(backend)(tmp_path)
    try:
        np.testing.assert_array_equal(_lookup(backend, embed, ids), expected[ids])
    finally:
        embed.close()


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_model_close_releases_embedding(tmp_path, backend):
    from test_qwen4_runtime import _make_mini_qwen4_fixture
    if backend == "mlx":
        pytest.importorskip("mlx.core")
        from runtime_mlx.qwen4.model import Qwen4MLXModel
    else:
        from runtime_cuda.qwen4.model import Qwen4CUDAModel
    with torch.random.fork_rng(devices=[]):
        whole, _, _ = _make_mini_qwen4_fixture(tmp_path)
    _write_dense(whole, torch.float16, np.arange(256, dtype=np.int32), dim=64)
    model = Qwen4CUDAModel(whole, device="cpu") if backend == "torch" else Qwen4MLXModel(whole)
    try:
        fd = model.embed._stream.file.fileno()
        assert os.path.samestat(os.fstat(fd), (whole / "embed_packed.safetensors").stat())
        if backend == "torch":
            logits = model.forward(torch.tensor([[1, 3]])).float().numpy()
        else:
            import mlx.core as mx
            logits = np.array(model(mx.array([[1, 3]])).astype(mx.float32))
        assert logits.shape == (1, 2, 256) and np.isfinite(logits).all()
    finally:
        model.close()
    with pytest.raises(OSError):
        os.fstat(fd)
    model.close()


VOCAB, DIM = 248_320, 2048


def _write_sparse_pack(path, identity):
    """Write maps and two distinct rows. The rest of the 1.02 GB tensor is a hole."""
    header = {}
    length = 0
    for name, dtype, shape, size in (
        ("b0.rows", "I32", [VOCAB], VOCAB * 4),
        ("b0.dense", "BF16", [VOCAB, DIM], VOCAB * DIM * 2),
        ("row_to_local", "I32", [VOCAB], VOCAB * 4),
        ("row_to_bucket", "U8", [VOCAB], VOCAB),
    ):
        header[name] = {"shape": shape, "dtype": dtype, "data_offsets": [length, length + size]}
        length += size
    data = json.dumps(header, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 8)
    start = 8 + len(data)
    packed = path / "embed_packed.safetensors"
    with packed.open("wb") as file:
        file.write(len(data).to_bytes(8, "little") + data)
        file.truncate(start + length)
        for name in ("b0.rows", "row_to_local"):
            file.seek(start + header[name]["data_offsets"][0])
            for lo in range(0, VOCAB, 16_384):
                rows = np.arange(lo, min(lo + 16_384, VOCAB), dtype="<i4")
                if not identity and rows[-1] == VOCAB - 1:
                    rows[-2:] = [VOCAB - 1, VOCAB - 2]
                file.write(rows.tobytes())
        dense = start + header["b0.dense"]["data_offsets"][0]
        for row, bits in [(0, 0x3F80), (VOCAB - 1, 0xC000)]:
            file.seek(dense + row * DIM * 2)
            file.write(np.full(DIM, bits, dtype="<u2").tobytes())
    _write_meta(path, [VOCAB, DIM], [{"bucket": 0, "fmt": "fp16", "rows": VOCAB}])
    with safe_open(packed, framework="pt") as st:
        assert st.get_slice("b0.dense").get_shape() == [VOCAB, DIM]
    return dense


def _rss_bytes():
    return 1024 * int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]))


def _peak_rss_bytes():
    units = 1 if sys.platform == "darwin" else 1024
    return units * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def _measure_open(path, backend, dense, last_token):
    """Runs in a fresh interpreter, after importing the backend and before its first embedding."""
    open_embed = _embedding_class(backend)
    if backend == "mlx":
        import mlx.core as mx
        active = mx.get_active_memory
        eager_load = "mlx.core.load"
    else:
        active = None
        eager_load = "runtime_cuda.qwen4.model.st_load_pt"
    # Guard the sparse region before a regression could allocate a gigabyte.
    reads = []
    pread = os.pread

    def read_at(fd, size, offset):
        assert offset + size <= dense or offset >= dense + VOCAB * DIM * 2
        reads.append(size)
        return pread(fd, size, offset)

    with patch(eager_load, side_effect=AssertionError("eager embedding load")), patch("os.pread", read_at):
        active_before = active() if active else None
        rss_before = _rss_bytes()
        peak_before = _peak_rss_bytes()
        embed = open_embed(path)
        peak = _peak_rss_bytes() - peak_before
        rss = _rss_bytes() - rss_before
        active_delta = active() - active_before if active else None
    try:
        ids = np.array([0, last_token, 1, last_token])
        with patch("os.pread", wraps=pread) as lookup_reads:
            got = _lookup(backend, embed, ids)
        np.testing.assert_array_equal(got, np.broadcast_to(np.array([1., -2., 0., -2.])[:, None], got.shape))
        lookup_bytes = sum(c.args[1] for c in lookup_reads.call_args_list)
        return {"rss": rss, "peak_rss": peak, "active": active_delta,
                "open_read": sum(reads), "lookup_read": lookup_bytes}
    finally:
        embed.close()


@pytest.mark.parametrize("backend", ["torch", "mlx"])
@pytest.mark.parametrize("identity", [True, False], ids=["identity", "permuted"])
def test_sparse_open_memory_and_io(tmp_path, backend, identity):
    if backend == "mlx":
        pytest.importorskip("mlx.core")
    dense = _write_sparse_pack(tmp_path, identity)
    stat = (tmp_path / "embed_packed.safetensors").stat()
    assert stat.st_size > 1_000_000_000 and stat.st_blocks * 512 < 5_000_000
    last_token = VOCAB - 1 if identity else VOCAB - 2
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH", "")])
    out = subprocess.check_output([sys.executable, __file__, str(tmp_path), backend, str(dense), str(last_token)],
                                  env=env, text=True)
    stats = json.loads(out)
    print(f"{backend} identity={identity} file={stat.st_size} allocated={stat.st_blocks * 512} {stats}")
    assert max(stats["rss"], stats["peak_rss"]) < 5_000_000
    if backend == "mlx":
        assert stats["active"] == 0
    # Only the header, row_to_bucket and row_to_local are read on open.
    header_bytes = dense - VOCAB * 4
    assert stats["open_read"] == header_bytes + VOCAB * 5
    assert stats["lookup_read"] == 3 * DIM * 2


if __name__ == "__main__":
    print(json.dumps(_measure_open(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))))
