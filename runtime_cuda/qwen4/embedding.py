"""Read untouched Qwen4 embedding rows directly from a packed safetensors file."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from .codec import _pread_exact, decode_bf16_bytes_np


_INDEX_DTYPES = {
    "I8": "i1", "U8": "u1", "I16": "<i2", "U16": "<u2",
    "I32": "<i4", "U32": "<u4", "I64": "<i8", "U64": "<u8",
}


@dataclass
class StreamingEmbedding:
    file: BinaryIO
    vocab_size: int
    dim: int
    base_offset: int
    dtype: str
    local_rows: np.ndarray | None

    @classmethod
    def open_if_dense(cls, path: Path, meta: dict[str, Any]) -> StreamingEmbedding | None:
        buckets = meta["buckets"]
        if len(buckets) != 1 or buckets[0]["fmt"] != "fp16":
            return None

        file = os.fdopen(os.open(path, os.O_RDONLY), "rb", buffering=0)
        try:
            fd = file.fileno()
            file_size = os.fstat(fd).st_size
            header_len = int.from_bytes(_pread_exact(fd, 8, 0), "little")
            data_start = 8 + header_len
            if header_len > 100_000_000 or data_start > file_size:
                raise ValueError(f"Invalid safetensors header length {header_len} in {path}")
            header = json.loads(_pread_exact(fd, header_len, 8))
            vocab_size, dim = map(int, meta["shape"])

            def offset(name: str, shape: list[int], nbytes: int) -> int:
                entry = header[name]
                start, end = entry["data_offsets"]
                if (entry["shape"] != shape or end - start != nbytes
                        or start < 0 or data_start + end > file_size):
                    raise ValueError(f"Invalid shape or data offsets for {name} in {path}")
                return data_start + start

            bucket = int(buckets[0].get("bucket", 0))
            dense = f"b{bucket}.dense"
            dtype = header[dense]["dtype"]
            if dtype not in ("BF16", "F16"):
                file.close()
                return None
            base_offset = offset(dense, [vocab_size, dim], vocab_size * dim * 2)

            def index_blocks(name: str):
                if name not in header:
                    return
                index_dtype = np.dtype(_INDEX_DTYPES[header[name]["dtype"]])
                size = index_dtype.itemsize
                start = offset(name, [vocab_size], vocab_size * size)
                for lo in range(0, vocab_size, 16_384):
                    hi = min(lo + 16_384, vocab_size)
                    raw = _pread_exact(fd, (hi - lo) * size, start + lo * size)
                    yield lo, np.frombuffer(raw, dtype=index_dtype)

            if any(np.any(block != bucket) for _, block in index_blocks("row_to_bucket")):
                raise ValueError(f"Unknown embedding bucket in {path}")
            # Retain a row map only on the first mismatch. All earlier blocks
            # were identity and can be reconstructed without reading them again.
            local_rows = None
            # A rows-only bucket stores the inverse mapping (local row -> token).
            local_map = "row_to_local" if "row_to_local" in header else f"b{bucket}.rows"
            for lo, block in index_blocks(local_map):
                if block.min() < 0 or block.max() >= vocab_size:
                    raise ValueError(f"Invalid local embedding row in {path}")
                hi = lo + len(block)
                if local_rows is None and not np.array_equal(block, np.arange(lo, hi)):
                    local_rows = np.arange(vocab_size, dtype=block.dtype)
                if local_rows is not None and local_map == "row_to_local":
                    local_rows[lo:hi] = block
                elif local_rows is not None:
                    local_rows[block] = np.arange(lo, hi, dtype=block.dtype)
            return cls(file, vocab_size, dim, base_offset, dtype, local_rows)
        except BaseException:
            file.close()
            raise

    def lookup(self, ids: np.ndarray) -> np.ndarray:
        """Return the requested rows in float32, exactly representing either 16-bit format."""
        fd = self.file.fileno()
        tokens, inverse = np.unique(ids.reshape(-1), return_inverse=True)
        if tokens.dtype.kind not in "iu" or (tokens.size and (tokens[0] < 0 or tokens[-1] >= self.vocab_size)):
            raise IndexError("Embedding token ID outside vocabulary")
        rows = tokens if self.local_rows is None else self.local_rows[tokens]
        decoded = np.empty((len(rows), self.dim), dtype=np.float32)
        row_bytes = self.dim * 2
        for i, row in enumerate(rows):
            raw = _pread_exact(fd, row_bytes, self.base_offset + int(row) * row_bytes)
            decoded[i] = decode_bf16_bytes_np(raw) if self.dtype == "BF16" else np.frombuffer(raw, dtype="<f2")
        return decoded[inverse].reshape(*ids.shape, self.dim)

    def close(self) -> None:
        self.file.close()
        self.local_rows = None
