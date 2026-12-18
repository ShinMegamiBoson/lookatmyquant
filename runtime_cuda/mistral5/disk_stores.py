"""File-backed rows and exact, fully associative least-recently-used replay."""

import os
from pathlib import Path

import torch

MAX_READ = 64 << 20


class ChunkedFileReader:
    """Fill a caller-owned buffer, including short reads and reads above MAX_RW_COUNT."""

    def __init__(self, file):
        self.file = file

    def readinto(self, buffer):
        dst = memoryview(buffer).cast("B")
        pos = 0
        while pos < len(dst):
            n = self.file.readinto(dst[pos : pos + MAX_READ])
            if not n:
                raise EOFError(f"short binary read at {pos} of {len(dst)}")
            pos += n
        return pos

    @classmethod
    def load(cls, path, tensor):
        if not tensor.is_contiguous() or tensor.device.type != "cpu":
            raise ValueError("need a contiguous CPU destination")
        with open(path, "rb", buffering=0) as f:
            cls(f).readinto(tensor.view(torch.uint8).numpy())
            if f.read(1):
                raise ValueError("unexpected trailing bytes")
        return tensor


class DiskEmbeddingStore:
    """Only the descriptor persists. No table, memory map, or row cache."""

    def __init__(self, path, hidden_size=3072, vocab_size=None):
        path = Path(path)
        self.path = path / "embed.bin" if path.is_dir() else path
        self.dim = hidden_size
        self.fd = os.open(self.path, os.O_RDONLY)
        self.vocab, tail = divmod(os.fstat(self.fd).st_size, self.dim * 2)
        if tail or not self.vocab or vocab_size not in (None, self.vocab):
            self.close()
            raise ValueError("wrong BF16 embedding table size")

    def lookup(self, input_ids):
        ids = torch.as_tensor(input_ids, dtype=torch.long, device="cpu")
        unique, inverse = ids.unique(return_inverse=True)
        width = 2 * self.dim
        if not unique.numel():
            return torch.empty((*ids.shape, self.dim), dtype=torch.bfloat16)
        rows = bytearray()
        for idx in unique.tolist():
            if not 0 <= idx < self.vocab:
                raise IndexError(idx)
            row = os.pread(self.fd, width, idx * width)
            if len(row) != width:
                raise EOFError(f"incomplete embedding {idx}")
            rows.extend(row)
        return torch.frombuffer(rows, dtype=torch.bfloat16).view(-1, self.dim)[inverse]

    __call__ = lookup

    def close(self):
        if getattr(self, "fd", None) is not None:
            os.close(self.fd)
            self.fd = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    __del__ = close
