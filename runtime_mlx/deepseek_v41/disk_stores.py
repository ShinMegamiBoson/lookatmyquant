"""CPU row reads and hash history for the Metal backend."""

import json
import struct
from time import perf_counter

import mlx.core as mx
import numpy as np

from deepseek_v41 import disk_stores as base
from deepseek_v41.arch import FP4


class NgramHashState:
    """Hash consecutive tokens without crossing image spans or prompt boundaries."""

    def __init__(self, args, tokenizer=None, token_map=None):
        self.layout = layout = base.EngramLayout.from_args(args)
        self.token_map = ids = base.compressed_token_map(tokenizer, token_map)
        n = int(ids.max()) + 1
        if ids.ndim != 1 or ids.min() < 0 or n != args.engram_compressed_vocab_size:
            raise ValueError("Invalid compressed Engram vocabulary")
        self.pad_id = ids[args.engram_pad_id]
        self.primes = np.asarray(layout.primes, dtype=np.int64)
        flat = self.primes.reshape(len(layout.layer_ids), -1)
        self.offsets = np.cumsum(flat, axis=-1) - flat
        self.multipliers = base.compute_hash_multipliers(
            layout.layer_ids, layout.max_ngram_size, n
        )
        self.cache = np.empty((args.max_batch_size, args.max_seq_len), dtype=np.int64)

    def __call__(self, ids, start_pos, token_mask=None):
        batch, length = ids.shape
        compressed = self.token_map[ids]
        if token_mask is not None:
            compressed = np.where(token_mask, compressed, -1)
        end = start_pos + length
        self.cache[:batch, start_pos:end] = compressed
        pos = np.arange(start_pos, end)
        blocked = np.zeros_like(ids, dtype=bool)
        hashes = []
        for shift in range(self.layout.max_ngram_size):
            src = self.cache[:batch, (pos - shift).clip(min=0)]
            blocked |= (pos < shift) | (src == -1)
            product = (
                np.where(blocked, self.pad_id, src)[..., None]
                * self.multipliers[:, shift]
            )
            if shift == 0:
                rolling = product
            else:
                rolling ^= product
                hashes.append(rolling[..., None] % self.primes[:, shift - 1])
        return np.concatenate(hashes, axis=-1) + self.offsets


class DiskEmbedStore(base.DiskEmbedStore):
    def lookup(self, input_ids):
        ids = np.asarray(input_ids)
        keys, inverse = np.unique(ids.reshape(-1), return_inverse=True)
        if keys.size and (keys[0] < 0 or keys[-1] >= self.vocab):
            raise IndexError("embedding id out of range")
        start = perf_counter()
        data = base._rows(self.fd, self.dim * 2, keys)
        self._account(start, len(data))
        rows = np.frombuffer(data, dtype=np.uint16).reshape(-1, self.dim)
        return mx.array(rows[inverse.reshape(ids.shape)]).view(mx.bfloat16)

    __call__ = lookup


def _e4m3():
    bits = np.arange(256)
    exp = (bits >> 3) & 15
    table = np.ldexp((bits & 7) / 8 + (exp != 0), np.maximum(1, exp) - 7)
    table[128:] *= -1
    table[[127, 255]] = np.nan
    return table.astype(np.float32)


_FP8 = _e4m3()


class DiskEngramStore(base.DiskEngramStore):
    def lookup(self, hash_ids):
        ids = np.asarray(hash_ids)
        keys, inverse = np.unique(ids.reshape(-1), return_inverse=True)
        if keys.size and (keys[0] < 0 or keys[-1] >= self.count):
            raise IndexError("Engram row out of range")
        raw, scales = self._read_batch(
            keys.tolist(), ids.shape[1] if ids.ndim >= 3 else 1
        )
        s = np.frombuffer(scales, dtype=np.uint8)
        factors = np.ldexp(np.float32(1), s.astype(np.int32) - 127)
        factors[s == 255] = np.nan
        w = np.frombuffer(raw, dtype=np.uint8)
        if self.fmt == "fp4":
            values = np.array(FP4, dtype=np.float32)[np.stack((w & 15, w >> 4), -1)]
        else:
            values = _FP8[w]
        rows = (values.reshape(-1, 32) * factors[:, None]).reshape(-1, self.dim)
        # Run prefetch entirely on the host. Round to bfloat16 using ties to even.
        u = rows.view(np.uint32)
        rounded = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
        return rounded.view(np.float32)[inverse.reshape(ids.shape)]

    __call__ = lookup


def load_draft(path):
    """Preserve raw FP8 mantissas and E8M0 exponents unsupported by mx.load."""
    dtypes = {
        "F8_E4M3": "u1",
        "F8_E8M0": "u1",
        "I8": "u1",
        "U8": "u1",
        "F32": "<f4",
        "F16": "<f2",
        "BF16": "<u2",
        "I32": "<i4",
    }
    with open(path, "rb") as file:
        (size,) = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(size))
    state = {}
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        start, end = spec["data_offsets"]
        dtype = spec["dtype"]
        buf = np.memmap(
            path, mode="r", offset=8 + size + start, dtype=np.uint8, shape=end - start
        )
        x = mx.array(buf.view(dtypes[dtype]).reshape(spec["shape"]))
        state[name] = x.view(mx.bfloat16) if dtype == "BF16" else x
    return state
