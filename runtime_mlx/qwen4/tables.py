"""Hot n-gram rows and device-side token lookup for Qwen4 decoding."""
from __future__ import annotations

import math
from collections import OrderedDict
from threading import Lock

import mlx.core as mx
import numpy as np

from runtime_cuda.format_metadata import PERIODIC_RTR_KSEQ, rtr_bit_offsets
from runtime_cuda.qwen4.codec import PLETableReader as _TableReader


class PLETableReader(_TableReader):
    """Use the remainder of the hot-bucket budget for recently decoded rows."""

    def __init__(self, table_dir, luts, ram_budget_mb=None):
        self._rows = OrderedDict()
        self._lock = Lock()
        if ram_budget_mb is None:
            ram_budget_mb = 256.0 if mx.default_device() == mx.gpu else 0.0
        super().__init__(table_dir, luts, ram_budget_mb)
        # Include room for the row object, integer key and ordered dictionary entry.
        self._capacity = (self.ple_ram_budget_bytes - self.pinned_bytes) // (4 * self.dim + 320)
        if self.meta.get("format") == "bf16_sharded":
            self._capacity = 0

    def lookup_rows(self, row_ids):
        ids = np.asarray(row_ids)
        if not self._capacity or not ids.size or ids.size > self._capacity:
            return super().lookup_rows(ids)
        keys = ids.ravel().tolist()
        # Hold references to hits across the preads. Another request can
        # evict those keys while the operating system is reading the misses.
        with self._lock:
            batch = {k: self._rows.get(k) for k in keys}
        missing = [k for k, v in batch.items() if v is None]
        self.ram_hits += len(batch) - len(missing)
        if missing:
            # Copy rows individually so a single hit cannot retain a full prefill.
            decoded = super().lookup_rows(missing)
            for key, row in zip(missing, decoded, strict=True):
                batch[key] = row.copy()
        with self._lock:
            for key, row in batch.items():
                self._rows[key] = row
                self._rows.move_to_end(key)
                if len(self._rows) > self._capacity:
                    self._rows.popitem(last=False)
        if len(missing) == len(keys):
            return decoded.reshape(*ids.shape, self.dim)
        return np.asarray([batch[k] for k in keys]).reshape(*ids.shape, self.dim)

    def close(self):
        self._rows.clear()
        super().close()


def _gather_kernel(width):
    # One threadgroup per requested row. Match fwht_pow2_np's butterfly
    # order and FP32 scale, including the rounding before BF16 conversion.
    return mx.fast.metal_kernel(
        name=f"qwen4_embed_{width}",
        input_names=["ids", "info", "words", "scales", "bits", "lut", "signs", "dense"],
        output_names=["out"],
        source="""
            #pragma clang fp contract(off)
            const uint row = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint token = ids[row];
            const uint offset = info[3 * token], b = info[3 * token + 1], mask = info[3 * token + 2];
            if (mask == 0) {
                for (uint i = tid; i < D; i += NT) out[row * D + i] = dense[offset + i];
                return;
            }
            threadgroup float buf[D];
            for (uint i = tid; i < D; i += NT) {
                const uint bit = bits[b * D + i], w = offset + bit / 32;
                const uint shift = bit % 32;
                const uint code = (words[w] >> shift) | ((words[w+1] << (31-shift)) << 1);
                float v = lut[b * 4096 + (code & mask)] * scales[token];
                for (uint h = 1; h < min(uint(D), 32u); h *= 2) {
                    float other = simd_shuffle_xor(v, ushort(h));
                    v = (i & h) ? other - v : v + other;
                }
                buf[i] = v;
            }
            for (uint h = 32; h < D; h *= 2) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint j = tid; j < D / 2; j += NT) {
                    const uint a = j + (j & ~(h-1));
                    const float u = buf[a], v = buf[a+h];
                    buf[a] = u + v;
                    buf[a+h] = u - v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < D; i += NT)
                out[row * D + i] = bfloat(buf[i] * SCALE * signs[b * D + i]);
        """.replace("SCALE", f"{1 / math.sqrt(width)!r}f"),
    )


class PackedRows:
    """Index mixed packed buckets without copying a decoded vocabulary to the GPU."""

    def __init__(self, embed):
        d = self.width = embed.D
        self.kernel = _gather_kernel(d)
        info = np.empty((embed.V, 3), np.uint32)
        scales = np.ones(embed.V, np.float32)
        bits = np.zeros((len(embed.buckets), d), np.uint32)
        lut = np.zeros((len(bits), 4096), np.float32)
        signs = np.ones_like(bits, np.float32)
        words, dense = [], []
        word_base = dense_base = 0
        for b, bucket in enumerate(embed.buckets):
            mask = embed.row_to_bucket == b
            loc = embed.row_to_local[mask]
            info[mask, 1] = b
            fmt = bucket["fmt"]
            if fmt == "fp16":
                a = bucket["dense"].ravel()
                dense.append(mx.array(a, dtype=mx.bfloat16))
                info[mask, 0] = dense_base + loc * d
                info[mask, 2] = 0
                dense_base += len(a)
                continue
            if fmt in PERIODIC_RTR_KSEQ:
                bits[b] = rtr_bit_offsets(d, PERIODIC_RTR_KSEQ[fmt])
                levels = 4096
            else:
                k = int(fmt[2:])
                bits[b] = np.arange(d) * k
                levels = 1 << k
            lut[b, :levels] = bucket["lut"].reshape(-1)
            signs[b] = bucket["s_in"]
            scales[mask] = bucket["scales"].reshape(-1)[loc]
            raw = np.ascontiguousarray(bucket["codes"]).view(np.uint8)
            # Pad each row for a zero-extended 12-bit window at its high end.
            padded = np.pad(raw, ((0, 0), (0, 4 + (-raw.shape[1]) % 4))).view(np.uint32)
            words.append(mx.array(padded.ravel()))
            info[mask, 0] = word_base + loc * padded.shape[1]
            info[mask, 2] = levels - 1
            word_base += padded.size
        self.inputs = [mx.array(info), mx.concatenate(words or [mx.zeros(1, mx.uint32)]),
                       mx.array(scales), mx.array(bits), mx.array(lut), mx.array(signs),
                       mx.concatenate(dense or [mx.zeros(1, mx.bfloat16)])]
        mx.eval(self.inputs)

    def __call__(self, ids):
        nt = min(self.width, 256)
        return self.kernel(
            inputs=[ids.astype(mx.uint32), *self.inputs], template=[("D", self.width), ("NT", nt)],
            grid=(ids.size * nt, 1, 1), threadgroup=(nt, 1, 1),
            output_shapes=[(*ids.shape, self.width)], output_dtypes=[mx.bfloat16],
        )[0]
