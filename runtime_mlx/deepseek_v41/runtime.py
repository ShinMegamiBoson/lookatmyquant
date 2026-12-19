"""Native MLX execution and packed record decoding on Apple Silicon."""

from __future__ import annotations

import ctypes
import json
import math
import os
import sys
from functools import lru_cache
from pathlib import Path

import mlx.core as mx
import numpy as np

from deepseek_v41 import arch, runtime
from deepseek_v41 import codecs as codes
from deepseek_v41.bundle import companions as resolve_companions
from deepseek_v41.bundle import open_stores, prepare
from deepseek_v41.disk_stores import UnifiedExpertLRU
from deepseek_v41.runtime import stream_generate

from . import disk_stores
from . import metal_kernels as metal

__all__ = ["MLXRuntime", "companions", "load_deepseek_v41", "stream_generate"]


def _array(x, dtype=None):
    if isinstance(x, mx.array):
        return x.astype(dtype) if dtype is not None else x
    return mx.array(x, dtype=dtype)


def _scale(s):
    if s.dtype not in (mx.uint8, mx.int8):
        return s.astype(mx.float32)
    # E8M0 exponent bias is the same as IEEE single, except at codes 0 and 255.
    v = (s.astype(mx.uint32) << 23).view(mx.float32)
    return mx.where(s == 255, math.nan, mx.where(s == 0, 2.0**-127, v))


def _pow2_scale(x, bound):
    exponent = mx.ceil(mx.log2(x / bound))
    return ((exponent.astype(mx.int32) + 127) << 23).view(mx.float32)


@lru_cache(64)
def _freqs(dim, base, original, factor, fast, slow):
    f = 1 / (base ** (mx.arange(0, dim, 2, dtype=mx.float32) / dim))
    if original:

        def corr(r):
            return dim * math.log(original / (r * 2 * math.pi)) / (2 * math.log(base))

        lo, hi = max(math.floor(corr(fast)), 0), min(math.ceil(corr(slow)), dim - 1)
        smooth = 1 - mx.clip((mx.arange(dim // 2) - lo) / max(hi - lo, 1e-3), 0, 1)
        f = f / factor * (1 - smooth) + f * smooth
    return f


class MLXOps(arch.TensorOps):
    freqs = staticmethod(_freqs)
    hash_state = disk_stores.NgramHashState
    host_ids = staticmethod(lambda x: np.asarray(x, dtype=np.int64))
    xp, int, fp32, bf16 = mx, mx.int32, mx.float32, mx.bfloat16
    cat = staticmethod(lambda items, axis: mx.concatenate(list(items), axis))
    stack = staticmethod(lambda items, axis: mx.stack(list(items), axis))
    array = staticmethod(_array)
    clip = staticmethod(mx.clip)
    amax = staticmethod(mx.max)
    take = staticmethod(lambda x, i: mx.take_along_axis(x, i, axis=-1))
    sort = staticmethod(lambda x: mx.sort(x, axis=-1))
    broadcast = staticmethod(mx.broadcast_to)
    float = staticmethod(lambda x: x.astype(mx.float32))
    cast = staticmethod(lambda x, dtype: x.astype(dtype))
    arange = staticmethod(lambda n: mx.arange(n, dtype=mx.int32))
    native_softplus = staticmethod(lambda x: mx.logaddexp(x, 0.0))
    full = staticmethod(lambda shape, value, dtype: mx.full(shape, value, dtype=dtype))
    move = staticmethod(lambda x, device: x)
    host = staticmethod(lambda x: x)
    materialize = staticmethod(mx.eval)
    compact = staticmethod(mx.contiguous)

    def __init__(self, dtype=mx.float32, repro=False):
        self.dtype, self.repro = dtype, repro
        self.device = mx.default_device()
        self.exp_table = _array(np.exp(-np.arange(1409, dtype=np.float32) / 16))
        self.fp4_table = mx.array(arch.FP4, dtype=mx.float32)

    def topk(self, x, k):
        if self.repro or x.shape[-1] <= k:
            return mx.argsort(-x, axis=-1)[..., :k].astype(mx.int32)
        return mx.argpartition(-x, k - 1, axis=-1)[..., :k].astype(mx.int32)

    def scatter_mask(self, s, idx):
        valid = self.take(s, idx) > -math.inf
        return mx.put_along_axis(mx.zeros_like(s, dtype=mx.bool_), idx, valid, axis=-1)

    def fp8(self, x):
        z = self.float(x).reshape(*x.shape[:-1], -1, 32)
        s = _pow2_scale(mx.maximum(mx.max(mx.abs(z), -1, True), 1.0e-4), 448)
        y = mx.from_fp8(mx.to_fp8(mx.clip(z / s, -448, 448)), mx.float32) * s
        return y.reshape(x.shape).astype(x.dtype)

    def fp4pack(self, x, group):
        z = self.float(x).reshape(*x.shape[:-1], -1, group)
        peak = mx.max(mx.abs(z), axis=-1)
        if group == 16:
            scale = mx.to_fp8(mx.maximum(peak, 6 * 2.0**-9) / 6)
            s = mx.from_fp8(scale, mx.float32)
        else:
            s = _pow2_scale(mx.maximum(peak, 6 * 2.0**-126), 6)
            scale = (s.view(mx.uint32) >> 23).astype(mx.uint8)
        v = (z / s[..., None]).reshape(x.shape)
        y = mx.abs(v)
        idx = (y > 0.25).astype(mx.uint8)
        for cond in (y >= 0.75, y > 1.25, y >= 1.75, y > 2.5, y >= 3.5, y > 5):
            idx = idx + cond.astype(mx.uint8)
        idx = idx | ((v < 0).astype(mx.uint8) << 3)
        return (idx[..., ::2] | (idx[..., 1::2] << 4)).astype(mx.uint8), scale

    def fp4decode(self, w, s, group_size=32):
        w = w.view(mx.uint8)
        idx = mx.stack([w & 15, w >> 4], axis=-1)
        v = self.fp4_table[idx].reshape(*s.shape, group_size)
        scale = mx.from_fp8(s, mx.float32) if group_size == 16 else _scale(s)
        return (v * scale[..., None]).reshape(*w.shape[:-1], w.shape[-1] * 2)

    def fp8decode(self, w, s):
        m, n = w.shape[-2:]
        vals = mx.from_fp8(w.view(mx.uint8), mx.float32)
        scales = _scale(s)
        if m % 32 or n % 32:
            return (
                vals
                * mx.repeat(mx.repeat(scales, 32, axis=-1), 32, axis=-2)[..., :m, :n]
            )
        y = vals.reshape(*w.shape[:-2], m // 32, 32, n // 32, 32)
        return (y * scales[..., :, None, :, None]).reshape(w.shape)

    def attend(self, q, kv, idx, sink):
        b = self.arange(q.shape[0])[:, None, None]
        return self.sparse(q, kv[b, mx.maximum(idx, 0)], idx >= 0, sink)


class _FastOps(MLXOps):
    dot = staticmethod(metal.metal_dot)
    fp8 = staticmethod(metal.quantize_fp8)

    def __init__(self, dtype):
        super().__init__(dtype)
        # Compile pure subgraphs only. Cache writes, disk reads and routing
        # counters must run on every step, including a replayed decode.
        self.fp4pack = mx.compile(self.fp4pack)
        self.fp4decode = mx.compile(self.fp4decode)
        self.sparse = mx.compile(self.sparse)

    def sinkhorn(self, mix, scale, base, h, iters, eps):
        if h == 4:
            return metal.metal_sinkhorn4(mix, scale, base, iters, eps)
        return super().sinkhorn(mix, scale, base, h, iters, eps)

    def norm(self, x, w, eps):
        return mx.fast.rms_norm(x, w, eps).astype(x.dtype)


@lru_cache(None)
def _offsets(rate, n):
    seq, bits, group = codes._schedule(rate)
    ends = np.cumsum(np.tile(seq, n // group // len(seq)))
    return (
        _array((ends - 1) // 32, mx.int32),
        _array((-ends) % 32, mx.uint32),
        (1 << bits) - 1,
    )


def decode_rows(data, scales, n, rate, seed, table, tables=None):
    if rate.startswith("rtr"):
        word, shift, mask = _offsets(rate, n)
        words = data.view(mx.uint32)
        prev = mx.pad(words, [(0, 0), (1, 0)])[:, word]
        # Metal masks 32-bit shift counts, so explicitly clear shift==0.
        high = mx.where(
            shift == 0, mx.array(0, dtype=mx.uint32), prev << ((32 - shift) & 31)
        )
        idx = ((words[:, word] >> shift) | high) & mask
    elif rate == "lm6":
        d = data.astype(mx.uint32).reshape(len(data), -1, 3)
        v = d[..., 0] | (d[..., 1] << 8) | (d[..., 2] << 16)
        idx = (mx.stack([v, v >> 6, v >> 12, v >> 18], axis=-1) & 63).reshape(-1, n)
    else:
        idx = data
    z = table[idx].reshape(-1, n) * scales.astype(mx.float32)[:, None]
    b, scale = [tables[k] for k in codes.rotation_keys(n, seed)]
    return codes.inverse_rows(
        z, b, scale, stack=MLXOps.stack, cat=MLXOps.cat, evaluate=mx.eval
    )


class MLXExpertBank(runtime.BundleExpertBank):
    cache_type = UnifiedExpertLRU

    def __init__(self, *args, ops, **kwargs):
        self.ops = ops
        super().__init__(*args, **kwargs)

    def load_slab(self, i, path, stride, count):
        # Avoid a second, file-sized transient allocation in unified memory.
        chunks = []
        with open(path, "rb") as f:
            for start in range(0, count, max(1, (64 << 20) // stride)):
                size = min(count - start, max(1, (64 << 20) // stride)) * stride
                chunks.append(
                    mx.array(np.frombuffer(f.read(size), dtype=np.uint8)).reshape(
                        -1, stride
                    )
                )
        out = mx.concatenate(chunks, axis=0)
        mx.eval(out)
        return out

    def upload(self, i, raw):
        out = _array(raw)
        mx.eval(out)
        return out

    def _resident(self, i, part):
        key = i, part
        if key not in self.packed:
            self.packed[key] = self._bank(i, part, self.slabs[key])
        return self.packed[key]

    def _bank(self, i, part, data, slots=None):
        info = self.layers[i][part]
        return metal.PackedBank(
            data,
            self.config.dim,
            self.config.moe_inter_dim,
            info["rate"],
            self.tables,
            info["seed"],
            slots,
        )

    def forward_metal(self, i, x, ids, weights, flags):
        part = "single" if flags is None else "res"
        limit = self.config.swiglu_limit
        if self.stock:
            return metal.metal_mxfp4_moe_forward(
                x, self._resident(i, part), ids, weights, limit
            )
        base = self._resident(i, "base") if flags is not None else None

        def run(v, bank, indices, scores, mask):
            return metal.metal_rtr_moe_forward(
                v, base or bank, bank if base else None, indices, scores, mask, limit
            )

        if (i, part) in self.slabs:
            return run(x, self._resident(i, part), ids, weights, flags)

        # One host decision for a streamed layer, none for resident slabs.
        # Bind records directly as Metal inputs. Do not copy hot records to
        # a temporary slab or count duplicate routes as additional LRU hits.
        wanted = np.asarray(ids if flags is None else mx.where(flags, ids, -1))
        experts, slots = np.unique(wanted.reshape(-1), return_inverse=True)
        if experts[0] == -1:
            experts, slots = experts[1:], slots - 1
        if not len(experts):
            return run(x, None, ids, weights, None)

        # Stay within Metal's buffer argument limit even with two codebooks.
        # A decode fits one launch. Bound live prefill records across evictions.
        width = 8
        outputs, order = [], []
        for start in range(0, len(experts), width):
            records = tuple(
                self.lru.get(i, int(e)) for e in experts[start : start + width]
            )
            if len(experts) <= width:
                bank = self._bank(i, part, records, _array(slots, mx.int32))
                return run(x, bank, ids, weights, flags)
            at = np.flatnonzero(np.maximum(slots, 0) // width == start // width)
            order.append(at)
            bank = self._bank(i, part, records, _array(slots[at] - start, mx.int32))
            r = _array(at, mx.int32)
            out = run(
                x[r // ids.shape[1]],
                bank,
                ids.reshape(-1, 1)[r],
                weights.reshape(-1, 1)[r],
                None if flags is None else flags.reshape(-1, 1)[r],
            )
            mx.eval(out)
            outputs.append(out)
        restore = _array(np.argsort(np.concatenate(order)), mx.int32)
        return mx.concatenate(outputs)[restore].reshape(*ids.shape, -1).sum(1)

    def decode(self, i, raw, info):
        c, rate = self.config, info["rate"]
        offset, weights = 0, []
        for m, n, a, b in codes.expert_layout(c.dim, c.moe_inter_dim, rate):
            data = raw[offset : offset + a].reshape(m, -1)
            scales = raw[offset + a : offset + a + b]
            if rate == "mxfp4":
                w = self.ops.fp4decode(data, scales.reshape(m, -1))
            else:
                w = decode_rows(
                    data.view(mx.uint32),
                    scales.view(mx.float16),
                    n,
                    rate,
                    info["seed"],
                    self.tables[rate],
                    self.tables,
                )
            weights.append(w)
            offset += a + b
        return tuple(weights)


def _footprint():
    if sys.platform == "darwin":
        info = (ctypes.c_uint64 * 37)()
        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        if not lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)):
            return info[9] / 1.0e9
    return runtime.peak_host_bytes() / 1.0e9


class MLXRuntime(runtime.BundleRuntime, arch.DeepSeekCore):
    def __init__(
        self,
        directory,
        *,
        dtype=mx.float32,
        preset=None,
        engram_dir=None,
        engram_format=None,
        dspark_dir=None,
        dspark_variant=None,
        vision_dir=None,
        cache_mb=None,
        expand_threshold=None,
        host_ram_cache=None,
        resident=False,
        token_map=None,
        tokenizer=None,
        kv_dtype="fp4",
        reproducible=False,
    ):
        root = Path(directory)
        self.manifest = m = codes.read_manifest(root)
        c = arch.DeepSeekV41Config(**m["config"])
        paths, preset, host_ram_cache = prepare(
            root,
            m,
            "mlx",
            preset,
            host_ram_cache,
            engram_dir=engram_dir,
            engram_format=engram_format,
            dspark_dir=dspark_dir,
            dspark_variant=dspark_variant,
            vision_dir=vision_dir,
        )
        self.directory, self.preset, self.tokenizer = root, preset, tokenizer
        self.has_drafter = bool(paths.dspark_dir)
        self.vision = None
        ops = MLXOps(dtype, True) if reproducible else _FastOps(dtype)
        devices = [ops.device] * c.n_layers
        capacity, threshold = runtime.settings(m, preset, cache_mb, expand_threshold)
        state = mx.load(str(root / m["spine"]))
        if self.has_drafter:
            state.update(
                arch.normalize_checkpoint(disk_stores.load_draft(m["dspark_path"]))
            )
            if m["dspark_packed"]:
                m["dense"].update(
                    json.loads(Path(m["dspark_manifest"]).read_text())["dense"]
                )
        if paths.vision_dir:
            self.vision = arch.normalize_checkpoint(mx.load(m["vision_path"]))
            mx.eval(*self.vision.values())
        cached = state.pop("engram_token_map", None)
        if token_map is None and cached is not None:
            token_map = np.array(cached)
        mx.eval(*state.values())
        self.dense = m["dense"]
        tables = {
            k.split(".", 1)[1]: v
            for k, v in state.items()
            if k.startswith("codebooks.")
        }
        if not reproducible:
            tables = {
                k: v.astype(mx.float16) if k in codes.RATES else v
                for k, v in tables.items()
            }
            mx.eval(*tables.values())
        bank = MLXExpertBank(
            root,
            m,
            devices,
            tables,
            capacity,
            threshold,
            host_ram_cache,
            resident,
            ops=ops,
        )
        embed, stores = open_stores(paths, m, c, disk_stores)
        self.setup(
            c, ops, state, devices, bank, embed, stores, token_map, tokenizer, kv_dtype
        )
        if not reproducible:
            self._init_metal()

    @staticmethod
    def _read_weights(path, devices):
        state = mx.load(str(path))
        mx.eval(*state.values())
        return state

    def _init_metal(self):
        c = self.config
        self._decode_ffn = {}
        self._rope_tables = {}
        positions = mx.arange(c.max_seq_len, dtype=mx.float32)[:, None]
        for compressed in (False, True):
            freq = _freqs(
                c.rope_head_dim,
                c.compress_rope_theta if compressed else c.rope_theta,
                c.original_seq_len if compressed else 0,
                c.rope_factor,
                c.beta_fast,
                c.beta_slow,
            )
            angle = positions * _array(freq)
            self._rope_tables[compressed] = mx.stack((mx.cos(angle), mx.sin(angle)), -1)
        mx.eval(*self._rope_tables.values())

    def _angles(self, pos, length, compressed, stride=1):
        key = pos, length, compressed, stride
        if key not in self.angles:
            self.angles[key] = self._rope_tables[compressed][
                pos : pos + length * stride : stride
            ]
        return self.angles[key]

    def _rope(self, x, pos, compressed, stride=1, inverse=False):
        if self.ops.repro:
            return super()._rope(x, pos, compressed, stride, inverse)
        angles = self._angles(pos, x.shape[1], compressed, stride)
        return metal.metal_rope(x, angles, inverse=inverse)

    def _window(self, name, x, pos, compressed):
        if self.ops.repro or self.has_drafter:
            return super()._window(name, x, pos, compressed)
        width, length = self.config.window_size, x.shape[1]
        kv = metal.metal_rope(
            self._linear(name + ".wkv", x),
            self._angles(pos, length, compressed),
            weight=self.weights[name + ".kv_norm.weight"],
            eps=self.config.norm_eps,
        )
        kv = self.ops.fp8(kv) if self.kv_dtype == "fp4" else kv.astype(mx.bfloat16)
        if not pos:
            self.cache[name] = mx.zeros((len(x), width, kv.shape[-1]), kv.dtype)
        ring = self.cache[name]
        # A chunk needs chronological history for its causal mask. During
        # single-token decode every live slot is visible in any physical order.
        if length > 1:
            if pos >= width and pos % width:
                old = (ring[:, pos % width :], ring[:, : pos % width])
            else:
                old = (ring[:, : min(width, pos)],)
            history = mx.concatenate((*old, kv), 1) if pos else kv
        keep = min(width, length)
        first = (pos + length - keep) % width
        count = min(keep, width - first)
        ring[:, first : first + count] = kv[:, length - keep : length - keep + count]
        if count < keep:
            ring[:, : keep - count] = kv[:, length - keep + count :]
        if length == 1:
            history = ring[:, : min(width, pos + 1)]
        return history.astype(x.dtype)

    def _packed(self, name):
        if name in self.dense:
            return self.dense[name]["rate"], (
                self.weights[name + ".codes"],
                self.weights[name + ".scales"],
            )
        if name + ".scale" in self.weights:
            w, s = self.weights[name + ".weight"], self.weights[name + ".scale"]
            return ("mxfp4" if w.shape[-1] == s.shape[-1] * 16 else "fp8"), (w, s)
        return None, None

    def _linear(self, name, x):
        if self.ops.repro:
            return super()._linear(name, x)
        rate, packed = self._packed(name)
        if rate in ("fp8", "mxfp4"):
            return metal.metal_fp8_linear(x, *packed, quantize_input=True)
        if packed:
            fn = metal.metal_lm_gemv if rate.startswith("lm") else metal.metal_rtr_gemv
            return fn(x, *packed, rate, self.expert_bank.tables)
        w = self.weights[name + ".weight"]
        if w.dtype == mx.bfloat16 and (x.dtype == w.dtype or name == "head"):
            return (x.astype(w.dtype) @ w.T).astype(x.dtype)
        return super()._linear(name, x)

    def _grouped_projection(self, name, x):
        if self.ops.repro:
            return super()._grouped_projection(name, x)
        rate, packed = self._packed(name)
        if rate in ("fp8", "mxfp4"):
            return metal.metal_fp8_linear(x, *packed, groups=x.shape[-2])
        if packed:
            return metal.metal_rtr_grouped(x, *packed, rate, self.expert_bank.tables)
        w = self.weights[name + ".weight"]
        if w.dtype == x.dtype == mx.bfloat16:
            w = w.reshape(x.shape[-2], self.config.o_lora_rank, -1)
            return (x.swapaxes(1, 2) @ w.swapaxes(1, 2)).swapaxes(1, 2)
        return super()._grouped_projection(name, x)

    def _shared(self, prefix, x):
        rate, gate = self._packed(prefix + ".w1")
        up_rate, up = self._packed(prefix + ".w3")
        if gate and rate == up_rate:
            h = metal.metal_gate_up(
                x, gate, up, rate, self.expert_bank.tables, self.config.swiglu_limit
            )
            return self._linear(prefix + ".w2", h)
        return self._expert(prefix, x)

    def _ffn(self, prefix, x, i, bias):
        c, o, bank = self.config, self.ops, self.expert_bank
        topk = c.get_moe_config(i)[1]
        z = self._linear(prefix + ".gate", o.float(x)) / c.gate_temp
        scores = mx.sqrt(o.softplus(z))
        ids = o.topk(scores + bias, topk)
        weights = o.take(scores, ids)
        if c.norm_topk_prob and topk > 1:
            weights = weights / (weights.sum(-1, keepdims=True) + 1.0e-20)
        weights = weights * c.route_scale
        threshold = (
            bank.thresholds[i] if bank.thresholds is not None else bank.threshold
        )
        flags = weights > threshold if threshold is not None else None
        y = bank.forward_metal(i, x, ids, weights, flags)
        y = y + o.float(self._shared(prefix + ".shared_experts", x))
        return y.astype(x.dtype), mx.sum(flags) if flags is not None else mx.array(0)

    def _moe(self, prefix, x, i, image_mask):
        c, bank = self.config, self.expert_bank
        if self.ops.repro or i >= c.n_layers:
            return super()._moe(prefix, x, i, image_mask)
        bias = self.weights[prefix + ".gate.bias"]
        vl = self.weights.get(prefix + ".gate.bias_vl")
        if image_mask is not None and vl is not None:
            bias = mx.where(image_mask.reshape(-1, 1), vl, bias)
        flat = x.reshape(-1, c.dim)
        if x.shape[1] == 1 and i not in self.lru.sources:
            if i not in self._decode_ffn:
                self._decode_ffn[i] = mx.compile(
                    lambda v, b: self._ffn(prefix, v, i, b)
                )
            y, count = self._decode_ffn[i](flat, bias)
        else:
            y, count = self._ffn(prefix, flat, i, bias)
        bank.routed += len(flat) * c.get_moe_config(i)[1]
        if bank.threshold is not None:
            bank.pending_expansions[i] = bank.pending_expansions.get(i, 0) + count
        return y.reshape(x.shape)

    def close(self):
        if not self.ops.repro:
            self._decode_ffn.clear()
        super().close()

    def decode_dense(self, name, rows):
        p = self.dense[name]
        return decode_rows(
            self.weights[name + ".codes"][rows],
            self.weights[name + ".scales"][rows],
            p["shape"][-1],
            p["rate"],
            0,
            self.expert_bank.tables[p["rate"]],
            self.expert_bank.tables,
        )

    @staticmethod
    def _copy_tensor(x):
        # MLX arrays have value semantics, while the host token history is mutable.
        return x.copy() if isinstance(x, np.ndarray) else mx.array(x)

    def snapshot_state(self, hidden=None, *, copy=True):
        snap = super().snapshot_state(hidden, copy=copy)
        if copy:
            # An unevaluated one-row compression tail can pin a whole prefill
            # chunk. Materialize all copies together before charging their bytes.
            arrays = [v.data if isinstance(v, arch._Cache) else v for v in snap.cache.values()]
            mx.eval(arrays, snap.hidden)
        return snap

    def _rewind_tail(self, end):
        self.position = end

    def _draft(self, token, hidden, start, k):
        c = self.config
        ids = [[token] + [c.dspark_noise_token_id] * (c.dspark_block_size - 1)]
        x, pre = self._expand(self._embed(ids))
        main = self._norm("mtp.0.main_norm", self._linear("mtp.0.main_proj", hidden))
        for j in range(c.n_mtp_layers):
            prefix = f"mtp.{j}"
            x, pre = self._block(prefix, x, pre, start, c.n_layers + j, {}, main_x=main)
        if not start:
            return
        x = self._norm(prefix + ".norm", self._collapse(x, pre))
        logits = self._linear("head", x.astype(mx.float32))
        out = [token]
        for j in range(k):
            e = self.weights[prefix + ".markov_head.embed.weight"][
                out[-1] : out[-1] + 1
            ]
            correction = self._linear(
                prefix + ".markov_head.head", e.astype(mx.float32)
            )
            out.append(int(mx.argmax(logits[:, j] + correction)))
        return out

    def _stream_ids(self, ids, count, temperature, top_p, seed, verify_k, visual, top_k=0):
        rng = np.random.default_rng(seed & ((1 << 64) - 1))

        def sample(row):
            if not temperature or not top_p or top_k == 1:
                return int(mx.argmax(row))
            logits = row.astype(mx.float32).reshape(-1)
            if 0 < top_k < logits.size:
                indices = mx.argpartition(-logits, top_k - 1)[:top_k]
                logits = mx.put_along_axis(mx.full(logits.shape, -mx.inf), indices, logits[indices], axis=-1)
            scaled = (logits - mx.max(logits)) / max(temperature, 2.0**-126)
            p = np.asarray(mx.softmax(scaled)).astype(np.float64)
            if top_p < 1:
                order = np.argsort(-p)
                p[order[np.cumsum(p[order]) - p[order] >= top_p]] = 0
            return int(rng.choice(len(p), p=p / p.sum()))

        spec = (
            self.has_drafter
            and count > 2
            and len(ids) + count + self.config.dspark_block_size
            < self.config.max_seq_len
        )
        logits, hidden = runtime.generation_prefill(self, ids, visual, spec)
        if not spec:
            token = sample(logits)
            yield token
            for _ in range(1, count):
                token = sample(self.decode([token]))
                yield token
            return
        token = sample(logits)
        yield token
        self._draft(token, hidden, 0, 0)
        start = self.position
        logits, hidden = self([token], start, return_hidden=True)
        token = sample(logits)
        yield token
        self.proposed = self.accepted = self.checks = 0
        remaining = count - 2
        while remaining:
            k = min(verify_k, self.config.dspark_block_size, remaining - 1)
            draft = self._draft(token, hidden, start, k)
            start = self.position
            target, hidden = self.verify_block([draft])
            self.checks += 1
            self.proposed += k
            # Draw from the target's distribution once per committed position.
            # The proposed suffix only saves work when these draws agree.
            block = []
            for j in range(k + 1):
                token = sample(target[0, j])
                block.append(token)
                if j == k or token != draft[j + 1]:
                    break
                self.accepted += 1
            self.commit_verified(len(block))
            hidden = hidden[:, : len(block)]
            remaining -= len(block)
            yield from block

    def __call__(self, input_ids, start_pos=0, **kwargs):
        return self._run(input_ids, start_pos, **kwargs)

    forward = __call__
    sync = staticmethod(mx.eval)

    def telemetry(self):
        return dict(
            super().telemetry(),
            mlx_peak_gb=mx.get_peak_memory() / 1.0e9,
            phys_footprint_gb=_footprint(),
        )

    def merge_image_embeddings(self, images, h):
        from .vision import encode_image

        for i, sample in enumerate(images):
            for image in sample:
                for j, key in enumerate(
                    ("image_start", None, "image_newline", "image_end")
                ):
                    rows = (
                        encode_image(self.vision, self.config, image)
                        if key is None
                        else self.vision[key]
                    )
                    at = mx.array(
                        np.flatnonzero(image.types == j) + image.start, mx.int32
                    )
                    h[i, at] = rows.astype(h.dtype)


def load_deepseek_v41(source, **options):
    """Open a tier from disk, the release catalog or Hugging Face."""
    from deepseek_v41.bundle import open_runtime

    return open_runtime(MLXRuntime, source, **options)


def companions(root, manifest, config, **options):
    """Open the embedding and Engram stores using this backend's row decoder."""
    paths = resolve_companions(root, {**manifest, "config": vars(config)}, **options)
    return open_stores(paths, manifest, config, disk_stores)
