"""Resident Qwen4 decode and speculative verification on Metal 4.

Keep MLX as the owner of packed weights and the public cache. A plan lowers
the model once per width and attention algorithm. Only activation, cache,
position and output addresses change between submissions. The installed
metallib supplies reductions whose order is observable in greedy decoding.
Its entry points and buffer layouts are specific to this MLX build.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import math
import os
import platform
import re
import subprocess
import sys
import threading
import weakref
from functools import cache
from pathlib import Path

import mlx.core as mx
import numpy as np


@cache
def _library():
    src = Path(__file__).with_name("_metal4_qwen4.mm")
    if sys.platform != "darwin" or platform.machine() != "arm64" or not src.exists():
        return None
    key = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    root = Path.home() / ".cache" / "lookatmyquant" / "metal4"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"libqwen4_{key}.dylib"
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        try:
            subprocess.run(
                [
                    "xcrun",
                    "clang++",
                    "-std=c++20",
                    "-O3",
                    "-fobjc-arc",
                    "-framework",
                    "Metal",
                    "-framework",
                    "Foundation",
                    "-shared",
                    str(src),
                    "-o",
                    str(tmp),
                ],
                check=True,
                capture_output=True,
            )
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    lib = ct.CDLL(str(path))
    ptr, i, char = ct.c_void_p, ct.c_int, ct.c_char_p
    for name, output, args in [
        ("create", ptr, [char]),
        ("destroy", None, [ptr]),
        ("error", char, [ptr]),
        ("gpu_ms", ct.c_double, [ptr]),
        ("submissions", ct.c_uint64, [ptr]),
        ("resident_commits", ct.c_uint64, [ptr]),
        ("transient_commits", ct.c_uint64, [ptr]),
        ("external", ct.c_uint64, [ptr]),
        ("pooled", ct.c_uint64, [ptr]),
        ("is_slice", i, [ptr, ptr, ct.c_size_t]),
        ("weight", i, [ptr, ptr]),
        ("buffer", i, [ptr, ct.c_size_t, ptr]),
        ("upload", i, [ptr, i, ptr, ct.c_size_t]),
        ("output", ptr, [ptr, i, ptr, i]),
        ("release", None, [ptr]),
        ("pipeline", i, [ptr, char, char, ptr, i]),
        ("plan", i, [ptr, i]),
        ("op", i, [ptr, i, i, ptr, ptr, i, i]),
        ("stage", i, [ptr, i, ptr, i]),
        ("run", i, [ptr, i, ptr, i]),
        ("wait", i, [ptr, i]),
    ]:
        fn = getattr(lib, "q4_" + name)
        fn.argtypes, fn.restype = args, output
    return lib


# Bind independent call prototypes. Changing ctypes.pythonapi function
# signatures in place can break a second DLPack consumer in the process.
_get_pointer = ct.PYFUNCTYPE(ct.c_void_p, ct.py_object, ct.c_char_p)(("PyCapsule_GetPointer", ct.pythonapi))
_capsule = ct.PYFUNCTYPE(ct.py_object, ct.c_void_p, ct.c_char_p, ct.c_void_p)(("PyCapsule_New", ct.pythonapi))
_valid = ct.PYFUNCTYPE(ct.c_int, ct.py_object, ct.c_char_p)(("PyCapsule_IsValid", ct.pythonapi))


def _pointer(d):
    return _get_pointer(d, b"dltensor")


_HEADER = """#include <metal_stdlib>
using namespace metal;
using float16_t = half;
using float32_t = float;
template <typename T> struct Q4Slot { T address; };
"""


def _indirect_source(name, src, slots):
    """Adapt the pointer arguments of a Qwen4 or exported MLX kernel, keeping its body intact."""
    start = src.index(f"void {name}(")
    end = src.index("{", start)
    args = src[start:end]
    # The hand-written epilogues use IN/ARG. MLX emits the expanded declarations.
    args = re.sub(
        r"(IN|ARG)\((\w+),(\w+),(\d+)\)",
        lambda m: ("const " if m[1] == "IN" else "") + f"device {m[2]}* {m[3]} [[buffer({m[4]})]]",
        args,
    )
    loads = {}

    def indirect(m):
        typ, arg, index = m.groups()
        if int(index) not in slots:
            return m[0]
        loads[int(index)] = f"auto {arg} = slot_{arg}.address;"
        return f"constant Q4Slot<{typ}>& slot_{arg} [[buffer({index})]]"

    args = re.sub(r"((?:const )?device \w+\s*\*)\s*(\w+)\s*\[\[buffer\((\d+)\)\]\]", indirect, args)
    if loads.keys() != set(slots):
        raise ValueError(f"Unexpected indirect arguments for {name}")
    return src[:start] + args + "{\n" + "\n".join(loads.values()) + "\n" + src[end + 1 :]


class Device:
    """Metal objects shared by all widths. Never retain the model or its caches."""

    def __init__(self):
        self.lib = _library()
        if not self.lib:
            raise RuntimeError("Qwen4 Metal 4 bridge unavailable")
        path = Path(mx.__file__).parent / "lib" / "mlx.metallib"
        headers = path.parent.parent / "include/mlx/backend/metal/kernels"
        self.header = (
            _HEADER + (headers / "bf16.h").read_text() + "\n" + (headers / "bf16_math.h").read_text() + "\n"
        )
        self.handle = self.lib.q4_create(os.fsencode(path))
        if not self.handle:
            raise RuntimeError("Qwen4 requires Metal 4 and the MLX Metal library")
        self._destroy = weakref.finalize(self, self.lib.q4_destroy, self.handle)
        self.weights = {}
        self.constants = {}
        self.scratch = {}
        self.pipelines = {}
        self.kernels = {}
        # Each dependent draft has its own Step. All plans share this storage
        # under the runner lock, including the GPU-written proposal tokens.
        self.steps = [self.control(12) for _ in range(3)]
        self.tokens, self.token_ids = self.control(4)

    def control(self, size):
        x = mx.array([0] * size, mx.uint32)
        return self.weight(x), np.asarray(x)

    def close(self):
        if self.handle:
            self._destroy()
            self.handle = None
            self.weights.clear()
            self.steps.clear()
            self.token_ids = None
            self.scratch.clear()
            self.constants.clear()
            self.pipelines.clear()
            self.kernels.clear()

    def check(self, status):
        if status < 0:
            raise RuntimeError(self.lib.q4_error(self.handle).decode())
        return status

    @property
    def submissions(self):
        return self.lib.q4_submissions(self.handle) if self.handle else 0

    @property
    def gpu_ms(self):
        return self.lib.q4_gpu_ms(self.handle) if self.handle else 0

    def residency(self):
        return {
            key: getattr(self.lib, "q4_" + key)(self.handle) if self.handle else 0
            for key in ("resident_commits", "transient_commits", "external", "pooled")
        }

    def output(self, shape, bits=16):
        dims = (ct.c_int64 * len(shape))(*shape)
        t = self.lib.q4_output(self.handle, len(dims), dims, bits)
        if not t:
            raise MemoryError("Qwen4 output allocation failed")
        capsule = _capsule(t, b"dltensor", None)
        try:
            return mx.from_dlpack(capsule, copy=False)
        except Exception:
            if _valid(capsule, b"dltensor"):
                self.lib.q4_release(t)
            raise

    def weight(self, x):
        k = id(x)
        if k not in self.weights:
            y = mx.contiguous(x)
            d = y.__dlpack__(copy=False)
            idx = self.check(self.lib.q4_weight(self.handle, _pointer(d)))
            self.weights[k] = (idx, x, y)
        return self.weights[k][0]

    def const(self, *values):
        raw = np.asarray(values, dtype=np.int32).tobytes()
        if raw not in self.constants:
            self.constants[raw] = self.check(self.lib.q4_buffer(self.handle, len(raw), raw))
        return self.constants[raw]

    def temp(self, name, size):
        key = name, size
        if key not in self.scratch:
            self.scratch[key] = self.check(self.lib.q4_buffer(self.handle, size, None))
        return self.scratch[key]

    def pipeline(self, name, src=None, fc=(), *, indirect=()):
        key = name, fc, indirect
        if key not in self.pipelines:
            if indirect:
                src = _indirect_source(name, src, indirect)
            params = (ct.c_int * (2 * len(fc)))(*(n for pair in fc for n in pair))
            source = (self.header + src).encode() if src is not None else None
            self.pipelines[key] = self.check(
                self.lib.q4_pipeline(self.handle, name.encode(), source, params, len(fc))
            )
        return self.pipelines[key]


class Plan:
    """A width-specific list of pipeline states and argument bindings."""

    draft = False

    def __init__(self, device):
        self.device = device
        self.index = device.check(device.lib.q4_plan(device.handle, self.draft))
        self.inputs = {}
        self.dispatches = 0

    def dynamic(self, name):
        return self.inputs.setdefault(name, -len(self.inputs) - 1)

    def emit(self, kernel, bindings, grid, threads=256, *, groups=False, barrier=True):
        def xyz(dim):
            return (dim, 1, 1) if isinstance(dim, int) else dim

        refs = []
        for v in bindings:
            if isinstance(v, mx.array):
                v = self.device.weight(v)
            refs.extend(v if isinstance(v, tuple) else (v, 0))
        source = isinstance(kernel, tuple)
        if source:
            slots = tuple(i for i, slot in enumerate(refs[::2]) if slot < 0)
            kernel = self.device.pipeline(*kernel, indirect=slots)
        layout = (ct.c_uint32 * 9)(*xyz(grid), *xyz(threads), groups, barrier and self.dispatches > 0, source)
        args = (ct.c_int32 * len(refs))(*refs)
        self.device.check(
            self.device.lib.q4_op(
                self.device.handle, self.index, kernel, layout, args, len(bindings), len(self.inputs)
            )
        )
        self.dispatches += 1

    def bind(self, arrays, *, stage=False):
        inputs = [arrays[k] for k in self.inputs]
        mx.eval(inputs)
        caps = [v.__dlpack__(copy=False) for v in inputs]
        pointers = (ct.c_void_p * len(inputs))(*map(_pointer, caps))
        d = self.device
        if stage and d.check(d.lib.q4_stage(d.handle, self.index, pointers, len(inputs))):
            pointers = None
        return caps, pointers

    def run(self, arrays, prepare_next=None, bindings=None):
        d = self.device
        caps, pointers = bindings or self.bind(arrays)
        # Keep the capsules alive through the wait. A positive result names
        # a strided input, before any GPU work has been submitted.
        last = 0
        while status := d.check(d.lib.q4_run(d.handle, self.index, pointers, len(caps))):
            if status <= last:
                raise ValueError("Could not materialize a contiguous Metal input")
            last = status
            key = tuple(self.inputs)[status - 1]
            value = arrays[key] = mx.contiguous(arrays[key])
            caps[status - 1] = value.__dlpack__(copy=False)
            pointers[status - 1] = _pointer(caps[status - 1])
        try:
            if prepare_next is not None:
                prepare_next()
        finally:
            d.check(d.lib.q4_wait(d.handle, self.index))

    def custom(self, key, build, bindings, *, shapes=None, barrier=True):
        # Ask MLX for the existing specialized shader once, not its evaluated
        # output. This keeps the trellis sliding windows and reductions shared
        # with the fallback without copying any packed data through Python.
        d = self.device
        if key not in d.kernels:
            # Materialize lazy safetensors Load primitives before export_function traces build.
            arrays = [v for v in bindings if isinstance(v, mx.array)]
            if arrays:
                mx.eval(arrays)
            records = []
            mx.export_function(records.append, build, mx.zeros(1))
            (op,) = [r for r in records if r.get("name") == "CustomKernel"]
            name, src, *args = op["arguments"]
            grid, threads, info = args[:3], args[3:6], args[6]
            if len(bindings) != len(info) + len(op["outputs"]) or any(f[1] for f in info):
                raise ValueError(f"Unexpected signature for {name}")
            extra = []
            for i, (shape, _, ndim) in enumerate(info):
                dims = op["inputs"][i][1]
                if shape:
                    extra.append((i, d.const(*dims)))
                if ndim:
                    extra.append((i, d.const(len(dims))))
            constants = dict(next(r["constants"] for r in records if r["type"] == "constants"))
            params = {i: d.weight(constants[op["inputs"][i][0]]) for i, v in enumerate(bindings) if v is None}
            d.kernels[key] = ((name, src), grid, threads, extra, params)
        kernel, grid, threads, extra, params = d.kernels[key]
        for i, value in params.items():
            bindings[i] = value
        for i, value in reversed(extra):
            bindings.insert(i + 1, (shapes or {}).get(i, value))
        self.emit(kernel, bindings, grid, threads, barrier=barrier)


# One contiguous allocation per kind and rollback boundary. Expose layer
# slices to the regular cache without a copy or per-layer DLPack import.
_GDN = (("gdn_conv", (1, 3, 8192), mx.bfloat16), ("gdn_rec", (1, 32, 128, 128), mx.float32))


class DecodePlan(Plan):
    """Lower the packed projections once per token width, independent of position."""

    def __init__(self, device, width, attention=0):
        super().__init__(device)
        self.gdn_count = 0
        self.t = width
        self.attention = attention
        self.c = device.const
        self.params = device.steps[0][0]
        self.pipeline = device.pipeline
        self.ple_inputs = {}
        self.embed_slot = None

    def tmp(self, name, cols, size=2):
        return self.device.temp(name, self.t * cols * size)

    def op(self, name, args, grid, threads=256, *, barrier=True):
        from ._m4_kernels import SOURCE

        self.emit((name, SOURCE), args, grid, threads, barrier=barrier)

    def rot(self, x, signs, name="rot"):
        from .model import _rot_apply_vec

        t, n = self.t, signs.size
        dest = self.tmp(name, n)
        if n in (4096, 8192) and signs.dtype == mx.int8:
            tmp = self.tmp("rotation_tiles", n, 4)
            self.op("rot_tiles", [x, signs, tmp, self.c(n)], t * n // 4, 128)
            self.op("rot_finish", [tmp, dest, self.c(n)], t * 4096, 128)
            return dest
        self.custom(
            ("rot", t, signs.shape, signs.dtype),
            lambda _: _rot_apply_vec(mx.zeros((t, n), mx.bfloat16), signs, out_half=True),
            [x, signs, dest],
        )
        return dest

    def rotations(self, x, signs, name, *, barrier=True):
        from . import decode

        t, m = self.t, signs.shape[0]
        dest = self.tmp(name, m * 2048)
        self.custom(
            ("multi", t, m),
            lambda _: decode.rotate_inputs(mx.zeros((t, 2048), mx.bfloat16), signs),
            [x, signs, dest],
            barrier=barrier,
        )
        return dest

    def stage(self, stage, xr, name, *, barrier=True):
        t = self.t
        dest = self.tmp(name, stage.total_out, 4)
        key = ("dense", t, stage.n, stage.total_out, stage.fids, stage.n_mats, stage._matrix_luts)
        self.custom(
            key,
            lambda _: stage.matmul_rotated_f16(mx.zeros((stage.n_mats, t, stage.n), mx.float16), t),
            [xr, stage.codes, stage.scales, stage.levels, stage.dims, *stage._lut_args, None, dest],
            barrier=barrier,
        )
        return dest

    def linear(self, lin, x, name, *, cast=True):
        if lin.fmt == "q8":
            dest = self.tmp(name, lin.scales.shape[0])
            self.q8(lin, x, dest)
        else:
            y = self.stage(lin._stage, self.rot(x, lin.s_in), name + "_float")
            if not cast:
                return y
            dest = self.tmp(name, lin.m)
            self.op("cast_bf", [y, dest], self.t * lin.m)
        return dest

    def gemv(self, x, w, out, *, batched=False, barrier=True, rows=None):
        # Use the installed MLX pipelines, including its different reduction
        # trees for a single vector, multiple vectors and batched gate rows.
        t, (m, n) = rows or self.t, w.shape
        c = self.c
        zero = c(0, 0)
        if m == 1 and t == 1:
            dot = self.tmp("dot", 1, 4)
            self.emit(
                self.pipeline("dot_product_bfloat16_it32_tg512_sg16"),
                [x, w, dot, c(n)],
                512,
                512,
                barrier=barrier,
            )
            self.op("cast_bf", [dot, out], 1, 1)
            return
        if m == 1:
            w, x, m, t = x, w, t, 1
        if t > 1 and not batched:
            p = self.pipeline(f"gemv_wide_bfloat16_nv{t}_kl32", fc=((0, 0), (1, 0)))
            self.emit(
                p,
                [w, x, zero, out, c(n), c(m), c(t), c(n), c(n), zero, zero, c(1), c(1), zero, zero],
                (1, (m + 3) // 4, 1),
                (32, 4, 1),
                groups=True,
                barrier=barrier,
            )
            return
        tm = 1 if m < 4 else 4
        bm, bn = (1, 8) if m <= 64 or n == 8192 else ((8, 1) if m >= 8192 else (4, 1))
        dtype = "float32" if isinstance(w, mx.array) and w.dtype == mx.float32 else "bfloat16"
        p = self.pipeline(f"gemv_{dtype}_bm{bm}_bn{bn}_sm1_sn32_tm{tm}_tn4_nc0_axpby0")
        self.emit(
            p,
            [w, x, zero, out, c(n), c(m), c(n), zero, zero, c(1), c(t), c(n if t > 1 else 0, 0), zero],
            ((m + bm * tm - 1) // (bm * tm), 1, t),
            (32, bn, bm),
            groups=True,
            barrier=barrier,
        )

    def dense(self, x, w, name):
        # _dense_linear pads short multi-token inputs to 16 rows. Use the
        # identical thin GEMM for the special-token head and PLE value rows.
        m, n = w.shape
        if self.t == 1:
            out = self.tmp(name, m)
            self.gemv(x, w, out)
        else:
            padded = self.device.temp("padded", 16 * n * 2)
            self.op("pad", [x, padded, self.c(self.t * n)], 16 * n)
            out = self.device.temp(name, 16 * m * 2)
            cols = (m + 31) // 32
            args = self.c(16, m, n, n, n, m, cols, 1, 0, 0, 0, 0, 0, 0, 0, n // 256, 0, 0)
            p = self.pipeline(
                "steel_gemm_thin_nax_nt_bfloat16_um2_un2_sm1_sn1_ks4",
                fc=((100, 0), (110, 0), (200, 0), (201, int(m % 32 == 0)), (202, 1)),
            )
            self.emit(p, [padded, w, self.c(0), out, args], cols, 128, groups=True)
        return out

    def q8(self, lin, x, out):
        n, m = lin.n, lin.scales.shape[0]
        args = [lin.codes, lin.scales, lin.biases, x, out, self.c(n), self.c(m)]
        if self.t == 1:
            name = f"affine_qmv_fast_bfloat16_t_gs_64_b_8_batch_0_pr_{int(m % 8 != 0)}_hgs_0_r_4"
        else:
            name = f"affine_qmv_wide_bfloat16_t_gs_64_b_8_nv_{self.t}_kl_8_batch_0"
            args.append(self.c(self.t))
        self.emit(self.pipeline(name), args, (1, (m + 7) // 8, 1), (32, 2, 1), groups=True)

    def hc(self, hc, h, dest=None, *, prepared=False):
        from .model import _q4_hc_mix

        t = self.t
        norm = self.tmp("norm", 8192)
        mix = self.tmp("mix", 2048) if dest is None else dest
        if not prepared:
            self.op("norm", [h, hc.hc_norm, norm], t * 2048, 512)
        inj, mid = self.tmp("inject", 4), self.tmp("mid", 256)
        if hc.use_combine:
            if not hc._fast_q8 and (hc.down.fmt in ("lm6", "lm8") or (hc.down.fmt == "rtr5" and t == 1)):
                from ._m4_kernels import down_kernel

                stage = hc.down._stage
                down = self.tmp("hc_down_float", 256, 4)
                xr = self.rot(norm, hc.down.s_in)
                self.emit(
                    self.pipeline(*down_kernel(hc.down.fmt)),
                    [xr, stage.codes, stage.scales, stage.levels, down],
                    (256, t, 1),
                    256,
                    groups=True,
                )
            else:
                down = self.linear(hc.down, norm, "hc_down", cast=False)
            raw = self.tmp("raw_gate", 4)
            if not hc._fast_q8:
                self.gemv(norm, hc.block_inject, raw, barrier=False)
            self.op("hc_gate", [down, raw, mid, inj, self.c(260 if hc._fast_q8 else 256)], t * 256)
            up = self.linear(hc.up, mid, "hc_up", cast=False)
        else:
            down = self.tmp("final_down", 256)
            up = self.tmp("final_up", 8192)
            self.gemv(norm, hc._down_w, down)
            self.op("hc_gate", [down, inj, mid, inj, self.c(0)], t * 256)
            self.gemv(mid, hc._up_w, up)
        if hc.use_combine and not hc._fast_q8:
            self.op("hc_mix", [norm, up, mix], t * 2048)
        else:
            self.custom(
                ("mix", t),
                lambda _: _q4_hc_mix(
                    mx.zeros((t, 8192), mx.bfloat16), mx.zeros((t, 8192), mx.bfloat16), 2048
                ),
                [norm, up, mix],
            )
        return mix, inj

    def router(self, x, mlp, signs):
        from .model import _qwen4_softmax_top8_norm

        t = self.t
        rows = 1 if t == 1 else 8
        xf = self.device.temp("float_input", rows * 2048 * 4)
        shape = (t, 256) if t == 1 else (2, t, 256)
        scores = self.device.temp("scores", math.prod(shape) * 4)
        w = mlp.router_w
        gate = self.tmp("gate", 1)
        self.op("router_input", [x, xf, self.c(t * 2048)], rows * 2048)
        self.gemv(x, mlp.shared_gate_w, gate, barrier=False)
        xr = self.rotations(x, signs, "experts", barrier=False)
        if t == 1:
            self.gemv(xf, w, scores)
        else:
            from ._m4_kernels import ROUTER

            self.emit(self.pipeline("route", ROUTER), [xf, w, scores, self.c(t)], (16, 2, 1), 32, groups=True)
        shared = self.stage(mlp.shared_gu_fused.stage, xr, "shared_gu", barrier=False)
        ids, weights = self.tmp("ids", 8, 4), self.tmp("prob", 8, 4)
        self.custom(("top8", t), lambda _: _qwen4_softmax_top8_norm(mx.zeros(shape)), [scores, ids, weights])
        sh_in = self.swiglu(shared, mlp.shared_down.s_in, self.c(*([0] * t)), t, barrier=False)
        return ids, weights, gate, xr, sh_in

    def experts(self, mlp, x, mid, inj, out, signs=None):
        from . import decode

        t = self.t
        ids, weights, gate, xr, sh_in = self.router(x, mlp, mlp._joint_signs if signs is None else signs)
        plan = None
        if t > 1:
            plan = self.device.temp("route_plan", (16 * t + 1) * 4)
            self.custom(("plan", t), lambda _: decode.verify_plan(mx.zeros(t * 8, mx.uint32)), [ids, plan])
        sh = self.stage(mlp.shared_down._stage, sh_in, "shared_down")
        gu = self.expert(mlp._gu_side, (xr, 2 * t * 2048 * 2), ids, plan, 8, barrier=False)
        dn_in = self.swiglu(gu, mlp._dn_s_in_all, ids, 8 * t)
        dn = self.expert(mlp._dn_side, dn_in, ids, plan, 1, barrier=True)
        self.op("expert_sum", [dn, weights, sh, gate, mid, inj, out], t * 2048)

    def finish(self, layer, h, attn, inj, out, signs=None):
        mid = self.tmp("residual", 8192)
        self.op(
            "residual_norm",
            [h, attn, inj, layer.mlp_hc.hc_norm, mid, self.tmp("norm", 8192)],
            self.t * 2048,
            512,
        )
        x, inj = self.hc(layer.mlp_hc, mid, prepared=True)
        self.experts(layer.mlp, x, mid, inj, out, signs)

    def expert(self, side, x, ids, plan, divisor, *, barrier):
        from . import decode

        t, n, m = self.t, side.n_cols, side.m_rows
        y = self.tmp("routed", 8 * m, 4)

        def build(_):
            e = mx.zeros(8 * t, mx.uint32)
            a = mx.zeros((8 * t // divisor, n), mx.float16)
            p = mx.zeros(16 * t + 1, mx.uint32) if t > 1 else None
            if not side._periodic:
                return side(a, e, x_div=divisor)
            return decode.project(side, a, e, divisor, p)

        self.custom(
            ("expert", t, n, side.fids),
            build,
            [
                x,
                side.codes,
                side.scales,
                side._kern_fid,
                side.exp_code_off,
                side.exp_scale_off,
                *side._lut_args,
                plan if plan is not None else ids,
                None,
                y,
            ],
            barrier=barrier,
        )
        return y

    def swiglu(self, gu, signs, ids, slots, *, barrier=True):
        from . import decode

        out = self.device.temp(f"swiglu{slots}", slots * 512 * 2)
        if signs.dtype == mx.int8:
            self.op("swiglu512", [gu, signs, ids, out], slots * 512, 512, barrier=barrier)
            return out
        self.custom(
            ("silu", slots, signs.dtype),
            lambda _: decode.routed_swiglu(mx.zeros((slots, 1024)), signs, mx.zeros(slots, mx.uint32)),
            [gu, signs, ids, out],
            barrier=barrier,
        )
        return out

    def recurrent(self, layer, x):
        from . import gdn

        t, i = self.t, layer.layer_idx
        ab = self.tmp("ab", 64)
        self.gemv(x, layer.in_proj_ab, ab, batched=True)
        xr = self.rotations(x, layer.qkvz_fused.s_in_stack, "qkvz_rot")
        pair = self.stage(layer.qkvz_fused.stage, xr, "qkvz")
        qkv, z = self.tmp("qkv", 8192), self.tmp("z", 4096)
        self.op("qkvz", [pair, qkv, z], t * 12288)
        core = self.tmp("core", 4096)
        cs, state = self.dynamic(("gdn_conv", i)), self.dynamic(("gdn_rec", i))
        history = [
            (self.dynamic((k, "out", j)), self.gdn_count * math.prod(shape) * dtype.size)
            for k, shape, dtype in _GDN
            for j in range(t)
        ]
        self.gdn_count += 1

        def build(_):
            return gdn._kernel(t)(
                inputs=[
                    mx.zeros((1, t, 8192), mx.bfloat16),
                    mx.zeros((1, 3, 8192), mx.bfloat16),
                    layer.conv_w,
                    mx.zeros((1, t, 64), mx.bfloat16),
                    layer.A_exp_neg,
                    layer.dt_bias,
                    mx.zeros((1, 32, 128, 128)),
                    mx.zeros((1, t, 4096), mx.bfloat16),
                    layer.gdn_norm_w,
                ],
                template=[("T", t), ("HK", 16), ("HV", 32), ("SG", 32), ("ACT", mx.bfloat16)],
                grid=(32 * 1024, 1, 1),
                threadgroup=(1024, 1, 1),
                output_shapes=[(1, t, 4096)] + [(1, 3, 8192)] * t + [(1, 32, 128, 128)] * t,
                output_dtypes=[mx.bfloat16] * (t + 1) + [mx.float32] * t,
            )

        self.custom(
            ("gdn", t),
            build,
            [
                qkv,
                cs,
                layer.conv_w,
                ab,
                layer.A_exp_neg,
                layer.dt_bias,
                state,
                z,
                layer.gdn_norm_w,
                core,
                *history,
            ],
        )
        return self.linear(layer.out_proj, core, "gdn_out", cast=False)

    def ple(self, layer, h):
        i, t = layer.layer_idx, self.t
        cols = layer.cfg.ple_embed_dim
        host = mx.empty((t, cols), mx.float32, stream=mx.cpu)
        self.ple_inputs[i] = np.asarray(host)
        self.windows = np.arange(t)[:, None] + np.arange(2, -1, -1)
        emb = self.tmp("ple_embedding", cols)
        self.op("cast_bf", [host, emb], t * cols)
        key = self.linear(layer.ple_key_proj, emb, "ple_key")
        value = self.dense(emb, layer.ple_value_proj.codes, "ple_val")
        qn, kn, gv = (self.tmp(name, 8192) for name in ("qn", "kn", "gv"))
        self.op("norm", [h, layer.ple_norm_query, qn], t * 2048, 512)
        self.op("norm", [key, layer.ple_norm_key, kn], t * 2048, 512, barrier=False)
        self.op("ple_gate", [qn, kn, value, gv], t * 2048, 512)
        self.op("norm", [gv, layer.ple_norm_conv, kn], t * 2048, 512)
        out = self.tmp("after_ple", 8192)
        self.op(
            "ple_conv",
            [
                self.dynamic(("ple_conv", i)),
                kn,
                layer.ple_conv_w,
                gv,
                h,
                out,
                self.dynamic(("ple_history", i)),
            ],
            t * 8192,
        )
        return out

    def ple_input(self, layer, ids, cache):
        # Specialize compute_qwen4_ngram_ids_np for the supported bigram
        # and trigram heads. Only the middle token can mask the oldest one.
        eos = layer.cfg.eos_token_id
        prev = cache.ple_ctx.get(layer.layer_idx)
        if prev is None:
            prev = np.full((1, 2), eos, np.int64)
        hist = np.concatenate([prev, ids], axis=1, dtype=np.int64)
        grams = hist[0, self.windows]
        grams[grams[:, 1] == eos, 2] = eos
        mixed = np.bitwise_xor.accumulate(grams * layer.ple_mult, axis=1)
        rows = mixed[:, 1:, None] % layer.ple_vsizes.reshape(2, -1)
        rows = rows.reshape(1, self.t, -1) + layer.ple_offsets
        dest = self.ple_inputs[layer.layer_idx]
        dest[:] = layer.ple_reader.lookup_rows(rows).reshape(dest.shape)
        return hist

    def full(self, l, x, rings=None):
        t, i = self.t, l.layer_idx
        q = self.linear(l.q_proj, x, "q")
        kv = self.tmp("kv", 1024)
        iqk = self.tmp("iqk", 640)
        if rings is None:
            self.gemv(x, l.kv_weight, kv, barrier=False)
            rings = self.dynamic(("qsa_k_raw", i)), self.dynamic(("ring", i))
        else:
            self.gemv(x, l.mtp_kv[0], kv, barrier=False)
            self.gemv(x, l.mtp_kv[1], (kv, 512 * 2), barrier=False)
        self.gemv(x, l.idx_qk_w, iqk, barrier=False)
        cs, sn = self.dynamic("cos"), self.dynamic("sin")
        qn = self.tmp("qnorm", 4096)
        k, v = self.dynamic(("k_cache", i)), self.dynamic(("v_cache", i))
        self.op("qk_norm", [q, kv, l.q_norm, l.k_norm, cs, sn, self.params, qn, k, v], t * 18 * 32, 32)
        cmp = self.dynamic(("qsa_k_cmp", i))
        iq = self.tmp("iq", 512, 4)
        self.op(
            "indexer",
            [
                iqk,
                rings[0],
                l.idx_q_norm,
                l.idx_k_norm,
                cs,
                sn,
                self.params,
                rings[1],
                self.dynamic(("raw", i)),
                cmp,
                iq,
            ],
            (1 + 4 * t) * 32,
            32,
            barrier=False,
        )
        out = self.tmp("attn", 4096)
        if self.attention >= 512:
            self.sparse(qn, iq, cmp, k, v, out)
        else:
            self.sdpa(qn, k, v, out)
        y = self.tmp("attn_out", 4096)
        self.op("attn_gate", [out, q, y, self.params], t * 4096)
        return self.linear(l.o_proj, y, "o_proj", cast=False)

    def sdpa(self, q, k, v, out):
        t, blocks = self.t, self.attention
        fc = ((20, 0), (21, 0), (22, int(t > 1)), (23, 0), (24, 0), (25, 0))
        stride, seq = (self.params, 16), self.c(256, 0)
        params = [(self.params, 4), stride, seq, stride, seq, self.c(0x3D800000)]
        if not blocks:
            p = self.pipeline("sdpa_vector_bfloat16_t_256_256", fc=fc)
            self.emit(p, [q, k, v, out, self.c(8), *params], (16, t, 1), 1024, groups=True)
            return
        parts = [
            self.tmp("attn_" + name, 16 * blocks * n, 4) for name, n in (("acc", 256), ("sum", 1), ("max", 1))
        ]
        p = self.pipeline("sdpa_vector_2pass_1_bfloat16_t_256_256", fc=fc + ((26, blocks),))
        self.emit(p, [q, k, v, *parts, self.c(0), *params], (2, 1, blocks), (32, 8, t), groups=True)
        p = self.pipeline("sdpa_vector_2pass_2_bfloat16_t_256")
        self.emit(p, [*parts, out, self.c(blocks)], (16, t, 1), 1024, groups=True)

    def sparse(self, q, iq, cmp, k, v, out):
        from .model import _qsa_sparse_metal

        t, n = self.t, self.attention
        sel = self.tmp("selected", 512, 4)
        if n == 512:
            self.op("all_groups", [sel], 512 * t)
        else:
            keys = self.device.temp("group_keys", n * 128 * 4)
            self.op("group_keys", [cmp, self.params, keys], n * 128)
            scores = self.tmp("group_scores", 4 * n, 4)
            p = self.pipeline(
                "steel_gemm_fused_nax_nt_float32_float32_bm64_bn128_bk256_wm2_wn4",
                fc=((10, 0), (100, 0), (110, 0), (200, 0), (201, 1), (202, 0)),
            )
            args = self.c(4 * t, n, 128, 128, 128, n, n // 128, 1, 0, 0, 0, 0, 4 * t * n, 0, 2, 0, 1, 0)
            self.emit(p, [iq, keys, self.c(0), scores, args], 4 * n // 128, (32, 4, 2), groups=True)
            remaining, prev = n, self.c(0)
            while remaining >= 1024:
                dest = sel if remaining == 1024 else self.tmp("ranked", remaining // 2, 4)
                self.op(
                    "select_groups",
                    [scores, self.params, self.c(n), prev, self.c(remaining), dest],
                    t * remaining,
                    1024,
                )
                remaining, prev = remaining // 2, dest

        def build(_):
            q = mx.zeros((1, 16, t, 256), mx.bfloat16)
            sel = mx.zeros((1, t, 512), mx.uint32)
            kv = mx.zeros((1, 2, 64, 256), mx.bfloat16)
            return _qsa_sparse_metal(q, sel, [kv], [kv], 0, 4, 0)

        self.custom(("sparse", t), build, [q, sel, self.params, k, v, out], shapes={3: (self.params, 24)})

    def head(self, head, x, offset=0):
        special, packed = head._fast_groups
        w = special["bucket"]["dense"]
        first = self.dense(x, w, "special")
        xr = self.rotations(x, packed["s_in"], "head_rot")
        rest = self.stage(packed["stage"], xr, "head")
        self.op(
            "logits",
            [first, rest, head.inv_perm, (self.dynamic("out"), offset), self.c(head.V), self.c(w.shape[0])],
            self.t * head.V,
        )

    def embedding(self, dense, j, dest):
        table, order = dense
        self.op(
            "embedding",
            [
                table,
                self.c(0) if order is None else order,
                (self.device.tokens, j * 4),
                self.c(int(order is not None)),
                dest,
            ],
            2048,
        )

    def build(self, model):
        h = self.tmp("h", 8192)
        if _dense_embedding(model):
            # The streamed lookup's lazy BF16 cast would otherwise require
            # a separate MLX submission before the first native dispatch.
            embed = self.tmp("embedding", 2048)
            for j in range(self.t):
                self.embedding(model.embed._dense_gpu, j, (embed, j * 2048 * 2))
        else:
            embed = self.embed_slot = self.tmp("embed", 2048)
        self.op("four_streams", [embed, h], self.t * 8192)
        for layer in model.layers:
            if layer.has_ple:
                h = self.ple(layer, h)
            x, inj = self.hc(layer.attn_hc, h)
            attn = self.recurrent if layer.layer_type == "linear_attention" else self.full
            y = attn(layer, x)
            out = self.dynamic("wide") if layer is model.layers[-1] else self.tmp("h", 8192)
            self.finish(layer, h, y, inj, out)
            h = out
        # The installed dense head reads a direct pointer. Give MLX its
        # own hidden-state lease without tying the plan to that allocation.
        x, _ = self.hc(model.final_mixer, h)
        copy = """kernel void copy_hidden(const device bfloat* x [[buffer(0)]],
            device bfloat* y [[buffer(1)]], uint i [[thread_position_in_grid]]) { y[i] = x[i]; }"""
        self.emit(("copy_hidden", copy), [x, self.dynamic("hidden")], self.t * 2048)
        self.head(model.lm_head, x)


def _dense_embedding(model):
    dense = getattr(model.embed, "_dense_gpu", None)
    if dense is None:
        return False
    table, order = dense
    return (
        table.dtype == mx.bfloat16
        and table.shape == (model.lm_head.V, 2048)
        and (order is None or (order.dtype == mx.int32 and order.size == model.lm_head.V))
    )


def _step_data(host, start, length, cap, shift=0):
    # Layout of Step in _m4_kernels, including the 64-bit head stride and
    # the cache shape consumed by the installed SDPA and sparse kernels.
    host[:] = start, start + length, cap, length, cap * 256, 0, 1, 2, cap, 256, shift, 0


def _attention(end):
    # Match MLX's single-pass and two-pass SDPA reductions. Above the dense
    # budget, bucket the group scores so new positions reuse the same plan.
    if end < 1024:
        return 0
    if end <= 2048:
        return 64 if end == 1024 else 128
    return 1 << (end // 4 - 1).bit_length()


def _supported(model):
    from .model import Qwen4Config

    if (
        mx.__version__ != "0.32.4"
        or model.manifest.get("format") != "qwen4-packed-1"
        or model.is_split
        or model.kv_mode != "bf16"
    ):
        return False
    info = mx.device_info()
    if (
        info.get("architecture") != "applegpu_g17s"
        or info["memory_size"] < 48 * (1 << 30)
        or info["max_recommended_working_set_size"] - mx.get_active_memory() - mx.get_cache_memory()
        < 4 * (1 << 30)
    ):
        return False
    cfg = model.config
    # Only depth, vocabulary and position metadata may differ from 35B-A3B.
    default = Qwen4Config()
    variable = {
        "num_hidden_layers",
        "layer_types",
        "vocab_size",
        "ple_layer_ids",
        "eos_token_id",
        "max_position_embeddings",
        "rope_theta",
        "mtp_rope_theta",
        "mrope_section",
    }
    if any(getattr(cfg, k) != v for k, v in vars(default).items() if k not in variable):
        return False
    if not model.layers or model.lm_head.D != 2048 or model.lm_head.V != cfg.vocab_size:
        return False
    groups = model.lm_head._fast_groups
    if (
        [g["kind"] for g in groups] != ["single", "stage"]
        or groups[0]["bucket"]["fmt"] != "fp16"
        or groups[0]["bucket"]["dense"].dtype != mx.bfloat16
        or groups[1]["stage"].total_out < 256
        or groups[0]["bucket"]["dense"].shape != (cfg.vocab_size - groups[1]["stage"].total_out, 2048)
    ):
        return False
    if model.embed.D != 2048 or model.embed.V != cfg.vocab_size:
        return False
    for i, l in enumerate(model.layers):
        if (
            l.layer_idx != i
            or not l.mlp._fast_moe
            or not l.mlp._short_moe
            or l.mlp._joint_signs is None
            or l.mlp.is_split
            or l.mlp.shared_down._stage is None
        ):
            return False
        if l.has_ple and (
            l.ple_key_proj._stage is None
            or l.ple_value_proj.fmt != "fp16"
            or l.ple_value_proj.codes.dtype != mx.bfloat16
        ):
            return False
        if l.layer_type == "linear_attention":
            if not l.qkvz_fused.can_fuse or not l.out_proj._stage:
                return False
        elif (
            l.layer_type != "full_attention"
            or not hasattr(l, "kv_weight")
            or l.kv_weight.dtype != mx.bfloat16
            or not l.q_proj._stage
            or not l.o_proj._stage
        ):
            return False
        for hc in (l.attn_hc, l.mlp_hc):
            if not hc._fast_q8 and (hc.down._stage is None or hc.up._stage is None):
                return False
        for v in l.named_lora_targets().values():
            if isinstance(v, tuple):
                if v[1]:
                    return False
            elif (
                (v.fmt not in ("fp16", "q8") and (v._stage is None or v.s_in is None))
                or v.user_loras
                or v.lora_A is not None
                or v.train_lora is not None
                or v.row_scale is not None
                or v.s_out is not None
            ):
                return False
    return True


class Runner:
    """Serialize plans sharing scratch and host-writable controls on one queue."""

    def __init__(self, model):
        self.lock = threading.RLock()
        self.device = Device()
        self.plans = {}
        self.pending = self.bound = self.retired = self.verified = None
        self.draft_id = None
        self.gdn = [l.layer_idx for l in model.layers if l.layer_type == "linear_attention"]
        self.full = [l.layer_idx for l in model.layers if l.layer_type == "full_attention"]
        self.ple = [l.layer_idx for l in model.layers if l.has_ple]

    def close(self):
        with self.lock:
            self.pending = self.bound = self.retired = self.verified = None
            self.plans.clear()
            self.device.close()

    def prepare_outputs(self, t, vocab):
        # Lease the next step's outputs and form its views while the current
        # GPU work runs. Keep only one pending width across all attention plans.
        out = self.device.output
        a = {
            "out": out((1, t, vocab), 32),
            "wide": out((1, t, 8192)),
            "hidden": out((1, t, 2048)),
        }
        states, history = {}, {}
        for k, shape, dtype in _GDN:
            if not self.gdn:
                break
            frames = []
            for j in range(t):
                slab = a[k, "out", j] = out((len(self.gdn), *shape[1:]), dtype.size * 8)
                frames.append(mx.split(slab, len(self.gdn), axis=0))
            states[k] = dict(zip(self.gdn, frames[-1], strict=True))
            history[k + "_hist"] = {
                i: list(row) for i, row in zip(self.gdn, zip(*frames, strict=True), strict=True)
            }
        states["qsa_k_raw"] = {}
        for i in self.full:
            states["qsa_k_raw"][i] = a["ring", i] = out((1, 8, 128))
            a["raw", i] = out((1, t, 128))
        states["ple_conv"], history["ple_conv_hist"] = {}, {}
        for i in self.ple:
            hist = a["ple_history", i] = out((1, 9 + t, 8192))
            views = [hist[:, j + 1 : j + 10] for j in range(t)]
            history["ple_conv_hist"][i] = views
            states["ple_conv"][i] = views[-1]
        mx.eval(states, history)
        return t, a, states, history

    def bind_cache(self, c, a):
        cap = c.cap

        def state(k, i, shape, dtype=mx.bfloat16):
            value = getattr(c, k).get(i)
            if value is None:
                value = mx.zeros(shape, dtype)
            if value.shape != shape or value.dtype != dtype:
                raise ValueError(f"Unsupported cache for {k} at layer {i}")
            # A contiguous layer slice can have a nonzero DLPack offset.
            # mx.contiguous would copy the entire recurrent state layer by layer.
            a[k, i] = value

        for k, shape, dtype in _GDN:
            for i in self.gdn:
                state(k, i, shape, dtype)
        for i in self.full:
            # K/V and completed groups are append-only. Rewind only moves
            # the boundary. The raw ring has a separate lease for rollback.
            for k in ("k_cache", "v_cache", "qsa_k_cmp"):
                state(k, i, (1, cap // 4, 128) if k == "qsa_k_cmp" else (1, 2, cap, 256))
            state("qsa_k_raw", i, (1, 8, 128))
        for i in self.ple:
            state("ple_conv", i, (1, 9, 8192))

    def prepare_rewind(self, h):
        # Partial acceptance replaces the recurrent views and rebuilds the
        # raw rings lazily. Materialize those bindings during the next draft
        # only when its input is the accepted row of this verification.
        ref, wide = self.verified
        self.verified = None
        c = ref()
        plan, end, cap, expected, _ = self.bound
        if c is None or c.cap != cap:
            return
        pos = c.seen_tokens
        kept = pos - (end - plan.t)
        if not 0 < kept < plan.t:
            return
        view, base = h.__dlpack__(copy=False), wide.__dlpack__(copy=False)
        if not self.device.lib.q4_is_slice(_pointer(view), _pointer(base), (kept - 1) * h.nbytes):
            return
        future = self.pending[1]
        self.bind_cache(c, future)
        expected = {key: future[key] for key in expected}
        self.bound = plan, pos, cap, expected, plan.bind(future, stage=True)

    def step(self, model, c, ids, x, record):
        t = ids.shape[1]
        start, cap = c.seen_tokens, c.cap
        end = start + t
        key = (t, _attention(end))
        if key not in self.plans:
            plan = DecodePlan(self.device, *key)
            plan.build(model)
            self.plans[key] = plan

        plan = self.plans[key]
        if plan.embed_slot is None:
            if any(token < 0 or token >= model.lm_head.V for token in ids[0]):
                return None
            self.device.token_ids[:t] = ids[0]
        else:
            # Keep streamed or quantized lookup results out of the residency set.
            d = self.device
            capsule = x.__dlpack__(copy=False)
            d.check(d.lib.q4_upload(d.handle, plan.embed_slot, _pointer(capsule), x.nbytes))
        _step_data(self.device.steps[0][1], start, t, cap)
        if self.pending is None or self.pending[0] != t:
            self.pending = self.prepare_outputs(t, model.lm_head.V)
        _, a, states, history = self.pending
        self.pending = None

        bindings = None
        if self.bound is not None:
            previous, pos, capacity, expected, prepared = self.bound
            if (
                plan is previous
                and pos == start
                and cap == capacity
                and a["cos"] is model.cos_table
                and a["sin"] is model.sin_table
                and all(getattr(c, k).get(i) is v for (k, i), v in expected.items())
            ):
                bindings = prepared
        self.bound = self.verified = None
        if bindings is None:
            self.bind_cache(c, a)
            a.update(cos=model.cos_table, sin=model.sin_table)
            bindings = plan.bind(a)
        if record:
            history["qsa_raw_hist"] = {i: (a["qsa_k_raw", i], a["raw", i]) for i in self.full}
        states["ple_ctx"], history["ple_ctx_hist"] = {}, {}
        for i in self.ple:
            hist = plan.ple_input(model.layers[i], ids, c)
            states["ple_ctx"][i] = hist[:, t:].copy()
            if record:
                history["ple_ctx_hist"][i] = hist

        def prepare_next():
            # Release the previous submission's leases off the critical path.
            self.retired = a, bindings, history
            for k in ("k_cache", "v_cache", "qsa_k_cmp"):
                states[k] = {i: a[k, i] for i in self.full}
            self.pending = self.prepare_outputs(t, model.lm_head.V)
            future = self.pending[1]
            expected = {(k, i): v for k, group in states.items() if k != "ple_ctx" for i, v in group.items()}
            future.update(expected)
            future.update(cos=a["cos"], sin=a["sin"])
            self.bound = plan, end, cap, expected, plan.bind(future, stage=True)

        plan.run(a, prepare_next, bindings)
        for k, values in states.items():
            getattr(c, k).update(values)
        if record:
            for k, values in history.items():
                getattr(c, k).update(values)
            self.verified = weakref.ref(c), a["wide"]
        c.seen_tokens = end
        return a["out"], a["hidden"], a["wide"]


def _get_runner(model):
    if (
        os.getenv("LAMQ_DISABLE_NATIVE_M4") == "1"
        or model._native_m4_error is not None
        or model._training_mode
        or model.is_split
        or model.kv_mode != "bf16"
        or mx.default_device() != mx.gpu
    ):
        return None
    if model._native_m4 is None:
        if not _supported(model):
            model._native_m4_error = "Unsupported configuration"
            return None
        model._native_m4 = Runner(model)
    return model._native_m4


def _disable(model, exc):
    model._close_native_m4()
    model._native_m4_error = f"{type(exc).__name__}: {exc}"


def try_step(model, c, ids, x, record):
    if (
        c.kv_mode != "bf16"
        or c.gdn_tail
        or c.raw_ring != 8
        or c.cap > 1048576
        or c.seen_tokens < 0
        or c.seen_tokens + x.shape[1] > c.cap
        or ids.shape != x.shape[:2]
        or x.shape[-1] != 2048
        or x.dtype != mx.bfloat16
        or any(v.shape[-1] != 128 for v in c.qsa_k_raw.values() if v is not None)
    ):
        return None
    try:
        r = _get_runner(model)
        if r is not None:
            with r.lock:
                if r.device.handle:
                    return r.step(model, c, ids, x, record)
    except (OSError, RuntimeError, ValueError, MemoryError, subprocess.SubprocessError) as e:
        _disable(model, e)
    return None


class DraftPlan(DecodePlan):
    """Unroll dependent greedy proposals in a single submission."""

    draft = True

    def build_draft(self, d, widths):
        l = d.layer
        w = l.mlp
        signs = mx.concatenate([w.shared_gu_fused.s_in_stack, w.gu_s_in.reshape(1, 2048)])
        ids = self.device.tokens
        h = self.dynamic("input")
        ring = self.dynamic(("qsa_k_raw", 0))
        for j, width in enumerate(widths):
            self.params = self.device.steps[j][0]
            self.attention = width
            e, en, ep = (self.tmp(k, 2048) for k in ("embedding", "en", "ep"))
            hn, hp = (self.tmp(k, 8192) for k in ("hn", "hp"))
            self.embedding(d.embed._dense_gpu, j, e)
            self.op("norm", [h, d.norm_hidden, hn], 2048, 512, barrier=False)
            self.op("norm", [e, d.norm_embedding, en], 512, 512)
            self.gemv(hn, d.fc_hidden, hp, rows=4, barrier=False)
            self.gemv(en, d.fc_embedding, ep)
            residual = self.tmp("draft_fc", 8192)
            self.op("fc_sum", [ep, hp, residual], 8192)
            x, inj = self.hc(l.attn_hc, residual)
            dest = self.dynamic(("ring", 0)) if j == len(widths) - 1 else self.tmp("ring" + str(j), 8 * 256)
            y = self.full(l, x, (ring, dest))
            ring = dest
            h = self.dynamic("wide")
            self.finish(l, residual, y, inj, h, signs)
            x, _ = self.hc(d.final_mixer, h)
            offset = j * d.lm_head.V * 4
            self.head(d.lm_head, x, offset)
            self.op(
                "proposal",
                [(self.dynamic("out"), offset), self.c(d.lm_head.V), (ids, (j + 1) * 4)],
                1024,
                1024,
            )


def _draft(r, d, c, first, h, k):
    start = c.seen
    d.rotary._ensure_rope(start + k + 1)
    c.ensure_capacity(start + k, batch_size=1)
    cap = c.cap
    widths = tuple(_attention(start + j + 1) for j in range(k))
    key = ("draft", d._prefix_identity, widths)
    if key not in r.plans:
        plan = DraftPlan(r.device, 1)
        plan.build_draft(d, widths)
        r.plans[key] = plan
    out = r.device.output
    a = {
        "cos": d.rotary.cos_table,
        "sin": d.rotary.sin_table,
        "input": h,
        "wide": out((1, 1, 8192)),
        "out": out((1, k, d.lm_head.V), 32),
        ("ring", 0): out((1, 8, 256)),
    }
    r.device.token_ids[0] = first
    for j in range(k):
        _step_data(r.device.steps[j][1], start + j, 1, cap, shift=1)
    for name, shape in [
        ("k_cache", (1, 2, cap, 256)),
        ("v_cache", (1, 2, cap, 256)),
        ("qsa_k_cmp", (1, cap // 4, 128)),
        ("qsa_k_raw", (1, 8, 256)),
        ("raw", (1, cap, 256)),
    ]:
        value = c.raw_history if name == "raw" else getattr(c, name).get(0)
        if value is None:
            value = mx.zeros(shape, mx.bfloat16)
        if value.shape != shape or value.dtype != mx.bfloat16:
            return None
        a[name, 0] = value
    prepare = (lambda: r.prepare_rewind(h)) if r.verified else None
    r.plans[key].run(a, prepare)
    for name in ("k_cache", "v_cache", "qsa_k_cmp"):
        getattr(c, name)[0] = a[name, 0]
    c.raw_history = a["raw", 0]
    c.qsa_k_raw[0] = a["ring", 0]
    c.seen_tokens = start + k
    c.last_hidden = None
    return r.device.token_ids[1 : k + 1].tolist(), a["out"], a["wide"]


def _supported_draft(d):
    l = d.layer
    m = l.mlp
    if (
        not hasattr(l, "mtp_kv")
        or not m._fast_moe
        or m._gu_s_out_all is not None
        or m._dn_s_out_all is not None
        or not m.shared_gu_fused.can_fuse
        or m.shared_down._stage is None
        or any(side.has_nvfp4 for side in (m._gu_side, m._dn_side))
    ):
        return False
    if not all(
        p._stage is not None
        and p.s_in is not None
        and p.s_out is None
        and p.lora_A is None
        and not p.user_loras
        and p.row_scale is None
        for p in l.named_lora_targets().values()
    ):
        return False
    weights = [
        d.norm_embedding,
        d.norm_hidden,
        d.fc_embedding,
        d.fc_hidden,
        *l.mtp_kv,
        l.q_norm,
        l.k_norm,
        l.idx_qk_w,
        l.idx_q_norm,
        l.idx_k_norm,
        m.shared_gate_w,
        d.final_mixer._down_w,
        d.final_mixer._up_w,
        d.final_mixer.hc_norm,
    ]
    for hc in (l.attn_hc, l.mlp_hc):
        weights.extend([hc.hc_norm, hc.block_inject])
    return all(w.dtype == mx.bfloat16 for w in weights)


def try_draft(model, d, c, first, h, k):
    from .model import mlx_router_assignments
    from .mtp import Qwen4NativeMTPMLX

    if (
        type(d) is not Qwen4NativeMTPMLX
        or "step" in vars(d)
        or not 1 <= k <= 3
        or d.lm_head is not model.lm_head
        or d.embed is not model.embed
        or c.rope_delta
        or c.seen + k > 1048576
        or not 0 <= first < d.lm_head.V
        or h.shape != (1, 1, 8192)
        or h.dtype != mx.bfloat16
        or mlx_router_assignments.get() is not None
    ):
        return None
    if not _dense_embedding(d):
        return None
    try:
        r = _get_runner(model)
        if r is None:
            return None
        with r.lock:
            if not r.device.handle:
                return None
            if r.draft_id is None:
                r.draft_id = d._prefix_identity if _supported_draft(d) else False
            if r.draft_id == d._prefix_identity:
                return _draft(r, d, c, first, h, k)
    except (OSError, RuntimeError, ValueError, MemoryError, subprocess.SubprocessError) as e:
        _disable(model, e)
    return None
