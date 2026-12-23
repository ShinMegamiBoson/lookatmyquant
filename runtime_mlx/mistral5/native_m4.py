"""Resident Nano decode on Metal 4.

MLX owns the packed weights and public cache. Plans borrow their Metal
addresses through DLPack. Results are leased to MLX, so a forked cache may
outlive both the command buffer and the model. Each plan is a dependency-ordered list for one compute encoder.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import math
import os
import platform
import subprocess
import sys
import threading
import weakref
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from typing import NamedTuple

import mlx.core as mx
import numpy as np

from . import FORMATS, PERIODS
from . import metal_kernels as metal

BF, F, U = mx.bfloat16, mx.float32, mx.uint32
_TYPES = {
    BF: "bfloat",
    F: "float",
    mx.float16: "half",
    U: "uint",
    mx.uint8: "uchar",
    mx.int32: "int",
}


@cache
def _library():
    src = Path(__file__).with_name("_metal4_mistral5.mm")
    key = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    root = Path.home() / ".cache" / "lookatmyquant" / "metal4"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"libmistral5_{key}.dylib"
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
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
    p, i, s = ct.c_void_p, ct.c_int, ct.c_char_p
    for name, output, args in [
        ("create", p, [s]),
        ("destroy", None, [p]),
        ("error", s, [p]),
        ("gpu_ms", ct.c_double, [p]),
        ("submissions", ct.c_uint64, [p]),
        ("output", p, [p, i, p, i, p, ct.c_size_t, p]),
        ("resident_commits", ct.c_uint64, [p]),
        ("transient_commits", ct.c_uint64, [p]),
        ("external", ct.c_uint64, [p]),
        ("pooled", ct.c_uint64, [p]),
        ("release", None, [p]),
        ("weight", i, [p, p]),
        ("buffer", i, [p, ct.c_size_t, p]),
        ("pipeline", i, [p, s, s, i]),
        ("plan", i, [p, i]),
        ("op", i, [p, i, i, p, p, i]),
        ("wait", i, [p, i]),
        ("stage", i, [p, i, p, i]),
        ("run", i, [p, i, p, i]),
    ]:
        fn = getattr(lib, "m5_" + name)
        fn.argtypes, fn.restype = args, output
    return lib


_pointer = ct.PYFUNCTYPE(ct.c_void_p, ct.py_object, ct.c_char_p)(
    ("PyCapsule_GetPointer", ct.pythonapi)
)


_capsule = ct.PYFUNCTYPE(ct.py_object, ct.c_void_p, ct.c_char_p, ct.c_void_p)(
    ("PyCapsule_New", ct.pythonapi)
)
_valid = ct.PYFUNCTYPE(ct.c_int, ct.py_object, ct.c_char_p)(
    ("PyCapsule_IsValid", ct.pythonapi)
)


class Ref(NamedTuple):
    slot: int
    dtype: mx.Dtype
    offset: int = 0

    def at(self, elements):
        return Ref(self.slot, self.dtype, self.offset + elements * self.dtype.size)


class Binding:
    """Keep a DLPack view alive for exactly the lifetime of its cache entry."""

    __slots__ = ("capsule", "ptr", "value")

    def __init__(self, value):
        self.value = value
        self.capsule = value.__dlpack__(copy=False)
        self.ptr = _pointer(self.capsule, b"dltensor")


class BoundCache(NamedTuple):
    # A runner-specific token avoids keeping a closed device alive in a
    # ModelState and prevents reusing a different model's validated shapes.
    owner: object
    capacity: int
    views: dict
    ticket: object | None = None


class Device:
    def __init__(self, dim):
        self.lib = _library()
        root = Path(mx.__file__).parent
        self.header = "#include <metal_stdlib>\nusing namespace metal;\nusing float16_t = half;\nusing bfloat16_t = bfloat;\n"
        # MLX supplies log1p to custom kernels. GDP only calls it on [0,1].
        self.header += "inline float log1p(float x){float y=1.f+x;return y==1.f?x:x*(log(y)/(y-1.f));}\n"
        self.fp8 = (root / "include/mlx/backend/metal/kernels/fp8.h").read_text()
        self.handle = self.lib.m5_create(os.fsencode(root / "lib/mlx.metallib"))
        if not self.handle:
            raise RuntimeError("Metal 4 or MLX shader library unavailable")
        self._destroy = weakref.finalize(self, self.lib.m5_destroy, self.handle)
        # Shared command parameters: four cursors, four input/output token
        # slots and up to three accepted tokens. Protected by the runner lock.
        self.weights = {}
        control = mx.array([0] * 16, U)
        self.host = np.asarray(control)
        self.control = self.weight(control)
        # Host embeddings are already bytes. Write them directly into a
        # stable resident input without creating an MLX tensor per call.
        x = mx.empty((4, dim), mx.uint16, stream=mx.cpu)
        self.input_bytes = memoryview(np.asarray(x)).cast("B")
        self.embedding = self.weight(mx.view(x, BF, stream=mx.cpu))
        self.constants = {}
        self.scratch = {}
        self.pipelines = {}

    def close(self):
        self._destroy()
        self.handle = None
        self.input_bytes = None
        self.host = None
        self.weights.clear()
        self.constants.clear()
        self.scratch.clear()
        self.pipelines.clear()

    def check(self, status):
        if status < 0:
            raise RuntimeError(self.lib.m5_error(self.handle).decode())
        return status

    @property
    def submissions(self):
        return self.lib.m5_submissions(self.handle) if self.handle else 0

    @property
    def gpu_ms(self):
        return self.lib.m5_gpu_ms(self.handle) if self.handle else 0

    def residency(self):
        return {
            key: getattr(self.lib, "m5_" + key)(self.handle) if self.handle else 0
            for key in ("resident_commits", "transient_commits", "external", "pooled")
        }

    def output(self, shape, dtype=BF, *, clone=None, prefix=None, frames=False):
        dims = (ct.c_int64 * len(shape))(*shape)
        cap = clone.__dlpack__(copy=False) if clone is not None else None
        ptr = _pointer(cap, b"dltensor") if cap is not None else None
        views = (ct.c_void_p * shape[0])() if frames else ()
        t = self.lib.m5_output(
            self.handle,
            len(dims),
            dims,
            dtype.size * 8,
            ptr,
            -1 if prefix is None else prefix * shape[-1] * dtype.size,
            views if frames else None,
        )
        if not t:
            raise MemoryError("Mistral 5 output allocation failed")
        used = 0
        try:
            value = Binding(self._import(t))
            if not frames:
                return value
            aliases = []
            for view in views:
                used += 1
                aliases.append(Binding(self._import(view)))
            return value, aliases
        finally:
            for view in views[used:]:
                self.lib.m5_release(view)

    def _import(self, t):
        capsule = _capsule(t, b"dltensor", None)
        try:
            return mx.from_dlpack(capsule, copy=False)
        except Exception:
            if _valid(capsule, b"dltensor"):
                self.lib.m5_release(t)
            raise

    def weight(self, x):
        if isinstance(x, Ref):
            return x
        key = id(x)
        if key not in self.weights:
            # Never materialize a second packed slab for a non-contiguous view.
            cap = x.__dlpack__(copy=False)
            slot = self.check(
                self.lib.m5_weight(self.handle, _pointer(cap, b"dltensor"))
            )
            self.weights[key] = Ref(slot, x.dtype), x
        return self.weights[key][0]

    def const(self, *values):
        data = np.asarray(
            values, dtype=np.float32 if isinstance(values[0], float) else np.uint32
        )
        raw = data.tobytes()
        if raw not in self.constants:
            self.constants[raw] = self.check(
                self.lib.m5_buffer(self.handle, len(raw), raw)
            )
        return Ref(self.constants[raw], U)

    def temp(self, index, size, dtype):
        key = index, size
        if key not in self.scratch:
            self.scratch[key] = self.check(self.lib.m5_buffer(self.handle, size, None))
        return Ref(self.scratch[key], dtype)

    def pipeline(self, name, source=None, fast=False):
        key = name, source, fast
        if key not in self.pipelines:
            code = (self.header + source).encode() if source else None
            self.pipelines[key] = self.check(
                self.lib.m5_pipeline(self.handle, name.encode(), code, fast)
            )
        return self.pipelines[key]


class Plan:
    def __init__(self, device, c, t):
        self.device, self.c, self.t = device, c, t
        self.const = device.const
        self.inputs = {}
        self.control = device.control
        self.pending = None
        self.ticket = None
        self.scratch = Counter()
        self.live = None
        self.stages = defaultdict(list)
        self.cache = {}
        self.reads = defaultdict(int)
        self.writes = defaultdict(int)

    def dynamic(self, name, dtype=BF):
        return self.inputs.setdefault(name, Ref(-1 - len(self.inputs), dtype))

    def tmp(self, n, dtype=BF):
        size = n * dtype.size
        self.scratch[size] += 1
        ref = self.device.temp(self.scratch[size], size, dtype)
        if ref.slot == self.live:
            return self.tmp(n, dtype)
        return ref

    def emit(
        self,
        pipeline,
        args,
        grid,
        threads=256,
        *,
        outputs=1,
        groups=False,
        out_index=None,
    ):
        # A device barrier is needed only between dependent dispatches. Track
        # scratch reuse as well as data dependencies (including write after read).
        args = [self.device.weight(v) for v in args]
        i = len(args) - outputs if out_index is None else out_index
        src, dst = args[:i] + args[i + outputs :], args[i : i + outputs]
        stage = max(
            [self.writes[a.slot] for a in args] + [self.reads[a.slot] for a in dst]
        )
        for a in src:
            self.reads[a.slot] = max(self.reads[a.slot], stage + 1)
        for a in dst:
            self.writes[a.slot] = stage + 1
        self.stages[stage].append((pipeline, args, grid, threads, groups))

    def prepare(self, *, draft_depth=0):
        def xyz(n):
            return (n, 1, 1) if isinstance(n, int) else n

        d = self.device
        self.index = d.check(d.lib.m5_plan(d.handle, len(self.inputs)))
        for stage, ops in sorted(self.stages.items()):
            for j, (kernel, args, grid, threads, groups) in enumerate(ops):
                dims = (ct.c_uint32 * 8)(
                    *xyz(grid), *xyz(threads), groups, stage != 0 and j == 0
                )
                bindings = (ct.c_int32 * (2 * len(args)))(
                    *(i for a in args for i in (a.slot, a.offset))
                )
                d.check(
                    d.lib.m5_op(
                        d.handle,
                        self.index,
                        kernel,
                        dims,
                        bindings,
                        len(args),
                    )
                )
        self.stages.clear()
        # The cache layout is fixed for the lifetime of the plan. Only
        # addresses change, never the order or the capacity of this table.
        self.pointers = (ct.c_void_p * len(self.inputs))()
        self.cache_slots = {
            key: -1 - self.inputs[("out", key) if isinstance(shape, int) else key].slot
            for key, (shape, _) in self.cache.items()
        }
        self.outputs = {"logits": ((1, draft_depth or self.t, self.c.vocab_size), F)}
        if not draft_depth:
            self.outputs["hidden"] = ((1, self.t, self.c.dim), BF)

    def bind(self, views):
        for key, slot in self.cache_slots.items():
            self.pointers[slot] = views[key].ptr

    def stage(self, views):
        self.bind(views)
        d = self.device
        staged = d.check(
            d.lib.m5_stage(d.handle, self.index, self.pointers, len(self.pointers))
        )
        # A ticket identifies this exact set of next inputs and outputs.
        # It retains neither a plan nor any cache storage.
        self.ticket = object() if staged else None
        return self.ticket

    def run(self, pointers, prepare_next):
        d = self.device
        d.check(d.lib.m5_run(d.handle, self.index, pointers, len(self.pointers)))
        try:
            # Prepare next results while the GPU is working. Never expose
            # a cache update or drop its input leases before completion.
            return prepare_next()
        finally:
            d.check(d.lib.m5_wait(d.handle, self.index))

    def kernel(self, spec, args, grid, threads=256, *, shapes=None, **params):
        """Specialize the same kernel bodies and math modes as mx.fast.metal_kernel."""
        name = spec["name"]
        inputs = spec["input_names"]
        outputs = spec["output_names"]
        fields = []
        bindings = []
        indirect = []
        pointers = []
        for j, (key, a) in enumerate(zip(inputs + outputs, args, strict=True)):
            const = "const " if j < len(inputs) else ""
            typ = f"{const}device {_TYPES[a.dtype]} *"
            if isinstance(a, Ref) and a.slot < 0:
                # Static argument tables point at one entry in the plan's
                # GPU address array. Resolve changing cache and output views
                # at execution, so encoding can run ahead of the next token.
                pointers.append(f"struct Slot{j} {{ {typ} address; }};")
                indirect.append(
                    f"auto {key}=ptr_{key}.address+{a.offset // a.dtype.size}u;"
                )
                typ = f"constant Slot{j}& ptr_"
                a = Ref(a.slot, a.dtype)
            fields.append(f"{typ}{key} [[buffer({len(bindings)})]]")
            bindings.append(a)
            if shapes and key in shapes:
                fields.append(f"constant int *{key}_shape [[buffer({len(bindings)})]]")
                bindings.append(self.const(*shapes[key]))
        source = spec["source"]
        for key in (
            "thread_position_in_grid",
            "threadgroup_position_in_grid",
            "thread_position_in_threadgroup",
            "thread_index_in_simdgroup",
        ):
            if key in source:
                typ = "uint" if key == "thread_index_in_simdgroup" else "uint3"
                fields.append(f"{typ} {key} [[{key}]]")
        constants = "".join(
            f"constexpr int {k}={int(v)};\n"
            for k, v in params.items()
            if k not in ("T", "X", "W")
        )
        for key in ("T", "X", "W"):
            if key in params:
                constants += f"using {key}={_TYPES[params[key]]};\n"
        code = (
            spec.get("header", "")
            + "\n"
            + "\n".join(pointers)
            + f"\nkernel void {name}({', '.join(fields)}) {{\n"
            + constants
            + "\n".join(indirect)
            + "\n"
            + source
            + "\n}"
        )
        fast = spec.get("compile_options", {}).get("math_mode") == "fast"
        self.emit(
            self.device.pipeline(name, code, fast),
            bindings,
            grid,
            threads,
            outputs=len(outputs),
        )

    def point(self, name, args, grid, source, threads=256, outputs=1, **params):
        names = ["a" + str(i) for i in range(len(args))]
        self.kernel(
            {
                "name": name,
                "input_names": names[:-outputs],
                "output_names": names[-outputs:],
                "source": "uint i=thread_position_in_grid.x;\n" + source,
            },
            args,
            grid,
            threads,
            **params,
        )

    def cast(self, x, n, dtype):
        if x.dtype == dtype:
            return x
        out = self.tmp(n, dtype)
        self.point("cast_value", [x, out], n, "a1[i]=T(a0[i]);", T=dtype)
        return out

    def norm(self, x, w, bias=None, *, width=None):
        n, t = width or self.c.dim, self.t
        if w.size != n or (bias is not None and bias.size != n):
            raise ValueError("invalid normalization weights")
        x = self.cast(x, t * n, F)
        out = self.tmp(t * n, F)
        layer = bias is not None
        eps = self.c.index_eps if layer else self.c.norm_eps
        args = [x, w.astype(F)]
        if layer:
            args.append(bias.astype(F))
        args += [out, self.const(eps), self.const(n), self.const(1)]
        if layer:
            args.append(self.const(1))
        threads = 32 * math.ceil(n / (256 if layer else 128))
        # Installed MLX primitives place the output before scalar constants.
        self.builtin(
            "layer_normfloat32" if layer else "rmsfloat32",
            args,
            len(args) - (5 if layer else 4),
            t * threads,
            threads,
        )
        return self.cast(out, t * n, BF)

    def builtin(self, name, args, out_index, grid, threads, groups=False):
        if any(isinstance(a, Ref) and a.slot < 0 for a in args):
            raise ValueError("MLX builtins require direct bindings")
        self.emit(
            self.device.pipeline(name),
            args,
            grid,
            threads,
            groups=groups,
            out_index=out_index,
        )

    def hadamard(self, x, n, rows, scale):
        out = self.tmp(rows * n, F)
        # The installed Hadamard primitive is JIT-only. Preserve the
        # low-bit-first butterfly order, keeping five levels in the SIMD group.
        self.point(
            "hadamard",
            [x, self.const(float(scale)), out],
            rows * 256,
            """
            constexpr uint R=N/256;
            threadgroup float buf[N];
            uint tid=i%256, base=i/256*N+tid;
            float v[R];
            for(uint j=0;j<R;j++) v[j]=a0[base+j*256];
            for(uint k=1;k<32;k*=2)
                for(uint j=0;j<R;j++) v[j]=simd_shuffle_xor(v[j],ushort(k))+((tid&k)?-v[j]:v[j]);
            for(uint k=32;k<256;k*=2) {
                for(uint j=0;j<R;j++) buf[tid+j*256]=v[j];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for(uint j=0;j<R;j++) v[j]=buf[(tid^k)+j*256]+((tid&k)?-v[j]:v[j]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for(uint k=1;k<R;k*=2)
                for(uint j=0;j<R;j++) if(!(j&k)){
                    float v0=v[j]; v[j]+=v[j+k];v[j+k]=v0-v[j+k];
                }
            for(uint j=0;j<R;j++) a2[base+256*j]=v[j]*as_type<float>(a1[0]);
        """,
            N=n,
        )
        return out

    def rotate(self, x, n, seed):
        t = self.t
        signs = metal._signs(n, seed)
        out = self.tmp(t * n, F)
        if n in (768, 1536, 3072, 6144):
            self.kernel(
                metal._rotate12_kernel(factory=dict),
                [x, signs, metal._paley(n), out],
                t * n // 12,
                n // 12,
                H=n // 12,
            )
            return out
        if n == 12288:
            self.point(
                "transpose_sign",
                [x, signs, out],
                t * n,
                "uint j=i%N; a2[i-j+(j%12)*(N/12)+j/12]=float(a0[i])*a1[j];",
                N=n,
            )
            h = self.hadamard(out, 1024, 12 * t, n**-0.5)
            trans = self.tmp(t * n, F)
            self.point(
                "transpose_back",
                [h, trans],
                t * n,
                "uint j=i%N; a1[i]=a0[i-j+(j%12)*(N/12)+j/12];",
                N=n,
            )
            self.kernel(
                metal._paley_kernel(factory=dict),
                [trans, metal._paley(n), out],
                t * n,
                P=12,
            )
            return out
        self.point("signs", [x, signs, out], t * n, "a2[i]=float(a0[i])*a1[i%N];", N=n)
        if n == 4096:
            return self.hadamard(out, n, t, n**-0.5)
        if n <= 256 and n.bit_count() == 1:
            return out
        raise ValueError("unsupported rotation width")

    def linear(self, d, x, name, n, rows, *, router=False, dest=None):
        t = self.t
        key = name + ".weight"
        dtype = F if router else x.dtype
        out = dest or self.tmp(t * rows, dtype)
        p = d.packed.get(key)
        if p is None:
            w = d.weights[key]
            if w.shape != (rows, n) or w.dtype != BF or n % 4:
                raise ValueError(f"unsupported projection {key}")
            self.kernel(
                metal._plain_kernel(factory=dict),
                [x, w, out],
                rows * 32,
                M=rows,
                N=n,
                B=t,
                T=dtype,
                X=x.dtype,
                W=w.dtype,
            )
            return out
        if tuple(p["shape"]) != (rows, n):
            raise ValueError(f"bad dimensions for {key}")
        rate = p["rate"]
        if rate == "q4_g64":
            if rows % 8 or n not in (64, 256, 3072, 4096, 12288) or x.dtype != BF:
                raise ValueError("unsupported affine projection")
            args = [
                p["codes"],
                p["scales"],
                p["biases"],
                x,
                out,
                self.const(n),
                self.const(rows),
            ]
            if n == 64:
                self.builtin(
                    "affine_qmv_quad_bfloat16_t_gs_64_b_4_d_64_batch_0",
                    args,
                    4,
                    (t, (rows + 31) // 32, 1),
                    32,
                    True,
                )
                return out
            fn = "affine_qmv_fast_bfloat16_t_gs_64_b_4_batch_0_pr_0_hgs_0_r_4"
            if n == 256:
                fn = fn.replace("_fast_", "_")
            if t != 1:
                fn = f"affine_qmv_wide_bfloat16_t_gs_64_b_4_nv_{t}_kl_8_batch_0"
                args.append(self.const(t))
            self.builtin(fn, args, 4, (1, rows // 8, 1), (32, 2, 1), True)
            return out
        if (
            rate not in ("lm6", "lm8")
            or p.get("block")
            or p["codes"].nbytes != rows * metal._row_bytes(rate, n)
            or p["scales"].size != rows
            or p["scales"].dtype != mx.float16
            or d.tables[rate].dtype != mx.float16
            or d.tables[rate].size != 1 << int(rate[2:])
        ):
            raise ValueError(f"unsupported packed projection {key}")
        z = self.rotate(x, n, p["seed"])
        tile = metal._row_tile(rate, rows, n, t)
        spec = metal._projection(
            rate,
            rows,
            n,
            0,
            0,
            False,
            False,
            metal._fits_simd(rate, n),
            False,
            False,
            factory=dict,
            tile=tile,
        )
        self.kernel(
            spec,
            [z, p["codes"], p["scales"], d.tables[rate], out],
            rows * 16 if tile == 2 else ((rows + 15) // 16) * 512,
            metal._projection_threads(rate, n),
            REPEAT=1,
            T=dtype,
            BATCH=t,
        )
        return out

    def reduce(self, x, rows, n):
        # Use MLX's column reduction so the partial sums (notably 10 into
        # eight lanes) round identically before the latent normalization.
        t = self.t
        out = self.tmp(t * n, F)
        c = self.const
        args = [
            x,
            out,
            c(rows, 0),
            c(n, 0),
            c(t),
            c(rows * n if t > 1 else 1, 0),
            c(1),
            c(rows),
            c(n, 0),
            c(1),
            c(1, 0),
        ]
        self.builtin(
            "col_reduce_small_1_reduce_sumfloat32",
            args,
            1,
            ((n + 127) // 128, t, 1),
            (min(n // 4, 32), min(8, rows), 1),
            True,
        )
        return self.cast(out, t * n, BF)

    def read(self, d, streams, key, norm):
        n = self.c.dim
        w = d.weights[norm + ".weight"]
        factors = d.readers[key]
        if w.size != n or factors.size != 3:
            raise ValueError("invalid residual read")
        if n % 256 == 0:
            x = self.tmp(self.t * n)
            self.kernel(
                metal._read_kernel(factory=dict),
                [streams, factors, w, x],
                self.t * 256,
                N=n,
            )
            return x
        wide = self.tmp(self.t * 3 * n, F)
        self.point(
            "read_wide",
            [streams, factors, wide],
            self.t * 3 * n,
            "a2[i]=float(a0[i])*float(a1[(i/N)%3]);",
            N=n,
        )
        return self.norm(self.reduce(wide, 3, n), w)

    def write(self, d, streams, update, p, shared=None):
        write, keep = d.writers[p + "_connection.writer."]
        n = self.c.dim
        if write.size != 3 or keep.size != 3:
            raise ValueError("invalid residual write")
        out = self.tmp(self.t * 3 * n)
        args = [streams, write, keep, update]
        if shared is not None:
            args.append(shared)
        value = "float(a3[j])" if shared is None else "(float(a3[j])+float(a4[j]))"
        self.point(
            "residual",
            [*args, out],
            self.t * 3 * n,
            f"""
            uint stream=(i/N)%3, j=i/(3*N)*N+i%N;
            // MLX evaluates both FP32 products before adding. A fused
            // multiply-add can cross a BF16 rounding boundary.
            float prev=float(a0[i])*a2[stream];
            float delta={value}*a1[stream];
            a{len(args)}[i]=bfloat(prev+delta);
        """,
            N=n,
        )
        return out

    def ffn(self, d, x, p):
        key = p + "w1.weight"
        hidden = (
            d.packed[key]["shape"][0] if key in d.packed else d.weights[key].shape[0]
        )
        z = self.linear(d, x, p + "w1", self.c.dim, hidden)
        y = self.tmp(self.t * hidden)
        self.point(
            "clamp_relu",
            [z, y],
            self.t * hidden,
            "float a=max(16.f*precise::tanh(float(a0[i])/16.f),0.f);a1[i]=bfloat(a*a);",
        )
        return self.linear(d, y, p + "w2", hidden, self.c.dim)

    def gdp(self, d, x, p):
        c, t = self.c, self.t
        h = c.linear_heads
        if (
            d.conv[p].shape != (h * 704, 4)
            or d.weights[p + "decay.A_log"].size != h
            or d.weights[p + "decay.dt_bias"].size != h
            or d.weights[p + "o_norm.weight"].size != h * 64
        ):
            raise ValueError("invalid GDP parameters")

        def project(key, m):
            return self.linear(d, x, p + key, c.dim, m * h)

        q, k, v = project("wq", 128), project("wk", 384), project("wv", 192)
        decay, beta, gate = (
            project("w_decay", 1),
            project("w_beta", 3),
            project("wo_gate", 64),
        )
        self.cache[p + "window"] = ((1, 3, h * 704), BF)
        self.cache[p] = ((1, h, 128, 64), F)
        z = self.tmp(t * h * 64)
        self.kernel(
            metal._gdp_fused_kernel(factory=dict),
            [
                q,
                k,
                v,
                self.dynamic(p + "window"),
                d.conv[p],
                decay,
                d.weights[p + "decay.A_log"],
                d.weights[p + "decay.dt_bias"],
                beta,
                gate,
                d.weights[p + "o_norm.weight"],
                self.dynamic(p, F),
                z,
                self.dynamic(("out", p + "window")),
                self.dynamic(("out", p), F),
            ],
            h * 512,
            512,
            H=h,
            L=t,
            SAVE=t > 1,
            shapes={"state": (1, h, 128, 64)},
        )
        return self.linear(d, z, p + "wo", h * 64, c.dim)

    def append(self, key, z, width, fp8, step):
        """Append to exclusive storage. Shared prefixes fork in Runner.execute."""
        cursor = self.control.at(2 * step)
        dtype = mx.uint8 if fp8 else BF
        data = self.dynamic(("out", key), dtype)
        scale = self.dynamic(("out", key + ".scale"), F) if fp8 else self.const(1.0)
        if not step:
            self.cache[key] = (width, dtype)
            if fp8:
                self.cache[key + ".scale"] = (width // 128, F)
        if fp8:
            self.kernel(
                {
                    "name": "pack_cache",
                    "input_names": ["x", "cursor"],
                    "output_names": ["codes", "scales"],
                    "header": self.device.fp8,
                    "source": """
                uint i=thread_position_in_grid.x, lane=thread_index_in_simdgroup;
                float4 v=float4(reinterpret_cast<const device bfloat4*>(x)[i]);
                float4 a=abs(v);
                float peak=simd_max(max(max(a.x,a.y),max(a.z,a.w)))/448.f;
                float s=as_type<float>((as_type<uint>(peak)+0x7fffffu)&0x7f800000u);
                if(s==0) s=1.f;
                uint row=cursor[0]*(N/4)+i;
                if(!lane) scales[row/32]=s;
                for(uint j=0;j<4;j++) codes[row*4+j]=fp8_e4m3(clamp(v[j]/s,-448.f,448.f)).bits;
            """,
                },
                [z, cursor, data, scale],
                self.t * width // 4,
                128,
                N=width,
            )
        else:
            self.point(
                "append_bf",
                [z, cursor, data],
                self.t * width,
                "a2[a1[0]*N+i]=a0[i];",
                N=width,
            )
        return data, scale

    def dsa(self, d, x, p, step=0, only_cache=False):
        c, t = self.c, self.t
        fp8 = c.mtp_fp8_kv if d.draft else c.fp8_kv
        h, n = c.heads, c.head_dim
        k, v = (
            self.append(p + a, self.linear(d, x, p + "w" + a, c.dim, n), n, fp8, step)
            for a in "kv"
        )
        idx = p + "indexer."
        key = self.linear(d, x, idx + "wk", c.dim, c.index_dim)
        key = self.norm(
            key,
            d.weights[idx + "k_norm.weight"],
            d.weights[idx + "k_norm.bias"],
            width=c.index_dim,
        )
        self.append(idx, key, c.index_dim, c.fp8_index, step)
        if only_cache:
            return
        q = self.linear(d, x, p + "wq", c.dim, h * n)
        z = self.tmp(t * h * n)
        g = 8 if n == 256 else 1
        self.kernel(
            metal._attention_kernel(factory=dict),
            [
                q,
                *k,
                *v,
                metal._fp8_book(),
                self.const(0),
                self.control.at(2 * step),
                z,
            ],
            t * h * g * 32,
            g * 32,
            D=n,
            H=h,
            G=g,
            SPARSE=False,
            FP8=fp8,
            BLOCK=128 if fp8 else n,
            T=BF,
            shapes={"q": (1, t, h, n), "k": (1, c.index_topk, n), "ids": (1, 1, 1)},
        )
        return self.linear(d, z, p + "wo", h * n, c.dim)

    def route(self, d, x, p):
        c, t = self.c, self.t
        logits = self.linear(d, x, p + "gate", c.dim, c.experts, router=True)
        ids = self.tmp(t * c.top_k, U)
        weights = self.tmp(t * c.top_k, F)
        bias = d.weights[p + "router_biases"]
        if bias.size != c.experts:
            raise ValueError("invalid router bias")
        args = [logits, bias, ids, weights]
        if c.experts == 512 and c.top_k == 10:
            self.kernel(metal._route_kernel(factory=dict), args, t * 32, 32)
        else:
            self.point(
                "route_small",
                args,
                t,
                """
                float scores[E],ranks[E],total=0.f;
                for(uint j=0;j<E;j++){
                    float l=a0[i*E+j], s=1.f/(1.f+precise::exp(abs(l))); scores[j]=l<0.f?s:1.f-s;
                    ranks[j]=scores[j]+a1[j];
                }
                for(uint k=0;k<K;k++){
                    uint best=0;
                    for(uint j=1;j<E;j++) if(ranks[j]>ranks[best]) best=j;
                    ranks[best]=-INFINITY; a2[i*K+k]=best;
                    total+=scores[best];
                }
                for(uint k=0;k<K;k++) a3[i*K+k]=scores[a2[i*K+k]]/total*3.16f;
            """,
                outputs=2,
                E=c.experts,
                K=c.top_k,
            )
        return ids, weights

    def experts(self, d, x, p, i):
        c, t = self.c, self.t
        ids, weights = self.route(d, x, p)
        dim, hidden, top = c.latent, c.expert_hidden, c.top_k
        routes = t * top
        z = self.linear(d, x, p + "routed_expert_down_proj", c.dim, dim)
        mixed = d.bank.mixed
        records = d.bank.slabs[i]
        if mixed:
            args = [*records, metal.mixed_shifts(), ids]
            rate = "mixed"
        else:
            rate = d.bank.rates[i]
            if (
                rate not in PERIODS
                or d.tables[rate].size != 4096
                or d.tables[rate].dtype != mx.float16
            ):
                raise ValueError("unsupported expert format")
            args = [records, ids]
        if t > 1:
            groups = self.tmp(routes, U)
            self.kernel(
                metal._route_groups(factory=dict), [ids, groups], routes, 64, R=routes
            )
            args.append(groups)
        for down, n, m in [(False, dim, hidden), (True, hidden, dim)]:
            count = routes if down else t
            buf = self.tmp(count * n, F)
            self.kernel(
                metal._input_kernel(factory=dict),
                [z, metal._signs(n, 0), buf],
                n * count,
                N=n,
            )
            short = metal._fits_simd(rate, n) or (not down and n == 768)
            if not short:
                if n != 4096:
                    raise ValueError("unsupported expert rotation")
                buf = self.hadamard(buf, n, count, n**-0.5)
            pair = d.pairs.get(rate) if down else None
            table = d.books if mixed else (pair if pair is not None else d.tables[rate])
            offset = (
                (1 if mixed else metal._matrix_bytes(rate, hidden, dim)) if down else 0
            )
            spec = metal._projection(
                rate,
                m,
                n,
                -1,
                offset,
                False,
                not down,
                short,
                pair is not None,
                t > 1,
                factory=dict,
            )
            z = self.tmp(routes * m)
            self.kernel(
                spec,
                [buf, *args, table, z],
                (m * 32, routes, 1),
                metal._projection_threads(rate, n),
                REPEAT=1 if down else top,
                T=BF,
                BATCH=4 if t > 1 else 1,
            )
        products = self.tmp(routes * dim, F)
        self.point(
            "weighted",
            [z, weights, products],
            routes * dim,
            "a2[i]=float(a0[i])*a1[i/N];",
            N=dim,
        )
        value = self.norm(
            self.reduce(products, top, dim),
            d.weights[p + "routed_expert_norm.weight"],
            width=dim,
        )
        return self.linear(d, value, p + "routed_expert_up_proj", dim, c.dim)

    def head(self, d, x, logits):
        n = self.t * self.c.dim
        self.linear(
            d, self.cast(x, n, F), "output", self.c.dim, self.c.vocab_size, dest=logits
        )

    def build(self, d):
        c, t = self.c, self.t
        wide = t * c.dim * 3
        x = self.device.embedding
        streams = self.tmp(wide)
        self.point(
            "broadcast_wide", [x, streams], wide, "a1[i]=a0[i/(3*N)*N+i%N];", N=c.dim
        )
        for i, kind, ffn in c.blocks:
            self.scratch.clear()
            # Keep the incoming residual live until its writer consumes it.
            self.live = streams.slot
            p = f"layers.{i}."
            if ffn == "E":
                shortcut = self.read(
                    d, streams, p + "shortcut_moe_reader", p + "shortcut_moe_pre_norm"
                )
                routed = self.experts(d, shortcut, p, i)
            a = p + "attention"
            x = self.read(d, streams, a + "_connection.reader", a + "_norm")
            z = self.gdp(d, x, a + ".") if kind == "M" else self.dsa(d, x, a + ".")
            streams = self.write(d, streams, z, a)
            if ffn in ("-", "E"):
                f = (p if ffn == "E" else f"layers.{i + 1}.") + "ffn"
                x = self.read(d, streams, f + "_connection.reader", f + "_norm")
                if ffn == "E":
                    shared = self.ffn(d, x, p + "shared_experts.")
                    streams = self.write(d, streams, routed, f, shared)
                else:
                    streams = self.write(d, streams, self.ffn(d, x, f + ".ffn."), f)
        h = self.read(d, streams, "wide_residual_readout", "norm")
        self.point(
            "copy_hidden", [h, self.dynamic("hidden")], t * c.dim, "a1[i]=a0[i];"
        )
        logits = self.dynamic("logits", F)
        self.head(d, h, logits)
        self.choose(logits, self.control.at(8))
        self.prepare()

    def draft_input(self, d, e, h):
        n = self.c.dim
        a = self.norm(e, d.weights["mtp_norm_e.weight"])
        b = self.norm(h, d.weights["mtp_norm_h.weight"])
        pair = self.tmp(self.t * 2 * n)
        self.point(
            "pair",
            [a, b, pair],
            self.t * n,
            "uint j=i/N*(2*N)+i%N; a2[j]=a0[i]; a2[j+N]=a1[i];",
            N=n,
        )
        return self.linear(d, pair, "mtp_linear", 2 * n, n)

    def build_draft(self, model, depth, catchup):
        d = model.mtp
        n, v = self.c.dim, self.c.vocab_size
        p = "mtp_layers.0."
        tokens = self.control.at(8)
        h = self.dynamic("hidden")
        for j in range(-int(bool(catchup)), depth):
            # The only recurrent outputs of this one-layer companion are K,
            # V and the index keys. Correct accepted entries without running
            # their queries, experts, output projection or vocabulary head.
            repair = j < 0
            self.t = catchup if repair else 1
            e = self.tmp(self.t * n)
            ids = self.control.at(12) if repair else tokens.at(j)
            self.point(
                "embedding",
                [model.embed_gpu, ids, e],
                self.t * n,
                "a2[i]=a0[a1[i/N]*N+i%N];",
                N=n,
            )
            x = self.draft_input(d, e, self.dynamic("corrected") if repair else h)
            a = self.norm(x, d.weights[p + "attention_norm.weight"])
            update = self.dsa(d, a, p + "attention.", j + int(bool(catchup)), repair)
            if repair:
                continue
            shortcut = self.norm(x, d.weights[p + "shortcut_moe_pre_norm.weight"])
            routed = self.experts(d, shortcut, p, 0)
            y = self.tmp(n)
            self.point("add_bf", [x, update, y], n, "a2[i]=a0[i]+a1[i];")
            branch = self.norm(y, d.weights[p + "ffn_norm.weight"])
            shared = self.ffn(d, branch, p + "shared_experts.")
            z = self.tmp(n)
            self.point(
                "combine_bf",
                [y, routed, shared, z],
                n,
                "a3[i]=a0[i]+bfloat(a1[i]+a2[i]);",
            )
            h = self.norm(z, d.weights["mtp_norm.weight"])
            logits = self.dynamic("logits", F).at(j * v)
            self.head(model.target, h, logits)
            self.choose(logits, tokens.at(j + 1))
        self.prepare(draft_depth=depth)

    def choose(self, logits, tokens):
        self.point(
            "choose",
            [logits, tokens],
            1024 * self.t,
            """
                threadgroup float best[32];
                threadgroup uint pos[32];
                uint row=i/1024; i%=1024; uint lane=i%32;
                uint id=i;
                float score=-INFINITY;
                for(uint j=i;j<V;j+=1024) if(a0[row*V+j]>score){id=j;score=a0[row*V+j];}
                float m=simd_max(score);
                uint k=simd_min(score==m?id:UINT_MAX);
                if (!lane){best[i/32]=m;pos[i/32]=k;}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (i<32){
                    m=simd_max(best[i]);
                    k=simd_min(best[i]==m?pos[i]:UINT_MAX);
                    if (!i) a1[row]=k;
                }
            """,
            1024,
            V=self.c.vocab_size,
        )


def _supported(model):
    if (
        sys.platform != "darwin"
        or platform.machine() != "arm64"
        or mx.__version__ != "0.32.4"
        or model.meta.get("format") not in FORMATS
    ):
        return False
    info = mx.device_info()
    if not info.get("architecture", "").startswith("applegpu_g17") or info[
        "max_recommended_working_set_size"
    ] - mx.get_active_memory() - mx.get_cache_memory() < (2 << 30):
        return False
    c = model.config
    return not (
        c.streams != 3
        or (c.key_dim, c.value_dim, c.kernel, c.decay_floor) != (128, 64, 4, None)
        or c.norm_eps != 1e-5
        or c.routed_scale != 3.16
        or c.index_dim != 128
        or c.head_dim not in (128, 256)
        or c.dim not in (32, 3072)
        or not (1 <= c.top_k <= min(16, c.experts))
        or (c.experts > 32 and (c.experts, c.top_k) != (512, 10))
        or c.latent not in (32, 128, 768)
        or c.expert_hidden not in (64, 256, 4096)
        or any(c.sharing[i] != "full" for i, k, f in c.blocks if k == "*")
    )


class Runner:
    def __init__(self, dim):
        self.device = Device(dim)
        self.owner = object()
        self.plans = {}
        self.retired = None
        self.lock = threading.RLock()

    def close(self):
        with self.lock:
            self.plans.clear()
            self.retired = None
            self.device.close()

    def prepare_outputs(self, plan):
        outputs = {
            name: self.device.output(shape, dtype)
            for name, (shape, dtype) in plan.outputs.items()
        }
        history = {}
        frames = [{} for _ in range(plan.t)]
        for key, (shape, dtype) in plan.cache.items():
            if not isinstance(shape, int):
                output, views = self.device.output((plan.t, *shape), dtype, frames=True)
                outputs["out", key] = output
                history[key] = output.value
                for frame, view in zip(frames, views, strict=True):
                    frame[key] = view
        for key, binding in outputs.items():
            plan.pointers[-1 - plan.inputs[key].slot] = binding.ptr
        return outputs, frames, history

    def bind_cache(self, plan, state, end):
        # MLX fallback, a fork or capacity growth invalidates write access.
        # Copy the live prefix only on that transition into private storage.
        bindings = {}
        capacity = plan.c.index_topk
        for key, (shape, dtype) in plan.cache.items():
            value = state.cache.get(key)
            if isinstance(shape, int):
                cap = value.shape[1] if value is not None else 64
                if cap < end or (cap > plan.c.index_topk and cap > 64):
                    raise ValueError("invalid cache capacity")
                dims = (1, cap, shape)
                if value is not None and (value.shape != dims or value.dtype != dtype):
                    raise ValueError(f"unexpected decoder state {key}")
                if value is None and state.position:
                    raise ValueError(f"missing decoder state {key}")
                capacity = min(capacity, cap)
                bound = self.device.output(
                    dims, dtype, clone=value, prefix=state.position
                )
            else:
                if value is None or value.shape != shape or value.dtype != dtype:
                    raise ValueError(f"unexpected decoder state {key}")
                bound = Binding(value)
            bindings[key] = bound
        return BoundCache(self.owner, capacity, bindings)

    def execute(self, plan, state, steps, **inputs):
        end = state.position
        for j, count in enumerate(steps):
            self.device.host[2 * j] = end
            end += count
        bound = state._bindings
        if (
            bound is None
            or bound.owner is not self.owner
            or bound.capacity < end
            or len(bound.views) != len(plan.cache_slots)
            or any(
                binding.value is not state.cache.get(key)
                for key, binding in bound.views.items()
            )
        ):
            bound = self.bind_cache(plan, state, end)
        bindings = bound.views
        pointers = plan.pointers
        if bound.ticket is not None and bound.ticket is plan.ticket:
            pointers = None
        else:
            plan.bind(bindings)
        plan.ticket = None
        for key, binding in inputs.items():
            plan.pointers[-1 - plan.inputs[key].slot] = binding.ptr
        outputs, frames, history = plan.pending or self.prepare_outputs(plan)
        plan.pending = None

        def prepare_next():
            # Defer DLPack release until the next GPU pass, and prepare
            # output buffers while the current submission is in flight.
            # The selected frame stays alive in bindings. Release unused
            # views from a previous journal before waiting for this pass.
            state._frames = None
            self.retired = bindings, inputs, outputs, frames, history, state.cache
            plan.pending = self.prepare_outputs(plan)
            updated = bindings | frames[-1]
            cache = state.cache.copy()
            for key, binding in updated.items():
                cache[key] = binding.value
            ticket = None if inputs else plan.stage(updated)
            return BoundCache(self.owner, bound.capacity, updated, ticket), cache

        state._bindings, state.cache = plan.run(pointers, prepare_next)
        if state.journal is not None:
            state.journal.update(history)
            state._frames = frames
        state.position = end
        return outputs

    def step(self, model, ids, state, greedy=False):
        t = ids.shape[1]
        if t not in self.plans:
            plan = Plan(self.device, model.config, t)
            plan.build(model.target)
            self.plans[t] = plan
        raw = model._embedding_bytes(ids)
        self.device.input_bytes[: len(raw)] = raw
        arrays = self.execute(self.plans[t], state, [t])
        scores = (
            self.device.host[8 : 8 + t].copy()[None]
            if greedy
            else arrays["logits"].value
        )
        return arrays["hidden"].value, scores

    def draft(self, model, h, token, state, depth, repair):
        count = len(repair[0]) if repair else 0
        key = ("draft", depth, count)
        if key not in self.plans:
            plan = Plan(self.device, model.config, 1)
            plan.build_draft(model, depth, count)
            self.plans[key] = plan
        self.device.host[8] = token
        arrays = {"hidden": Binding(h)}
        if repair:
            self.device.host[12 : 12 + count] = repair[0]
            arrays["corrected"] = Binding(repair[1])
        arrays = self.execute(
            self.plans[key], state, ([count] if count else []) + [1] * depth, **arrays
        )
        return self.device.host[9 : 9 + depth].tolist(), arrays["logits"].value


def _try(model, fn, *args):
    if (
        model.cache is not None
        or model._native_m4_error is not None
        or os.getenv("LAMQ_DISABLE_NATIVE_M4") == "1"
        or mx.default_device() != mx.gpu
    ):
        return None
    try:
        if model._native_m4 is None:
            if not _supported(model):
                model._native_m4_error = "Unsupported configuration"
                return None
            model._native_m4 = Runner(model.config.dim)
        r = model._native_m4
        with r.lock:
            if r.device.handle:
                return fn(r, model, *args)
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        MemoryError,
        subprocess.SubprocessError,
    ) as exc:
        if model._native_m4 is not None:
            model._native_m4.close()
            model._native_m4 = None
        model._native_m4_error = f"{type(exc).__name__}: {exc}"
    return None


def try_step(model, ids, state, *, greedy=False):
    if (
        ids.ndim != 2
        or ids.shape[0] != 1
        or state.position < 0
        or not 1 <= ids.shape[1] <= 4
        or not model.target._can_compile(ids.shape[1], state)
    ):
        return None
    return _try(model, Runner.step, ids, state, greedy)


def try_draft(model, h, token, state, depth, repair):
    c = model.config
    count = len(repair[0]) if repair else 0
    if (
        model.embed_gpu is None
        or model.embed_gpu.shape != (c.vocab_size, c.dim)
        or model.embed_gpu.dtype != BF
        or c.mtp_layers != 1
        or not 1 <= depth <= 3
        or model.mtp.bank.rates.get(0) not in PERIODS
        or state.position < 0
        or (not state.cache and state.position)
        or (
            repair
            and (
                count > 3
                or repair[1].shape != (1, count, c.dim)
                or repair[1].dtype != BF
                or any(not 0 <= i < c.vocab_size for i in repair[0])
            )
        )
        or not 0 <= token < c.vocab_size
        or h.shape != (1, 1, c.dim)
        or h.dtype != BF
        or any(
            v.shape[1] < state.position + depth + count
            for k, v in state.cache.items()
            if k.endswith(".attention.k")
        )
        or state.position + depth + count > c.index_topk
    ):
        return None
    return _try(model, Runner.draft, h, token, state, depth, repair)
