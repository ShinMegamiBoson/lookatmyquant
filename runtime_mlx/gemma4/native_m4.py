"""One pre-encoded Metal 4 plan per width, cache layout and draft depth."""

import ctypes as ct
import hashlib
import os
import subprocess
import threading
import weakref
from functools import cache
from pathlib import Path

import mlx.core as mx
import numpy as np

from ..mistral5.model import _read_into
from ..mistral5.native_m4 import Binding
from ..mistral5.native_m4 import Device as BaseDevice
from ..mistral5.native_m4 import Plan as BasePlan
from . import VERIFY_K
from .metal_kernels import BF, F, Transformer, U, attention_parts
from .model import Output


def supported():
    return os.getenv("LAMQ_DISABLE_NATIVE_M4") != "1" and mx.device_info().get(
        "architecture", ""
    ).startswith("applegpu_g17")


@cache
def _library():
    src = Path(__file__).with_name("_metal4_gemma4.mm")
    base = src.parent.parent / "mistral5" / "_metal4_mistral5.mm"
    key = hashlib.sha256(src.read_bytes() + base.read_bytes()).hexdigest()[:16]
    root = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "lookatmyquant"
        / "metal4"
    )
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"libgemma4_{key}.dylib"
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
    lib.g4_replay.argtypes = [p, i, p, i]
    lib.g4_replay.restype = i
    lib.g4_retire.argtypes = [p]
    lib.g4_retire.restype = None
    return lib


class Device(BaseDevice):
    def __init__(self, dim):
        self.lib = _library()
        self.header = "#include <metal_stdlib>\nusing namespace metal;\n"
        root = Path(mx.__file__).parent
        self.handle = self.lib.m5_create(os.fsencode(root / "lib/mlx.metallib"))
        if not self.handle:
            raise RuntimeError("Metal 4 or MLX shader library unavailable")
        self._destroy = weakref.finalize(self, self.lib.m5_destroy, self.handle)
        self.weights, self.constants, self.scratch, self.pipelines = {}, {}, {}, {}
        control = mx.array([0] * 16, U)
        self.host = np.asarray(control)
        self.control = self.weight(control)
        rows = mx.empty((VERIFY_K + 1, dim), mx.uint16, stream=mx.cpu)
        self.input_bytes = memoryview(np.asarray(rows)).cast("B")
        self.embedding = self.weight(mx.view(rows, BF, stream=mx.cpu))


class Plan(BasePlan):
    def __init__(self, device, model, t):
        super().__init__(device, model.config, t)
        self.ops = Transformer(self)
        # Resident target and assistant plans share a binding set. Streaming
        # never replays the target, so shared() binds just the two KV pairs.
        if model.bank.resident:
            for key in model.cache.cache:
                self.dynamic(key)

    def shared(self, layer):
        return [self.dynamic((layer, field)) for field in ("k", "v")]

    def append(self, layer, k, v, t, size, n):
        pair = self.shared(layer)
        self.point(
            "g4_append",
            [k, v, self.control, *pair],
            t * n,
            """
            uint j=((a2[0]+i/N)%SIZE)*N+i%N;
            a3[j]=a0[i]; a4[j]=a1[i];
        """,
            outputs=2,
            N=n,
            SIZE=size,
        )
        return pair

    def affine(self, x, p, t):
        m, n = p["shape"]
        y = self.tmp(t * m, F)
        args = [
            p["codes"],
            p["scales"],
            p["biases"],
            self.cast(x, t * n, F),
            y,
            self.const(n),
            self.const(m),
        ]
        if n in (64, 128):
            fn = f"affine_qmv_quad_float_gs_64_b_4_d_{n}_batch_0"
            self.builtin(fn, args, 4, (t, (m + 63) // 64, 1), 32, True)
        else:
            fast = "_fast" if n % 512 == 0 and m % 8 == 0 else ""
            fn = f"affine_qmv{fast}_float_gs_64_b_4"
            version = tuple(map(int, mx.__version__.split(".")[:3]))
            # MLX 0.33 moved the global-scale flag before the batch flag.
            if version >= (0, 33, 0):
                fn += "_hgs_0_batch_0_pr_0_r_4"
            elif version >= (0, 32, 4):
                fn += "_batch_0_pr_0_hgs_0_r_4"
            else:
                fn += "_batch_0"
            self.builtin(
                fn,
                args,
                4,
                (t, (m + 7) // 8, 1),
                (32, 2, 1),
                True,
            )
        return self.cast(y, t * m, BF)

    def target(self, model):
        d = self.c.hidden_size
        if model.embedding is None:
            inputs = [self.device.embedding]
            index = "i"
        else:
            inputs = [model.embedding, self.control]
            index = "ulong(a1[1+i/D])*D+i%D"
        x = self.ops.call(
            "embed",
            inputs,
            f"out[i]=a0[{index}]*bfloat(sqrt(float(D)));",
            (self.t, d),
            D=d,
        )
        h, z = self.ops.forward(model.w, x, self.t, model.cache, bank=model.bank)
        self.ops.head(model.w, z, self.t, dest=self.dynamic("logits", F))
        self.point("g4_hidden", [h, self.dynamic("hidden")], self.t * d, "a1[i]=a0[i];")
        self.prepare()
        self.outputs["hidden"] = ((self.t, d), BF)
        self.outputs["logits"] = ((self.t, self.c.vocab_size), F)

    def assistant(self, model, w, n):
        d, vocab = self.c.hidden_size, self.c.vocab_size
        # Drafts gather from the resident embedding table. The input staging
        # buffer is free for the single hidden row, keeping KV bindings stable.
        hidden = self.device.embedding
        token = self.control.at(1)
        logits = self.dynamic("logits", F)
        for j in range(n):
            pair = self.ops.call(
                "pair",
                [model.embedding, token, hidden],
                """
                out[i]=a0[ulong(a1[0])*D+i]*bfloat(sqrt(float(D)));
                out[D+i]=a2[i];
            """,
                (1, 2 * d),
                grid=d,
                D=d,
            )
            hidden, z = self.ops.forward(w, pair, 1, model.cache)
            scores = self.ops.head(w, z, 1, dest=logits.at(j * vocab))
            token = self.control.at(2 + j)
            self.choose(scores, token)
        self.prepare(draft_depth=n)
        self.outputs = {"logits": ((n, vocab), F)}

    def assistant_step(self, model, w):
        """One proposal from a disk embedding and the preceding hidden row."""
        d = self.c.hidden_size
        pair = self.ops.call(
            "pair_step",
            [self.device.embedding],
            """
            out[i]=a0[i]*bfloat(sqrt(float(D)));
            out[D+i]=a0[D+i];
            """,
            (1, 2 * d),
            grid=d,
            D=d,
        )
        hidden, z = self.ops.forward(w, pair, 1, model.cache)
        scores = self.ops.head(w, z, 1, dest=self.dynamic("logits", F))
        self.choose(scores, self.control.at(2))
        self.point("g4_hidden", [hidden, self.dynamic("hidden")], d, "a1[i]=a0[i];")
        self.prepare(draft_depth=1)
        self.outputs["hidden"] = ((1, d), BF)
        self.outputs["logits"] = ((1, self.c.vocab_size), F)

    def execute(self, model, hidden=None, *, embed_row=b""):
        device = self.device
        device.host[0] = model.cache.length
        bindings = {
            key: Binding(buf)
            for key, buf in model.cache.cache.items()
            if key in self.inputs
        }
        if hidden is not None:
            offset = len(embed_row)
            if offset:
                device.input_bytes[:offset] = embed_row
            row = np.asarray(mx.view(hidden, mx.uint16, stream=mx.cpu))
            device.input_bytes[offset : offset + row.nbytes] = memoryview(row).cast("B")
        for name, (shape, dtype) in self.outputs.items():
            bindings[name] = device.output(shape, dtype)
        for name, ref in self.inputs.items():
            self.pointers[-ref.slot - 1] = bindings[name].ptr
        device.check(
            device.lib.g4_replay(
                device.handle, self.index, self.pointers, len(self.inputs)
            )
        )
        # Keep the resident leases on this thread. A DLPack deleter on Metal's
        # completion queue needs the GIL, which mx.synchronize() holds while
        # waiting for that queue. Replay is synchronous, so copy the small
        # results into MLX-owned storage on the CPU before returning the leases.
        with mx.stream(mx.cpu):
            result = {k: mx.array(bindings[k].value) for k in self.outputs}
            mx.eval(result)
        return result


class Runner:
    def __init__(self, model):
        self.device = Device(model.config.hidden_size)
        self.plans = {}

    def close(self):
        self.plans.clear()
        self.device.close()

    def retire(self):
        self.device.lib.g4_retire(self.device.handle)

    def step(self, model, ids):
        t = len(ids)
        key = (
            "target",
            t,
            attention_parts(model.cache.length),
            model.embedding is not None,
        )
        if key not in self.plans:
            plan = Plan(self.device, model, t)
            plan.target(model)
            self.plans[key] = plan
        if model.embedding is None:
            raw = model.row_bytes(ids)
            self.device.input_bytes[: len(raw)] = raw
        else:
            model.check_ids(ids)
            self.device.host[1 : 1 + t] = ids
        return Output(**self.plans[key].execute(model))

    def draft(self, model, w, token, hidden, n):
        if model.embedding is None and model.bank.resident:
            c = model.config
            budget = mx.device_info().get("max_recommended_working_set_size", 0)
            spare = budget - mx.get_active_memory() - mx.get_cache_memory()
            if spare >= c.vocab_size * c.hidden_size * 2 + (2 << 30):
                table = mx.empty((c.vocab_size, c.hidden_size), mx.uint16)
                mx.eval(table)
                _read_into(model.fd, 0, table)
                model.embedding = mx.view(table, BF, stream=mx.cpu)
                model.rows.clear()
        staged = model.embedding is None
        key = (
            "assistant_step" if staged else n,
            id(w),
            attention_parts(model.cache.length),
        )
        if key not in self.plans:
            plan = Plan(self.device, model, 1)
            if staged:
                plan.assistant_step(model, w)
            else:
                plan.assistant(model, w, n)
            self.plans[key] = plan
        if staged:
            plan = self.plans[key]
            tokens, scores = [], []
            for _ in range(n):
                out = plan.execute(model, hidden, embed_row=model.row_bytes([token]))
                token = int(self.device.host[2])
                hidden = out["hidden"]
                tokens.append(token)
                scores.append(out["logits"])
            return tokens, scores[0] if n == 1 else mx.concatenate(scores)
        self.device.host[1] = token
        scores = self.plans[key].execute(model, hidden)["logits"]
        return self.device.host[2 : 2 + n].tolist(), scores
