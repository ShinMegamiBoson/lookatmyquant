"""Persistent Metal 4 plans for the resident stacked Inkling-2-Mini.

MLX owns the weights and handles prefill. The runner borrows large immutable
allocations, uploads the prompt cache once, and retains the live decode state
until an MLX reader, a snapshot, or a different cache needs it.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import os
import platform
import subprocess
import sys
import tempfile
import weakref
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import mlx.core as mx
import numpy as np

from .. import fast_kernels as fk
from .. import specevolve_kernels as se
from ..kernels import hadamard_factors_mx
from . import rtr0p5_metal as rt

_WIDTH = 2304
_MAX_T = 16
_VISITS = 48
_GLOBAL = 16384
_LOCAL = 1536
_CONV = (1024, 1024, 2304, 2304)
_STATE = sum(_CONV)
_SCHEDULE = (*range(18), *range(6, 18), *range(6, 18), *range(18, 24))
_SLOTS = (*range(18), *range(24, 48), *range(18, 24))
_NP = {"float": "f4", "half": "f2", "uint": "u4", "int": "i4", "bfloat": "u2", "bool": "?", "uchar": "u1"}
_MSL = {mx.float32: "float", mx.float16: "half", mx.bfloat16: "bfloat", mx.uint32: "uint", mx.int32: "int"}


@lru_cache(maxsize=1)
def _library():
    src = Path(__file__).with_name("_metal4_stacked.mm")
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    root = Path.home() / ".cache/lookatmyquant/metal4"
    root.mkdir(parents=True, exist_ok=True)
    lib = root / f"inkling_stacked_{digest}.dylib"
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp) / lib.name
            subprocess.run([
                "xcrun", "clang++", "-std=c++20", "-O3", "-fobjc-arc", "-dynamiclib",
                "-mmacosx-version-min=26.0", "-framework", "Foundation", "-framework", "Metal",
                str(src), "-o", str(path),
            ], check=True, capture_output=True)
            os.replace(path, lib)
    dll = ct.CDLL(str(lib))
    ptr, size, string = ct.c_void_p, ct.c_size_t, ct.c_char_p
    for name, result, args in (
        ("ink_gpu_seconds", ct.c_double, [ptr]),
        ("ink_new", ptr, []), ("ink_delete", None, [ptr]), ("ink_error", string, []),
        ("ink_buffer", ptr, [ptr, size, ptr, ct.POINTER(ct.c_uint64)]),
        ("ink_pipeline", ct.c_int, [ptr, string, string]), ("ink_prepare", ct.c_int, [ptr, ptr, size]),
        ("ink_run", ct.c_int, [ptr, ct.c_int, ct.c_int, ct.c_int]),
    ):
        func = getattr(dll, name)
        func.argtypes, func.restype = args, result
    return dll


class _Buffer(NamedTuple):
    gpu: int
    cpu: int
    kind: str
    size: int

    def at(self, index):
        if not 0 <= index < self.size:
            raise IndexError(index)
        off = index * np.dtype(_NP[self.kind]).itemsize
        return _Buffer(self.gpu + off, self.cpu + off, self.kind, self.size - index)

    def view(self):
        dt = np.dtype(_NP[self.kind])
        return np.frombuffer((ct.c_char * (self.size * dt.itemsize)).from_address(self.cpu), dt)


def _shader(**definition):
    """Request a shader definition from a shared MLX kernel factory."""
    return definition


def _source(definition, bindings):
    inputs = definition["input_names"]
    names = inputs + definition["output_names"]
    fields = []
    for i, (name, buf) in enumerate(zip(names, bindings, strict=True)):
        const = "const " if i < len(inputs) else ""
        fields.append(f"{const}device {buf.kind}* {name} [[buffer({i})]]")
    for field in ("thread_position_in_grid", "threadgroup_position_in_grid", "threadgroups_per_grid",
                  "thread_position_in_threadgroup", "thread_index_in_simdgroup", "simdgroup_index_in_threadgroup"):
        if field in definition["source"]:
            typ = "uint" if "simdgroup" in field else "uint3"
            fields.append(f"{typ} {field} [[{field}]]")
    return (
        "#include <metal_stdlib>\nusing namespace metal;\nusing bfloat16_t = bfloat;\n"
        + definition.get("header", "") + "\nkernel void " + definition["name"] + "(\n"
        + ",\n".join(fields) + ") {\n" + definition["source"] + "\n}\n"
    ).encode()


class NativeStacked:
    """One synchronous command submission per target step, including the head."""

    _handle = None
    _owner = None
    _pending = False
    _awaiting = None

    def __init__(self, model):
        self.lib = _library()
        self._handle = self.lib.ink_new()
        if not self._handle:
            self._error()
        self.model = weakref.proxy(model)
        self.buffers = {}
        self.weights = {}
        self.constants = {}
        self.pipelines = {}
        self.plans = {}
        self.steps = 0
        self._cache_layout()
        self.tokens = self._scratch("tokens", _MAX_T, "uint")
        self.parents = self._scratch("parents", _MAX_T, "int")
        self.lag = self._scratch("lag", 4*_MAX_T, "int")
        self.depth = self._scratch("depth", _MAX_T, "uint")
        self.mask = self._scratch("mask", _MAX_T, "uint")
        self.pos = self._scratch("clip_position", 2, "uint")
        self.scores = self._scratch("scores", _MAX_T*model.lm_head.vocab)
        self.choices = self._scratch("choices", _MAX_T, "uint")
        self.hidden = self._scratch("hidden", 50*_MAX_T*_WIDTH)
        self.expanded = self._scratch("expanded", _VISITS*8*_MAX_T, "bool")
        self._ops = []
        self._commit(self.meta)
        self.commit = self._bind_plan()

    @property
    def gpu_seconds(self):
        return self.lib.ink_gpu_seconds(self._handle) if self._handle else 0.0

    def _error(self):
        raise RuntimeError(self.lib.ink_error().decode())

    def close(self):
        if self._handle:
            try:
                self.sync()
            finally:
                self.lib.ink_delete(self._handle)
                self._handle = self.info = None
                self.weights.clear()
                self.buffers.clear()
                self.plans.clear()

    def __del__(self):
        if self._handle:
            self.lib.ink_delete(self._handle)

    def _alloc(self, size, kind, source=None):
        address = ct.c_uint64()
        cpu = self.lib.ink_buffer(self._handle, size * np.dtype(_NP[kind]).itemsize, source, ct.byref(address))
        if not cpu:
            self._error()
        return _Buffer(address.value, cpu, kind, size)

    def _scratch(self, name, size, kind="float"):
        if name not in self.buffers:
            self.buffers[name] = self._alloc(size, kind)
        buf = self.buffers[name]
        if buf.size < size or buf.kind != kind:
            raise ValueError(f"inconsistent scratch buffer {name}")
        return buf

    def _weight(self, x):
        if isinstance(x, _Buffer):
            return x
        key = id(x)
        if key not in self.weights:
            kind = _MSL[x.dtype]
            value = mx.contiguous(x.view(mx.uint16) if kind == "bfloat" else x)
            array = np.asarray(value)
            buf = self._alloc(x.size, kind, array.ctypes.data)
            self.weights[key] = (buf, x, array)
        return self.weights[key][0]

    def _const(self, *values, kind="uint"):
        key = (kind, values)
        if key not in self.constants:
            b = self._alloc(len(values), kind)
            b.view()[:] = values
            self.constants[key] = b
        return self.constants[key]

    def _dispatch(self, shader, threads, groups, *args, independent=False):
        bindings = [self._weight(x) for x in args]
        name = shader if isinstance(shader, str) else shader["name"]
        if name not in self.pipelines:
            source = None if isinstance(shader, str) else _source(shader, bindings)
            idx = self.lib.ink_pipeline(self._handle, source, name.encode())
            if idx < 0:
                self._error()
            self.pipelines[name] = idx
        if len(bindings) > 16:
            raise ValueError("too many Metal arguments")
        dims = (*groups, *([1] * (3-len(groups))))
        # Keep in lockstep with Dispatch in _metal4_stacked.mm. An
        # independent operation reads no writes in the current barrier group.
        self._ops.append([self.pipelines[name], threads, *dims, len(args),
                          *(b.gpu for b in bindings), *([0] * (16-len(args))), int(not independent)])

    def _commit(self, metadata):
        self._dispatch("commit_path", 256, (_STATE//256, _VISITS),
                       self.path, metadata, self.raw, self.conv, self.kv)

    def _bind_plan(self):
        plan = np.asarray(self._ops, np.uint64)
        self._ops = []
        idx = self.lib.ink_prepare(self._handle, plan.ctypes.data, len(plan))
        if idx < 0:
            self._error()
        return idx

    def _run(self, plan, *, skip_first=False, skip_last=False):
        if not self._handle:
            raise RuntimeError("native runner closed")
        if self.lib.ink_run(self._handle, plan, skip_first, skip_last):
            self._error()

    def _cache_layout(self):
        # Per-slot metadata shared by attention, append and path commit:
        # T, length including tree, first position, query position, capacity,
        # sliding flag, split count, offset in half elements. A sliding slot
        # keeps 1024 rows plus 256 append positions and space for a final tree.
        self.meta = self._scratch("meta", _VISITS*8, "uint")
        self.prior = self._scratch("prior", _VISITS*8, "uint")
        self.path = self._scratch("path", _MAX_T+1, "uint")
        self.conv = self._scratch("conv", _VISITS*3*_STATE)
        self.raw = self._scratch("raw", _VISITS*_MAX_T*_STATE)
        self.info = self.meta.view().reshape(_VISITS, 8)
        self.info.fill(0)
        offset = 0
        for slot, i in zip(_SLOTS, _SCHEDULE):
            local = self.model.layers[i].is_sliding
            cap = _LOCAL if local else _GLOBAL
            self.info[slot, 4:] = cap, local, 1, offset
            offset += cap*2048
        self.kv = self._scratch("kv", offset, "half")

    def _slab(self, slot):
        cap = int(self.info[slot, 4])
        return self.kv.at(int(self.info[slot, 7])).view()[:cap*2048].reshape(2, 8, cap, 128)

    def _bind(self, cache):
        if self._owner is cache:
            return
        self.sync()
        cache.sync_native()
        mx.eval(*cache.state)
        conv = self.conv.view().reshape(_VISITS, -1)
        for s, length in enumerate(cache.kv_len):
            if length:
                self._slab(s)[:, :, :length] = np.asarray(cache.kv_f16[s])[:, :, :length]
            j = 0
            for v, width in zip(cache.conv_states[s], _CONV):
                conv[s, j:j+3*width] = np.asarray(v).reshape(-1) if v is not None else 0
                j += 3*width
        self._owner = cache
        cache._native = self

    def sync(self, *, discard=False):
        cache = self._owner
        if cache is None:
            return
        self._owner = cache._native = self._awaiting = None
        if self._pending and not discard:
            self._run(self.commit)
        self._pending = False
        if discard:
            return
        conv = self.conv.view().reshape(_VISITS, -1)
        for s, length in enumerate(cache.kv_len):
            cap = (length+255)//256*256
            cache.kv_cap[s] = cap
            cache.kv_f16[s] = mx.array(self._slab(s)[:, :, :cap].copy())
            j = 0
            for k, width in enumerate(_CONV):
                cache.conv_states[s][k] = mx.array(conv[s, j:j+3*width].reshape(1, 3, width).copy())
                j += 3*width
        mx.eval(*cache.state)

    def _dense(self, stage, x, y, t):
        m, tile, sg, lanes, rows, limit = se._dot_tile(stage.total_out, t, t > 1)
        fids = stage.fids
        shader = se._ds_kernel("dot", stage.n, fids, m, tile, 0, sg, lanes, rows, limit, 1, factory=_shader)
        blocks = sum(min((hi-lo+m-1)//m, limit or stage.total_out) for lo, hi in stage.slices)
        self._dispatch(shader, sg*32, (blocks, (t+tile-1)//tile), x, stage.codes, stage.scales, stage.levels,
                       stage.dims, self._const(stage.total_out, len(stage.slices), t),
                       *(stage.fast_luts[se._DS_LUT[f]] for f in fids if f < 7), y)

    def _rht(self, x, signs, y, t, n, split=False, independent=False):
        maps = fk._rht_maps_qkv_split(t) if split else fk._rht_maps_shared(n, t)
        self._dispatch(fk._make_rht2304_in_kernel(True, factory=_shader), 384, (1, t*n),
                       x, signs, fk._paley_b_flat(_WIDTH), *maps, y, independent=independent)

    def _block(self, query, blocks, n, h, y, t, rows=1, norm=None, independent=False):
        weights = [] if norm is None else [norm]
        self._dispatch(fk._make_block_attn_res_kernel(norm is not None, factory=_shader), 256, (1, t),
                       query, blocks, h, *weights, self._const(n, rows, t), y, independent=independent)

    def _messages(self, h, msgs, dh, dm, fm, t, count, shared):
        norm = self._scratch("msg_norm", 6*_MAX_T*_WIDTH, "bfloat")
        down = self._scratch("msg_down", 3*_MAX_T*64, "bfloat")
        mix = self._scratch("msg_mix", 6*_MAX_T*_WIDTH, "bfloat")
        self._dispatch("msg_norm", 576, (count*t, 2), h, msgs, self._const(t, int(shared)), norm)
        self._dispatch("msg_down", 256, (64, t, count), norm, dh, dm, down)
        self._dispatch("msg_up", 256, (72, t, count), down, fm, mix)
        return mix

    def _attention(self, layer, t, slot, h, blocks, n, msgs, splits):
        b, run = self._scratch, self._dispatch
        cfg = self.model.cfg
        local = layer.is_sliding
        rows = 1 if local else 3
        mix = b("attn_mix", 3*_MAX_T*_WIDTH)
        x = b("attn_input", 3*_MAX_T*_WIDTH)
        norm = layer.in_ln if local else layer.qkv_in_ln
        if layer.attn_in_q is None:
            run("normalize", 576, (t,), h, norm, x)
        elif msgs is not None:
            self._block(layer.attn_in_q, blocks, n, h, mix, t, rows, independent=True)
            fg = self._messages(mix, msgs, layer.qkv_dh3, layer.qkv_dm3, layer.qkv_fm3, t, 3, local)
            run(fk._make_msg_blend_norm_3x_kernel(factory=_shader), 256, (1, 3*t),
                mix, msgs, fg, norm, self._const(t, int(local), int(local)), x)
        elif local:
            self._block(layer.attn_in_q, blocks, n, h, x, t, norm=norm)
        else:
            self._block(layer.attn_in_q, blocks, n, h, mix, t, rows)
            for i in range(3):
                run("normalize", 576, (t,), mix.at(i*t*_WIDTH), layer.norms[i], x.at(i*t*_WIDTH), independent=i>0)

        rx = b("attn_rot", 5*_MAX_T*_WIDTH, "half")
        self._rht(x, layer.qkv_stage.signs_in, rx, t, 5, not local or msgs is not None)
        y = b("qkv", 8576*_MAX_T)
        self._dense(layer.qkv_stage, rx, y, t)
        raw = self.raw.at(slot*_STATE*_MAX_T)
        prev = self.conv.at(slot*_STATE*3)
        q0, k0, v0 = b("q0", 3072*_MAX_T), raw, raw.at(1024*_MAX_T)
        r0, gate = b("r0", 384*_MAX_T), b("gate", 3072*_MAX_T)
        run("unpack_qkv", 256, (12, t), y, q0, k0, v0, r0, gate)
        q, rel = b("q", 3072*_MAX_T), b("rel", 384*_MAX_T)
        new = b("new_kv", 2048*_MAX_T, "half")
        kp, vp = prev, prev.at(3*1024)
        kp_next, vp_next = b("kp", 3072), b("vp", 3072)
        clip = (cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold)
        if local:
            run(fk._make_qkv_rel_prep_sliding_kernel(True, factory=_shader), 128, (1, 32*t),
                y, layer.q_scale, layer.rel_scale, kp, layer.k_conv_w, vp, layer.v_conv_w,
                self._const(t), self._const(*clip, kind="float"), self.lag, q, rel, new, kp_next, vp_next, independent=True)
        else:
            run(fk._make_q_rel_clip_kernel(True, factory=_shader), 128, (1, 24*t),
                q0, layer.q_scale, r0, layer.rel_scale, self.pos,
                self._const(*clip, cfg.log_scaling_alpha, 1.0/cfg.log_scaling_n_floor, kind="float"),
                self.depth, q, rel)
            run(fk._make_kv_dyn_sconv4_norm_kernel(True, factory=_shader), 128, (1, 8*t),
                kp, k0, x.at(t*_WIDTH), layer.k_dyn_st, layer.k_dyn_pr_f16,
                vp, v0, x.at(2*t*_WIDTH), layer.v_dyn_st, layer.v_dyn_pr_f16,
                self._const(t), self._const(clip[0], kind="float"), self.lag, new, kp_next, vp_next, independent=True)
        meta = self.meta.at(8*slot)
        kv = self.kv.at(int(self.info[slot, 7]))
        run("append_kv", 256, (8, t), new, meta, kv)
        attn = b("attn", 3072*_MAX_T)
        if splits == 1:
            run(fk._make_gqa_relpos_sdpa_kernel(True, False, True, factory=_shader), 128, (1, 24*t),
                q, kv, rel, layer.rel_proj_t_f16, x, layer.sink_w_f16, meta, self.depth, self.mask, attn)
        else:
            parts = [b("part_"+key, 16*_MAX_T*width) for key, width in (("m", 24), ("l", 24), ("o", 3072))]
            run(fk._make_gqa_fused_sdpa_kernel(True, "fp16", 1, True, factory=_shader), 128, (1, 8*splits, t),
                q, kv, rel, layer.rel_proj_t_f16, meta, self.depth, self.mask, *parts)
            run(fk._make_gqa_splitk_reduce_kernel(factory=_shader), 128, (1, 24*t),
                *parts, x, layer.sink_w_f16, self._const(t, splits), attn)
        rot = b("out_rot", 3072*_MAX_T, "half")
        run(fk._make_rht3072_gated_kernel(True, factory=_shader), 384, (1, t),
            attn, gate, layer.o_stage.signs_in, fk._paley_b_flat(3072), rot)
        out = raw.at(2048*_MAX_T)
        self._dense(layer.o_stage, rot, out, t)
        post = b("post", _WIDTH*_MAX_T)
        residual = [] if layer.is_block_boundary else [h]
        run(fk._make_short_conv4_res_kernel(bool(residual), True, factory=_shader), 256, (9, t),
            prev.at(2048*3), out, layer.post_attn_conv_w, *residual, self._const(_WIDTH, t),
            self.lag, post, b("post_next", _WIDTH*3))
        return post

    def _experts(self, layer, t, slot, post, blocks, n, msgs, out):
        b, run = self._scratch, self._dispatch
        moe, store = layer.moe, self.model.store
        x, xb, xr = [b(k, _MAX_T*_WIDTH, "half") for k in ("mlp", "xb", "xr")]
        args = layer.post_attn_ln, moe.gu_signs_in, fk._paley_b_flat(_WIDTH)
        if msgs is None:
            run(fk._make_bar_norm_rht_kernel(factory=_shader), 256, (1, t),
                layer.mlp_in_q, blocks, post, *args, self._const(n, t), x, xb)
        else:
            msg = msgs.at(3*t*_WIDTH)
            mix = b("mlp_mix", _MAX_T*_WIDTH)
            self._block(layer.mlp_in_q, blocks, n, post, mix, t)
            fg = self._messages(mix, msg, layer.mlp_dh, layer.mlp_dm, layer.mlp_fm, t, 1, False)
            run(fk._make_msg_blend_norm_rht_kernel(factory=_shader), 256, (1, t),
                mix, msg, fg, *args, x, xb)
        logits, full = b("router", _MAX_T*128), b("full", _MAX_T*_WIDTH)
        run("router", 256, (128, t), x, moe.router, logits, full)
        desc = b("desc", _MAX_T*8*4, "uint")
        weights = b("weights", _MAX_T*8)
        run(rt._router_kernel(True, False, factory=_shader), 32, (1, t), logits, moe.bias, moe.params,
            desc, weights, self.expanded.at(slot*8*t))
        self._rht(full, moe.signs[1, "gu"], xr, t, 1, independent=True)
        gu, dn = [b(k, 8*_MAX_T*_WIDTH) for k in ("gu", "dn")]
        project = store.pinned[moe.layer], store.arena_u32, desc

        # The paired base LUT works on both projections. Keep the eight
        # reduction lanes and distribute a single row per lane group.
        def project_rows(name, cols, share, a, b, result):
            shader = rt._stacked_kernel(cols, _WIDTH, tuple(store.offsets[name]), share, 8, 1, 4, True,
                                        factory=_shader)
            run(shader, 128, (144, 8*t), a, b, *project, *moe.gu_luts, result)

        project_rows("gu", _WIDTH, 8, xb, xr, gu)
        mid = [b(k, 8*_MAX_T*1152, "half") for k in ("mid_b", "mid_r")]
        run(rt._dual_swiglu_kernel(factory=_shader), 288, (1, 8*t),
            gu, moe.signs[0, "dn"], moe.signs[1, "dn"], hadamard_factors_mx(1152)[2], moe.caps, *mid)
        project_rows("dn", 1152, 1, *mid, dn)
        offset = slot*_STATE+2048+_WIDTH
        run(fk._make_moe_wsum_sconv4_res_kernel(True, factory=_shader), 64, (36,), dn, weights,
            self.conv.at(offset*3), layer.post_mlp_conv_w, post, self._const(t), self.lag,
            out, b("mlp_next", _WIDTH*3), self.raw.at(offset*_MAX_T))

    def _head(self, t, h):
        head = self.model.lm_head
        b, run = self._scratch, self._dispatch
        both = b("head_rot", _MAX_T*2*_WIDTH, "half")
        self._rht(h, head.signs, both, t, 2)
        self._dense(head.coarse_stage, both, self.scores, t)
        vocab, k = head.vocab, head.topk
        blocks = (vocab+2047)//2048
        state = b("radix", _MAX_T*3, "uint")
        hist = b("hist", _MAX_T*blocks*256, "uint")
        offsets = b("offsets", _MAX_T*blocks*2, "uint")
        for shift in (24, 16, 8, 0):
            cfg = self._const(vocab, k, blocks, shift)
            run("histogram", 256, (blocks, t), self.scores, cfg, state, hist)
            run("cutoff", 256, (t,), hist, cfg, state, offsets)
        ids = b("shortlist", _MAX_T*k, "uint")
        run("shortlist", 256, (blocks, t), self.scores, cfg, state, offsets, ids)
        delta = b("delta", _MAX_T*k)
        run(rt._indexed_refine_kernel(_WIDTH, head._device_rows.shape[-1], k, factory=_shader),
            64, ((k+7)//8, t), both.at(t*_WIDTH), head._device_rows, ids,
            head.coarse_stage.fast_luts["rtr3_g2"], delta)
        run("refine", 256, ((k+255)//256, t), ids, delta, cfg, self.scores)
        run("softcap", 256, ((vocab+255)//256, t), cfg, self.scores)
        run("choose", 256, (t,), self.scores, cfg, self.choices)
        run("walk", 1, (1,), self.choices, self.tokens, self.parents, self.meta, self.path)

    def _plan(self, t, splits):
        # The same plan handles both kinds of target draw. The first
        # commit runs only for pending host choices, the last only when
        # the target path is known on the GPU.
        self._ops = []
        self._commit(self.prior)
        model = self.model
        embed = model.embed
        if "embed" not in self.buffers:
            length = embed.scales_offset + embed.rows*embed.scale_stride
            table = self._scratch("embed", length, "uchar")
            table.view()[:] = np.frombuffer(embed.mapping, np.uint8, length)
        table = self.buffers["embed"]
        h = self.hidden
        self._dispatch("embed", 576, (t,), self.tokens, table, table.at(embed.scales_offset), embed.norm, h)
        n = 0
        blocks = self._scratch("blocks0", 4*_MAX_T*_WIDTH)
        msgs = self._scratch("msgs", 4*_MAX_T*_WIDTH)
        for visit, (i, slot) in enumerate(zip(_SCHEDULE, _SLOTS)):
            layer = model.layers[i]
            if visit == 6:
                pre_h, pre_blocks = h, blocks
            if visit in (18, 30):
                prev_h, prev_blocks = h, blocks.at(2*t*_WIDTH)
                h, n = pre_h, 1
                blocks = self._scratch(f"blocks{visit}", 4*_MAX_T*_WIDTH)
                self._dispatch("copy_rows", 192, (3*t,), pre_blocks, blocks)
            cross = 18 <= visit < 42
            if cross:
                query = self._weight(model.message_in_q).at((i-6)*4*_WIDTH)
                self._block(query, prev_blocks, 1, prev_h, msgs, t, 4)
            count = min(splits, 4) if layer.is_sliding else splits
            post = self._attention(layer, t, slot, h, blocks, n, msgs if cross else None, count)
            if layer.is_block_boundary:
                self._dispatch("copy_rows", 192, (3*t,), h, blocks.at(n*t*_WIDTH), independent=True)
                n += 1
            h = self.hidden.at((visit+1)*_MAX_T*_WIDTH)
            self._experts(layer, t, slot, post, blocks, n, msgs if cross else None, h)
        final = self.hidden.at(49*_MAX_T*_WIDTH)
        self._block(model.final_in_q, blocks, n, h, final, t, norm=model.final_norm_w)
        self._head(t, final)
        self._commit(self.meta)
        return self._bind_plan()

    def prepare(self, t, position):
        if not self._handle or not 1 <= t <= _MAX_T or not 0 <= position <= _GLOBAL-t:
            raise ValueError("invalid native decode position or width")
        splits = (1, 4, 8, 16)[bisect_right(fk.DECODE_SPLIT_BOUNDARIES, position+1)]
        if (t, splits) not in self.plans:
            self.plans[t, splits] = self._plan(t, splits)
        return splits, self.plans[t, splits]

    def _advance(self, count):
        cache = self._owner
        cache.seq_len += count
        for slot, length in enumerate(cache.kv_len):
            new = length+count
            if cache.kv_is_sliding[slot] and new > 1280:
                cache.kv_start[slot] += new-1024
                new = 1024
            cache.kv_len[slot] = new
            if new > cache.kv_cap[slot]:
                cache.kv_cap[slot] = (new+255)//256*256

    def accept(self, path):
        """Sampled/forced choices arrive from the host, as in Turbo4.

        Fold this gather into the start of the next submission. An intervening
        snapshot flushes it before exposing any MLX array.
        """
        if self._awaiting is None or path not in self._awaiting:
            raise ValueError("expected a causal path from the current verification tree")
        self._awaiting = None
        self.path.view()[:1+len(path)] = [len(path), *path]
        self._pending = True
        self._advance(len(path))

    def step(self, tokens, cache, spec, taps, *, greedy, defer=False, eos=()):
        t = len(tokens)
        if min(tokens) < 0 or max(tokens) >= self.model.embed.rows:
            raise ValueError("out-of-range embedding IDs")
        splits, plan = self.prepare(t, cache.seq_len)
        if self._awaiting is not None:
            raise RuntimeError("commit the previous verification tree before decoding")
        spec = spec or fk.make_tree_spec((-1,))
        if t != spec["T"] or (not greedy and not defer and t > 1):
            raise ValueError("invalid verification tree or commit mode")
        self._bind(cache)
        if self._pending:
            self.prior.view()[:] = self.meta.view()
        self.tokens.view()[:t] = tokens
        parents = spec["parents"]
        if eos:
            parents = [-1 if tok in eos else p for tok, p in zip(tokens, parents)]
        self.parents.view()[:t] = parents
        self.lag.view()[:4*t] = np.asarray(spec["lag_mx"])
        self.depth.view()[:t] = np.asarray(spec["depth_mx"])
        self.mask.view()[:t] = np.asarray(spec["mask_mx"])
        self.pos.view()[:] = 0, cache.seq_len
        self.info[:, 0] = t
        self.info[:, 1] = cache.kv_len
        self.info[:, 1] += t
        self.info[:, 2] = cache.kv_start
        self.info[:, 3] = cache.seq_len
        self.info[:, 6] = splits
        if splits > 4:
            self.info[self.info[:, 5] == 1, 6] = 4
        self._run(plan, skip_first=not self._pending, skip_last=defer)
        self._pending = False
        self.steps += 1
        if defer:
            self._awaiting = spec["paths"]
        else:
            self._advance(int(self.path.view()[0]))
        head = self.model.lm_head
        head.tokens += t
        head.lru_hits += t*head.topk
        store = self.model.store
        store.token_visits += t*_VISITS
        store.base_pinned_hits += t*8*_VISITS
        expanded = int(self.expanded.view()[:t*8*_VISITS].sum())
        store.expanded += expanded
        store.res_lru_hits += expanded
        embed = self.model.embed
        embed.lookups += t
        embed.bytes_requested += t*(embed.stride+embed.scale_stride)
        if greedy:
            result = self.choices.view()[:t].tolist()
        else:
            result = mx.array(self.scores.view()[:t*head.vocab].reshape(t, head.vocab).copy())
        hidden = None
        if taps:
            # The next pass starts at the saved pre-loop hidden state.
            rows = [6 if v in (18, 30) else 49 if v == 48 else v for v in taps]
            states = self.hidden.view().reshape(50, _MAX_T, _WIDTH)
            hidden = mx.array(states[rows, :t].transpose(1, 0, 2).copy())
        return result, hidden


def _supported(model):
    cfg, head = model.cfg, model.lm_head
    if sys.platform != "darwin" or int(platform.mac_ver()[0].split(".")[0]) < 26:
        return False
    device = mx.device_info()
    if device.get("memory_size", 0) < 24 * 2**30 or not fk._has_mpp():
        return False
    if (cfg.hidden_size, cfg.num_hidden_layers, cfg.loop_start, cfg.loop_end, cfg.loop_passes,
            cfg.loop_gate_rank, cfg.n_layers_per_attn_res_block, cfg.sliding_window_size,
            cfg.num_experts_per_tok, cfg.n_routed_experts, cfg.intermediate_size) != (
            _WIDTH, 24, 6, 18, 3, 64, 6, 1024, 8, 128, 1152):
        return False
    if (cfg.shared_loop_kv or cfg.global_kv_plan or cfg.rms_norm_eps != 1e-6
            or model.embed.group_size != 64 or head.cap != 30 or not head.resident
            or head._device_rows is None or head.coarse_stage is None
            or not head.coarse_stage._use_evolved or head.coarse_stage._matrix_luts
            or head.vocab != 200058 or not 0 < head.topk <= head.vocab
            or tuple(cfg.local_layer_ids) != tuple(i for i in range(24) if i%6 != 5)):
        return False
    return all(
        not any(rot is not None for rot in layer.qkv_out_rots) and layer.o_out_rot is None
        and layer.moe.gu_luts[0].size == 8192
        and (layer.attn_in_q is None) == (i == 0)
        and all(stage._use_evolved and not stage._matrix_luts for stage in (layer.o_stage, layer.qkv_stage))
        for i, layer in enumerate(model.layers)
    )


def get_runner(model, cache, t):
    """Fail closed before dispatch. Never retry a submitted step on stale state."""
    if (getattr(model, "active_memory_preset", None) != "all"
            or os.getenv("LAMQ_DISABLE_NATIVE_M4") == "1"
            or not model._fast or not model.store.resident or model.cfg.global_kv_mode != "fp16"
            or not 1 <= t <= _MAX_T or not cache.seq_len or cache.seq_len+t > _GLOBAL
            or cache._spec_recording or model.split is not None or model.l18_memory is not None
            or model._native_error or any(layer.user_loras for layer in model.layers)
            or os.getenv("LAMQ_FUSED_SDPA", "1") != "1"):
        return None
    try:
        if model._native is None:
            if not _supported(model):
                return None
            model._native = NativeStacked(model)
        model._native.prepare(t, cache.seq_len)
        return model._native
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError, KeyError, MemoryError) as exc:
        model._native_error = str(exc) or type(exc).__name__
        if model._native is not None:
            model._native.close()
            model._native = None
        return None
