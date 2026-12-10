"""The one-layer Qwen4 native multi-token predictor on Apple Silicon."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import mlx.core as mx

from runtime_cuda.qwen4.codec import is_rtr_fmt, qwen4_drafter_format, read_qwen4_mtp_meta

from ..inkling.fast_kernels import build_fast_luts
from .model import (
    Qwen4CacheMLX,
    Qwen4DecoderLayerMLX,
    Qwen4DrafterMLX,
    Qwen4GatedResidualMLX,
    _Qwen4RotaryMLX,
    _pad_capacity,
    _steering_linear,
    _write_ring,
    qwen4_rms_norm_mx,
)


class Qwen4NativeMTPCacheMLX(Qwen4CacheMLX):
    """One full-attention layer. Slot zero holds the second prompt token."""

    def __init__(self, cfg, max_seq=2048):
        super().__init__(cfg, max_seq=max_seq, kv_mode="bf16")

    def clear(self):
        super().clear()
        self.last_hidden = None
        self.raw_history = None

    @property
    def seen(self):
        return self.seen_tokens

    def write_raw_ring(self, li, ring, raw, start):
        # A rewind can land inside any compressed group. Keep its original
        # members and their image/text rotations, even after the ring wraps.
        if self.raw_history is None:
            self.raw_history = mx.zeros((raw.shape[0], self.cap, raw.shape[2]), dtype=raw.dtype)
        self.raw_history[:, start:start + raw.shape[1]] = raw
        super().write_raw_ring(li, ring, raw, start)

    def ensure_capacity(self, needed, batch_size=None):
        if batch_size is not None and self.raw_history is not None and self.raw_history.shape[0] != batch_size:
            raise ValueError("Native MTP cache batch size changed during inference")
        old_cap = self.cap
        super().ensure_capacity(needed, batch_size)
        if self.cap != old_cap and self.raw_history is not None:
            self.raw_history = _pad_capacity(self.raw_history, 1, self.cap)

    def truncate(self, pos: int):
        if not isinstance(pos, int) or not 0 <= pos <= self.seen:
            raise ValueError(f"Cannot truncate native MTP cache from {self.seen} to {pos}")
        if pos == self.seen:
            return
        first = max(0, pos - self.raw_ring)
        ring = mx.zeros_like(self.qsa_k_raw[0])
        if pos:
            ring = _write_ring(ring, self.raw_history[:, first:pos], first)
        self.qsa_k_raw[0] = ring
        self.seen_tokens = pos
        self.last_hidden = None

    def pending_arrays(self):
        return self.k_cache, self.v_cache, self.qsa_k_cmp, self.qsa_k_raw, self.raw_history

    def snapshot_cpu(self, n_tokens=None):
        snap = super().snapshot_cpu(n_tokens)
        snap["raw_history"] = None if self.raw_history is None else mx.array(self.raw_history[:, :self.seen])
        snap["last_hidden"] = self.last_hidden
        mx.eval(snap)
        return snap

    def restore_from_snapshot(self, snap):
        super().restore_from_snapshot(snap)
        raw = snap["raw_history"]
        self.raw_history = None if raw is None else _pad_capacity(raw, 1, self.cap)
        self.last_hidden = snap["last_hidden"]


class Qwen4NativeMTPMLX:
    """Project a shifted token and wide target residual, then predict the following token."""

    needs_wide_hidden = True
    default_draft_steps = 3

    def __init__(self, directory, target):
        directory = Path(directory)
        meta = read_qwen4_mtp_meta(directory, target.config)
        self.config = replace(target.config, num_hidden_layers=1, layer_types=("full_attention",), ple_layer_ids=())
        self._prefix_identity = uuid4().hex
        self.embed = target.embed
        self.lm_head = target.lm_head
        theta = self.config.mtp_rope_theta or self.config.rope_theta
        self.rotary = (target if isinstance(target, _Qwen4RotaryMLX) and theta == self.config.rope_theta
                       else _Qwen4RotaryMLX(self.config, theta))

        luts = mx.load(str(directory / "luts.safetensors"))
        fast_luts = build_fast_luts({k: v.astype(mx.float16) for k, v in luts.items() if is_rtr_fmt(k)})
        packed = mx.load(str(directory / "layer_00_packed.safetensors"))
        steering = mx.load(str(directory / "steering.safetensors"))
        # The packer stores BF16 steering rows as FP16 when the conversion is lossless.
        for key, dtype in meta.get("steering_dtypes", {}).items():
            if steering[key].dtype == mx.float16:
                steering[key] = steering[key].astype(getattr(mx, dtype))
        self.norm_embedding = steering["mtp.pre_fc_norm_embedding.weight"]
        self.norm_hidden = steering["mtp.pre_fc_norm_hidden.weight"].reshape(-1, self.config.hidden_size)
        self.fc_embedding = steering["mtp.fc_embedding.weight"]
        self.fc_hidden = steering["mtp.fc_hidden.weight"]
        self.layer = Qwen4DecoderLayerMLX(0, packed, meta, steering, luts, fast_luts, self.config,
                                          prefix="mtp.layers.0")
        self.final_mixer = Qwen4GatedResidualMLX("mtp.hyper_connection_mixer", None, None, None, steering,
                                                luts, fast_luts, self.config, use_combine=False)

    def make_cache(self, max_seq=2048):
        return Qwen4NativeMTPCacheMLX(self.config, max_seq)

    def step(self, tok_emb, h_wide, kv_cache=None, *, logits=True, position=None, position_ids_3d=None,
             rope_delta=None):
        """Return optional draft logits and the wide residual for the next proposal."""
        cfg = self.config
        if tok_emb.ndim != 3 or tok_emb.shape[-1] != cfg.hidden_size or not tok_emb.shape[1]:
            raise ValueError("Expected token embeddings of shape [batch, length, hidden_size]")
        batch, length, _ = tok_emb.shape
        if h_wide.shape != (batch, length, cfg.hc_count * cfg.hidden_size):
            raise ValueError("Expected matching wide hidden states with one residual per hyper-connection stream")
        if kv_cache is None:
            kv_cache = self.make_cache(length)
        start = kv_cache.seen
        if position is not None and position != start + 1:
            raise ValueError(f"Expected absolute next position {start + 1}, got {position}")
        delta = kv_cache.rope_delta if rope_delta is None else int(rope_delta)
        cos, sin = self.rotary.angles(start + 1, length, delta, position_ids_3d)
        kv_cache.ensure_capacity(start + length, batch_size=batch)

        hidden = h_wide.reshape(batch, length, cfg.hc_count, cfg.hidden_size)
        hn = qwen4_rms_norm_mx(hidden, self.norm_hidden, cfg.rms_norm_eps)
        en = qwen4_rms_norm_mx(tok_emb, self.norm_embedding, cfg.rms_norm_eps)
        h = (_steering_linear(en, self.fc_embedding)[:, :, None] + _steering_linear(hn, self.fc_hidden))
        h = self.layer.forward_pass1(h.reshape(h_wide.shape), None, cos, sin, self.rotary.cos_table,
                                     self.rotary.sin_table, kv_cache, start_pos=start, custom_rope=True)
        kv_cache.seen_tokens = start + length
        kv_cache.rope_delta = delta
        kv_cache.last_hidden = None  # Only the target can supply the next teacher-forced residual.
        mixed = self.final_mixer(h) if logits is not False else None
        return (self.lm_head(mixed) if logits is True else mixed), h


def load_qwen4_drafter_mlx(directory, target):
    directory = Path(directory)
    fmt = qwen4_drafter_format(directory)
    if fmt == "qwen4-mtp-1":
        return Qwen4NativeMTPMLX(directory, target)
    if fmt == "qwen4-drafter-nvfp4r-1":
        return Qwen4DrafterMLX(directory)
    raise ValueError(f"Unsupported Qwen4 drafter format {fmt!r}")
