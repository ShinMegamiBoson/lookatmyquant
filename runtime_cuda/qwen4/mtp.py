"""Packed, single-layer native multi-token prediction for Qwen4."""
from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .codec import read_qwen4_mtp_meta
from .model import Qwen4Cache, Qwen4CUDAModel, Qwen4DecoderLayer, Qwen4GatedResidual, qwen4_rms_norm


class Qwen4NativeMTPCacheCUDA(Qwen4Cache):
    """One attention layer. Slot zero is paired with the second prompt token."""

    def __init__(self, config, device, max_seq=2048, batch_size=1):
        super().__init__(config, batch_size=batch_size, device=device, max_seq=max_seq)
        # A group starts one token later than the corresponding physical target
        # slot. Keep its actual rotary phases, including multimodal positions.
        self._set_qsa_mrope(True)
        ring = self.qsa_k_raw[0]
        self.raw_history = ring.new_empty((batch_size, self.cap, ring.shape[-1]))
        self.last_hidden = None

    @property
    def seen(self):
        return self.seen_tokens

    def ensure_capacity(self, needed):
        if needed > self.cap:
            super().ensure_capacity(needed)
            new = self.raw_history.new_empty((self.batch_size, self.cap, self.raw_history.shape[-1]))
            new[:, :self.seen].copy_(self.raw_history[:, :self.seen])
            self.raw_history = new

    def truncate(self, pos):
        if not 0 <= pos <= self.seen:
            raise ValueError(f"cannot truncate native MTP cache of length {self.seen} to {pos}")
        if pos == self.seen:
            return
        ring = self.qsa_k_raw[0]
        first = max(0, pos - self.raw_ring)
        if pos < self.raw_ring:
            ring[:, pos:].zero_()
        slots = torch.arange(first, pos, device=self.device) % self.raw_ring
        ring.index_copy_(1, slots, self.raw_history[:, first:pos])
        self.seen_tokens = pos
        self.last_hidden = None

    def clear(self):
        self.truncate(0)
        self.rope_delta = 0
        self.last_hidden = None

    def _snapshot_views(self, n):
        yield from super()._snapshot_views(n)
        yield "raw_history", self.raw_history[:, :n]

    def snapshot_cpu(self):
        snap = super().snapshot_cpu()
        if self.last_hidden is not None:
            snap["last_hidden"] = self.last_hidden.detach().to("cpu", copy=True).contiguous()
        return {"draft." + key: tensor for key, tensor in snap.items()}

    def restore_from_snapshot(self, tensors):
        snap = {key[6:]: value for key, value in tensors.items() if key.startswith("draft.")}
        super().restore_from_snapshot(snap)
        last = snap.get("last_hidden")
        self.last_hidden = None if last is None else last.to(self.device, copy=True)

    def restore(self, tensors, seen):
        if int(tensors["draft.seen_tokens"].item()) != seen:
            raise ValueError("native MTP prompt snapshot length disagrees with the target prefix")
        self.restore_from_snapshot(tensors)


class Qwen4NativeMTPCUDA:
    needs_wide_hidden = True
    default_draft_steps = 3

    def __init__(self, directory, target):
        self.packed_dir = Path(directory)
        manifest = (self.packed_dir / "manifest.json").read_bytes()
        if json.loads(manifest).get("format") != "qwen4-mtp-1":
            raise ValueError(f"expected a qwen4-mtp-1 bundle in {directory}")
        self._prefix_identity = (str(self.packed_dir.resolve()), sha256(manifest).hexdigest())
        self.device = torch.device(target.device)
        self.embed, self.lm_head = target.embed, target.lm_head
        meta = read_qwen4_mtp_meta(directory, target.config)
        self.config = replace(target.config, num_hidden_layers=1, layer_types=("full_attention",), ple_layer_ids=())
        packed = load_file(str(self.packed_dir / "layer_00_packed.safetensors"))
        luts = {key: value.to(self.device) for key, value in load_file(str(self.packed_dir / "luts.safetensors")).items()}
        steering = load_file(str(self.packed_dir / "steering.safetensors"))
        # The packer stores losslessly representable BF16 steering rows as FP16.
        for key, tensor in steering.items():
            if tensor.dtype == torch.float16:
                steering[key] = tensor.to(getattr(torch, meta["steering_dtypes"][key]))
        self.layer = Qwen4DecoderLayer(
            0, packed, meta, steering, luts, self.config, self.device, native_mtp=True,
        )
        self.final_mixer = Qwen4GatedResidual(
            "mtp.hyper_connection_mixer", None, None, None, steering, luts, self.config,
            self.device, use_combine=False, exact=True,
        )
        self.embedding_norm = steering["mtp.pre_fc_norm_embedding.weight"].to(self.device)
        self.hidden_norm = steering["mtp.pre_fc_norm_hidden.weight"].to(self.device)
        if self.hidden_norm.numel() == self.config.hidden_size:
            self.hidden_norm = self.hidden_norm.repeat(self.config.hc_count)
        self.fc_embedding = steering["mtp.fc_embedding.weight"].to(self.device)
        self.fc_hidden = steering["mtp.fc_hidden.weight"].to(self.device)
        dim = int(self.config.head_dim * self.config.partial_rotary_factor)
        theta = self.config.mtp_rope_theta or self.config.rope_theta
        self.inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=self.device, dtype=torch.float32) / max(dim, 1)))

    def make_cache(self, max_seq=2048, *, batch_size=1):
        return Qwen4NativeMTPCacheCUDA(self.config, self.device, max_seq, batch_size)

    def _body(self, emb, hidden, cache, start, pos_t, rope_pos, sparse, mix):
        cfg = self.config
        if rope_pos.ndim == 2:
            cos, sin = Qwen4CUDAModel._interleaved_rope(self, rope_pos)
        else:
            freq = torch.outer(rope_pos.float(), self.inv_freq)
            angles = torch.cat((freq, freq), dim=-1).unsqueeze(0)
            cos, sin = angles.cos().to(emb.dtype), angles.sin().to(emb.dtype)
        en = qwen4_rms_norm(emb, self.embedding_norm, cfg.rms_norm_eps)
        hn = qwen4_rms_norm(hidden, self.hidden_norm, cfg.rms_norm_eps, group_size=cfg.hidden_size)
        hn = hn.unflatten(-1, (cfg.hc_count, cfg.hidden_size))
        wide = (F.linear(en, self.fc_embedding).unsqueeze(-2) + F.linear(hn, self.fc_hidden)).flatten(-2)
        wide = self.layer.forward_pass1(wide, None, cos, sin, None, None, cache, start_pos=start,
                                        pos_t=pos_t, use_qsa_sparse=sparse)
        return self.final_mixer(wide) if mix else None, wide

    @torch.no_grad()
    def step(self, tok_emb, h_wide, kv_cache=None, *, position_ids_3d=None, rope_delta=None,
             use_cuda_graph=True, logits=True, position=None):
        """Return scores and the next wide residual. logits=None returns the mixed
        hidden state for fused argmax. logits=False skips the head and mixer during prefill."""
        cfg = self.config
        if tok_emb.ndim != 3 or not tok_emb.shape[1] or tok_emb.shape[-1] != cfg.hidden_size:
            raise ValueError("expected native MTP token embeddings of shape [batch, length, hidden_size]")
        batch, length, _ = tok_emb.shape
        if h_wide.shape != (batch, length, cfg.hc_count * cfg.hidden_size):
            raise ValueError("native MTP requires the full pre-mixer residual for each token")
        cache = kv_cache if kv_cache is not None else self.make_cache(length, batch_size=batch)
        if cache.batch_size != batch:
            raise ValueError("native MTP cache batch size differs from the inputs")
        start, end = cache.seen, cache.seen + length
        if position is not None and position != start + 1:
            raise ValueError(f"expected native MTP token position {start + 1}, got {position}")
        delta = cache.rope_delta if rope_delta is None else int(rope_delta)
        rope_start = start + 1 + delta
        if position_ids_3d is None and rope_start < 0:
            raise ValueError("native MTP continuation starts before rotary position zero")
        image_positions = (None if position_ids_3d is None else
                           Qwen4CUDAModel._positions_3d(position_ids_3d, length).to(self.device))
        cache.ensure_capacity(end)
        cache.rope_delta = delta
        sparse, mix = end > cfg.indexer_budget, logits is not False
        tok_emb = tok_emb.to(device=self.device, dtype=torch.bfloat16)
        h_wide = h_wide.to(device=self.device, dtype=torch.bfloat16)
        capture = (use_cuda_graph and batch == length == 1 and self.device.type == "cuda"
                   and self.layer.mlp._fast_moe)
        if capture:
            key = (sparse, mix, image_positions is not None)
            entry = cache._cg_map.get(key)
            if entry is None:
                emb_in, hidden_in = tok_emb.contiguous().clone(), h_wide.contiguous().clone()
                pos_in = torch.full((1,), start, device=self.device, dtype=torch.long)
                rope_in = torch.full_like(pos_in, rope_start) if image_positions is None else image_positions.clone()
                side = torch.cuda.Stream(device=self.device)
                side.wait_stream(torch.cuda.current_stream(self.device))
                # All writes for a one-token QSA step are idempotent at the same slot.
                with torch.cuda.stream(side):
                    self._body(emb_in, hidden_in, cache, start, pos_in, rope_in, sparse, mix)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=side):
                    outputs = self._body(emb_in, hidden_in, cache, start, pos_in, rope_in, sparse, mix)
                torch.cuda.current_stream(self.device).wait_stream(side)
                entry = cache._cg_map[key] = (graph, emb_in, hidden_in, pos_in, rope_in, outputs)
            graph, emb_in, hidden_in, pos_in, rope_in, outputs = entry
            emb_in.copy_(tok_emb)
            hidden_in.copy_(h_wide)
            pos_in.fill_(start)
            if image_positions is None:
                rope_in.fill_(rope_start)
            else:
                rope_in.copy_(image_positions)
            graph.replay()
            mixed, wide = outputs
        else:
            rope_pos = (torch.arange(rope_start, rope_start + length, device=self.device)
                        if image_positions is None else image_positions)
            mixed, wide = self._body(tok_emb, h_wide, cache, start, None, rope_pos, sparse, mix)
        cache.seen_tokens = end
        return (self.lm_head(mixed) if logits is True else mixed), wide
