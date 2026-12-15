"""DeepSeek V4.1 Flash. The same layer equations drive PyTorch and native MLX."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from deepseek_v41.arch import (
    FP4,
    DeepSeekCore,
    DeepSeekV41Config,
    ExpertBank,
    TensorOps,
    _Cache,
    normalize_checkpoint,
)

from . import triton_kernels as fast
from . import vision
from .disk_stores import NgramHashState

E4, E8 = torch.float8_e4m3fn, torch.float8_e8m0fnu


@lru_cache(None)
def _fp4_table(device):
    return torch.tensor(FP4, device=device, dtype=torch.float32)


def _decode_scale(s, fmt=E8):
    if s.dtype in (torch.int8, torch.uint8):
        s = s.view(fmt)
    return s.float()


def dequant_mxfp4(weight, scale, group_size=32):
    """Low nibble first. Broadcast over any leading batch/expert dimensions."""
    if weight.device.type == "mps":
        return dequant_mxfp4(weight.cpu(), scale.cpu(), group_size).to(weight.device)
    w = weight.view(torch.uint8)
    ids = torch.stack((w & 15, w >> 4), -1).flatten(-2)
    vals = _fp4_table(w.device)[ids.long()].unflatten(-1, (-1, group_size))
    return (
        vals * _decode_scale(scale, E4 if group_size == 16 else E8)[..., None]
    ).flatten(-2)


def dequant_fp8_block(weight, scale, block_size=32):
    if weight.device.type == "mps":
        return dequant_fp8_block(weight.cpu(), scale.cpu(), block_size).to(
            weight.device
        )
    x = (
        weight.view(E4).float()
        if weight.dtype in (torch.int8, torch.uint8)
        else weight.float()
    )
    m, n = x.shape[-2:]
    s = _decode_scale(scale)
    if m % block_size == n % block_size == 0:
        y = x.reshape(
            *x.shape[:-2], m // block_size, block_size, n // block_size, block_size
        )
        return (y * s[..., :, None, :, None]).reshape_as(x)
    return (
        x
        * s.repeat_interleave(block_size, -2).repeat_interleave(block_size, -1)[
            ..., :m, :n
        ]
    )


def _pack_fp4(x, group):
    if x.device.type == "mps":
        return tuple(z.to(x.device) for z in _pack_fp4(x.cpu(), group))
    z = x.float().unflatten(-1, (-1, group))
    a = z.abs().amax(-1)
    if group == 16:
        s = (a.clamp_min(6 * 2.0**-9) / 6).to(E4)
    else:
        s = torch.exp2(torch.ceil(torch.log2(a.clamp_min(6 * 2.0**-126) / 6))).to(E8)
    v = (z / s.float()[..., None]).flatten(-2)
    # At midpoints alternate the direction of rounding (ties to even).
    y = v.abs()
    idx = (
        (y > 0.25).byte()
        + (y >= 0.75)
        + (y > 1.25)
        + (y >= 1.75)
        + (y > 2.5)
        + (y >= 3.5)
        + (y > 5)
        + ((v < 0).byte() << 3)
    )
    return idx[..., ::2] | (idx[..., 1::2] << 4), s.view(torch.uint8)


def quant_mxfp4(x):
    data, scales = _pack_fp4(x, 32)
    return data.view(torch.int8), scales.view(E8)


def fp8_activation(x):
    if x.device.type == "mps":
        return fp8_activation(x.cpu()).to(x.device)
    z = x.float().unflatten(-1, (-1, 32))
    s = torch.exp2(torch.ceil(torch.log2(z.abs().amax(-1, True).clamp_min(1e-4) / 448)))
    return ((z / s).clamp(-448, 448).to(E4).float() * s).flatten(-2).to(x.dtype)


def resolve_devices(c, device_map="auto", resident_bytes=None):
    if device_map == "auto":
        if not torch.cuda.is_available():
            device_map = "cpu"
        elif torch.cuda.device_count() > 1 and (
            resident_bytes is None or resident_bytes > torch.cuda.mem_get_info(0)[0]
        ):
            device_map = ("cuda:0", "cuda:1")
        else:
            device_map = "cuda:0"
    devs = device_map if isinstance(device_map, (tuple, list)) else [device_map]
    if len(devs) not in (1, 2):
        raise ValueError("expected one device or an encoder/decoder pair")
    return tuple(
        torch.device(devs[int(len(devs) == 2 and i >= c.n_layers // 2)])
        for i in range(c.n_layers)
    )


@lru_cache(64)
def _freqs(dim, base, original, factor, fast, slow):
    f = 1 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original:

        def corr(r):
            return dim * math.log(original / (r * 2 * math.pi)) / (2 * math.log(base))

        lo, hi = max(math.floor(corr(fast)), 0), min(math.ceil(corr(slow)), dim - 1)
        smooth = 1 - ((torch.arange(dim // 2) - lo) / max(hi - lo, 1e-3)).clamp(0, 1)
        f = f / factor * (1 - smooth) + f * smooth
    return f


class TorchOps(TensorOps):
    multi_device = True
    fast = fast
    freqs = staticmethod(_freqs)
    hash_state = NgramHashState
    linear = staticmethod(F.linear)
    host_ids = staticmethod(
        lambda x: torch.as_tensor(x, dtype=torch.long, device="cpu")
    )
    xp, int, fp32, bf16 = torch, torch.int32, torch.float32, torch.bfloat16
    compact = staticmethod(lambda x: x.clone())

    @staticmethod
    def engram_decode(w, s, dim):
        if w.shape[-1] == dim // 2:
            return dequant_mxfp4(w, s).bfloat16()
        return (
            (w.view(E4).float().unflatten(-1, (-1, 32)) * _decode_scale(s)[..., None])
            .flatten(-2)
            .bfloat16()
        )

    cat = staticmethod(torch.cat)
    stack = staticmethod(torch.stack)
    clip = staticmethod(torch.clamp)
    amax = staticmethod(torch.amax)
    native_softplus = staticmethod(F.softplus)
    take = staticmethod(lambda x, i: x.gather(-1, i.long()))
    broadcast = staticmethod(torch.broadcast_to)
    float = staticmethod(lambda x: x.float())
    cast = staticmethod(lambda x, dtype: x.to(dtype))
    fp8 = staticmethod(fp8_activation)
    fp4pack = staticmethod(_pack_fp4)
    fp4decode = staticmethod(dequant_mxfp4)
    fp8decode = staticmethod(dequant_fp8_block)
    move = staticmethod(lambda x, device: x.to(device))
    host = staticmethod(lambda x: x.detach().cpu())
    materialize = staticmethod(lambda *x: None)

    def __init__(self, device="cpu", dtype=torch.float32, repro=False):
        self.device = torch.device(device)
        self.dtype, self.repro = dtype, repro
        self.fast_bf16 = (
            not repro and self.device.type == "cuda" and dtype == torch.bfloat16
        )
        self.triton = self.fast_bf16 and fast.available(self.device)
        self.tables = {}

    @property
    def exp_table(self):
        if self.device not in self.tables:
            self.tables[self.device] = torch.exp(-torch.arange(1409) / 16).to(
                self.device
            )
        return self.tables[self.device]

    def array(self, x, dtype=None):
        return torch.as_tensor(x, device=self.device, dtype=dtype)

    def full(self, shape, value, dtype):
        return torch.full(shape, value, device=self.device, dtype=dtype)

    def arange(self, n):
        return torch.arange(n, device=self.device, dtype=torch.int32)

    def scatter_mask(self, s, idx):
        return torch.zeros_like(s, dtype=torch.bool).scatter_(
            -1, idx.long(), self.take(s, idx) > -math.inf
        )

    def topk(self, x, k):
        if self.repro:
            return torch.argsort(-x, dim=-1, stable=True)[..., :k]
        return x.topk(k, dim=-1).indices

    def sort(self, x):
        return x.sort(-1).values

    def sinkhorn(self, mix, scale, base, h, iters, eps):
        if self.triton and h.bit_count() == 1:
            return fast.triton_sinkhorn(mix, scale, base, h, iters, eps)
        return super().sinkhorn(mix, scale, base, h, iters, eps)

    def attend(self, q, kv, idx, sink):
        if self.triton and q.dtype == torch.bfloat16:
            return fast.triton_sparse_attn(q, kv, idx, sink)
        b = self.arange(q.shape[0])[:, None, None]
        return self.sparse(q, kv[b, idx.clamp_min(0)], idx >= 0, sink)


def hc_split_sinkhorn(
    mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1.0e-6
):
    return TorchOps(mixes.device).sinkhorn(
        mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps
    )


def select_candidate_blocks(logits, compress_lens, topk_blocks, block_size):
    return TorchOps(logits.device).candidate_blocks(
        logits, compress_lens, topk_blocks, block_size
    )


def weight_device(name, devices):
    if name.startswith("layers."):
        return devices[int(name.split(".")[1])]
    return (
        devices[0]
        if name.startswith(("embed.", "vision.", "aligner.", "image_"))
        else devices[-1]
    )


def _probs(logits, temperature, top_p):
    if not (0 < top_p <= 1) or temperature < 0:
        raise ValueError("temperature must be nonnegative and top_p in (0,1]")
    if temperature == 0:
        return F.one_hot(logits.argmax(-1), logits.shape[-1]).float()
    p = (logits.float() / max(temperature, 1.0e-5)).softmax(-1)
    if top_p < 1:
        val, idx = p.sort(descending=True)
        val = val.masked_fill(val.cumsum(-1) - val >= top_p, 0)
        p = torch.zeros_like(p).scatter_(-1, idx, val)
        p = p / p.sum(-1, True)
    return p


def _draw(p, u):
    # Inverse CDF with one scalar uniform per token, independent of block length.
    cdf = p.double().cumsum(-1) if p.device.type != "mps" else p.cumsum(-1)
    return (cdf <= u[..., None] * cdf[..., -1:]).sum(-1).clamp_max(p.size(-1) - 1)


@torch.inference_mode()
def generate_batch(
    model,
    tokenizer,
    prompts,
    max_new_tokens,
    *,
    temperature=1.0,
    top_p=1.0,
    seed=42,
    batch_size=8,
    elapsed_s=None,
):
    """Generate token lists in input order, with random stream seed + original index.

    Start each bucket at its shortest common length. Longer lanes consume real
    prompt tokens during decode, so neither the hash nor the compressor sees pads.
    """
    from time import perf_counter

    if (
        batch_size < 1
        or max_new_tokens < 0
        or not 0 <= temperature < math.inf
        or not 0 < top_p <= 1
    ):
        raise ValueError("invalid generation settings")
    prompts = [
        torch.as_tensor(p, device="cpu", dtype=torch.long).flatten().tolist()
        for p in prompts
    ]
    if any(
        not p or len(p) + max_new_tokens > model.config.max_seq_len for p in prompts
    ):
        raise ValueError(
            "empty prompt or requested generation exceeds the context length"
        )
    outputs = [[] for _ in prompts]
    if elapsed_s is not None:
        elapsed_s[:] = [0.0] * len(prompts)
    if not max_new_tokens:
        return outputs
    limit = min(batch_size, model.config.max_batch_size)
    order = sorted(range(len(prompts)), key=lambda j: len(prompts[j]))
    eos = tokenizer.eos_token_id
    start = 0
    while start < len(order):
        length = len(prompts[order[start]])
        stop = start + 1
        # Don't decode thousands of forced tokens for the long-context needles.
        while stop < min(start + limit, len(order)) and len(
            prompts[order[stop]]
        ) - length < min(128, max_new_tokens):
            stop += 1
        active = order[start:stop]
        start = stop
        t0 = perf_counter()
        prefix = torch.tensor([prompts[j][:length] for j in active])
        logits = model.prefill(prefix) if hasattr(model, "prefill") else model(prefix)
        generators = (
            {
                j: torch.Generator(device=logits.device).manual_seed(seed + j)
                for j in active
            }
            if temperature
            else {}
        )
        while active:
            ready = [k for k, j in enumerate(active) if length >= len(prompts[j])]
            tokens = {}
            if ready:
                if temperature:
                    p = _probs(logits, temperature, top_p)
                    sampled = torch.cat(
                        [
                            torch.multinomial(p[k], 1, generator=generators[active[k]])
                            for k in ready
                        ]
                    )
                    tokens = dict(zip(ready, sampled.tolist()))
                else:
                    tokens = dict(enumerate(logits.argmax(-1).tolist()))
            keep, inputs = [], []
            for lane, j in enumerate(active):
                if length < len(prompts[j]):
                    token = prompts[j][length]
                else:
                    token = tokens[lane]
                    outputs[j].append(token)
                    if token == eos or len(outputs[j]) == max_new_tokens:
                        if elapsed_s is not None:
                            elapsed_s[j] = perf_counter() - t0
                        continue
                keep.append(lane)
                inputs.append(token)
            if not keep:
                break
            if len(keep) != len(active):
                model.select_batch(keep)
                active = [active[k] for k in keep]
            logits = (
                model.decode(inputs)
                if hasattr(model, "decode")
                else model(torch.tensor(inputs)[:, None], length)
            )
            length += 1
    return outputs


def verification_width(config, verify_k):
    n = config.dspark_block_size
    k = n if verify_k is None else verify_k
    if type(k) is not int or not 1 <= k <= n:
        raise ValueError(f"verify_k must be an integer in [1, {n}]")
    return k + 1


def verify_draft(
    target,
    draft,
    proposals,
    *,
    temperature=0.0,
    top_p=1.0,
    uniforms=None,
    generator=None,
):
    """Accept a prefix and emit the first correction or the target's bonus token.

    target is [block+1,vocab]. With independent proposals use the usual
    min(1,p/q) and positive residual. With shared inverse-CDF uniforms the
    coupling instead accepts exactly where the serial draw equals the draft.
    Both give target samples. The latter also reproduces a serial seed.
    """
    if len(target) != len(draft) + 1 or len(proposals) != len(draft):
        raise ValueError(
            "verification needs one target distribution per proposal plus a bonus"
        )
    if uniforms is not None or temperature == 0:
        if temperature == 0:
            if not 0 < top_p <= 1:
                raise ValueError("top_p must be in (0,1]")
            draws = target.argmax(-1)
        else:
            draws = _draw(
                _probs(target, temperature, top_p), uniforms.to(target.device)
            )
        bad = (draws[:-1] != proposals).nonzero()
        return draws[: int(bad[0, 0]) + 1] if len(bad) else draws

    p = _probs(target, temperature, top_p)
    q = _probs(draft, temperature, top_p)

    def uniform():
        return torch.rand((), generator=generator).to(p.device)

    for j, t in enumerate(proposals):
        if uniform() * q[j, t] >= p[j, t]:
            rest = (p[j] - q[j]).clamp_min(0)
            return torch.cat((proposals[:j], _draw(rest, uniform()).view(1)))
    return torch.cat((proposals, _draw(p[-1], uniform()).view(1)))


class DeepSeekV41Model(nn.Module, DeepSeekCore):
    """Inference model over reference state-dict names, with an optional packed expert bank."""

    def __init__(
        self,
        config,
        weights,
        *,
        device_map="auto",
        dtype=torch.float32,
        expert_bank=None,
        embed_store=None,
        engram_stores=None,
        token_map=None,
        tokenizer=None,
        kv_dtype="fp4",
        reproducible=False,
    ):
        super().__init__()
        devices = resolve_devices(config, device_map)
        ops = TorchOps(devices[0], dtype, reproducible)
        tensors = {
            k: v.to(weight_device(k, devices))
            for k, v in normalize_checkpoint(weights).items()
        }
        self.setup(
            config,
            ops,
            tensors,
            devices,
            expert_bank,
            embed_store,
            engram_stores,
            token_map,
            tokenizer,
            kv_dtype,
        )
        self.vision = None
        if any(k.startswith("vision.") for k in tensors):
            self.load_vision(tensors)

    def _prefix_index_cpu(self, scores, lens, i, shared):
        # CPU topk has length-dependent tie breaking. Use precisely the live
        # length of each serial decode row, even for candidate block ties.
        c, o = self.config, self.ops
        width = min(c.index_topk, int(lens[-1]))
        indices, candidates = [], []
        for j, n in enumerate(lens.flatten().tolist()):
            row = scores[:, j : j + 1, :n]
            if i == c.candidate_source_layer_id:
                candidates.append(
                    o.candidate_blocks(
                        row,
                        lens[j : j + 1],
                        c.candidate_topk_blocks,
                        c.candidate_block_size,
                    )
                )
            elif 0 <= c.candidate_source_layer_id < i:
                row = row.masked_fill(~shared["candidate_rows"][j], -math.inf)
            idx = o.sort(o.topk(row, min(width, n)))
            indices.append(F.pad(idx, (0, width - idx.size(-1)), value=-1))
        if candidates:
            shared["candidate_rows"] = candidates
        shared["idx"] = torch.cat(indices, 1).int()

    def select_batch(self, lanes):
        """Compact every persistent per-lane state after one or more EOS tokens."""
        indices = {}

        def take(x):
            if x.device not in indices:
                indices[x.device] = torch.tensor(
                    lanes, dtype=torch.long, device=x.device
                )
            return x.index_select(0, indices[x.device])

        for key, buf in self.cache.items():
            if isinstance(buf, _Cache):
                buf.data = take(buf.data)
            elif isinstance(buf, tuple):
                self.cache[key] = tuple(map(take, buf))
            else:
                self.cache[key] = take(buf)
        if self.engram_hash is not None:
            history = self.engram_hash.cache[:, : self.position]
            history[: len(lanes)] = take(history)
        self.batch = len(lanes)

    @torch.inference_mode()
    def forward(self, input_ids, start_pos=0, **kwargs):
        return self._run(input_ids, start_pos, **kwargs)

    def load_vision(self, source):
        from safetensors.torch import load_file

        d = (
            normalize_checkpoint(load_file(str(source)))
            if isinstance(source, (str, Path))
            else source
        )
        dev = self.devices[0]
        for name, cls in (("vision", vision.ViT), ("aligner", vision.Aligner)):
            with torch.device("meta"):
                module = cls(self.config)
            module.load_state_dict(
                {
                    k[len(name) + 1 :]: v
                    for k, v in d.items()
                    if k.startswith(name + ".")
                },
                assign=True,
            )
            setattr(self, name, module.to(dev).eval())
        for k in ("image_start", "image_end", "image_newline"):
            self.weights[k] = d[k].to(dev)
        vision.get_vision_cos_sin.cache_clear()

    @torch.inference_mode()
    def encode_image(self, patches, n_vit_h, n_vit_w):
        with torch.device(self.devices[0]):
            v = self.vision(
                torch.as_tensor(patches).to(next(self.vision.parameters())),
                n_vit_h,
                n_vit_w,
            )
            return self.aligner(v, n_vit_h, n_vit_w)

    def merge_image_embeddings(self, images, h):
        if self.vision is None:
            raise ValueError("load a vision companion first")
        for i, sample in enumerate(images):
            for image in sample or ():
                types = torch.as_tensor(image.types, device=h.device)
                span = h[i, image.start : image.start + len(types)]
                for j, name in (
                    (0, "image_start"),
                    (2, "image_newline"),
                    (3, "image_end"),
                ):
                    span[types == j] = self.weights[name].to(h)
                span[types == 1] = self.encode_image(
                    image.patches, image.n_vit_h, image.n_vit_w
                ).to(h)

    @torch.inference_mode()
    def forward_spec(
        self,
        input_ids,
        main_hidden,
        start_pos=0,
        *,
        temperature=None,
        top_p=1.0,
        uniforms=None,
        verify_k=None,
        strict_parity=False,
    ):
        c, o = self.config, self.ops
        if not c.n_mtp_layers:
            raise ValueError("no DSpark layers")
        temp = c.temperature if temperature is None else temperature
        ids = torch.as_tensor(input_ids, dtype=torch.long).reshape(-1)
        tokens = ids.new_full((len(ids), c.dspark_block_size), c.dspark_noise_token_id)
        tokens[:, 0] = ids
        o.device = self.devices[0]
        h = self._embed(tokens.cpu())
        o.device = self.devices[-1]
        x, pre = self._expand(h.to(o.device))
        main = self._norm(
            "mtp.0.main_norm", self._linear("mtp.0.main_proj", main_hidden.to(o.device))
        )
        for j in range(c.n_mtp_layers):
            prefix = f"mtp.{j}"
            x, pre = self._block(
                prefix, x, pre, start_pos, c.n_layers + j, {}, main_x=main
            )
        if start_pos == 0:
            return None
        x = self._collapse(x, pre)
        logits = self._linear("head", self._norm(prefix + ".norm", x).float())
        out, embeds = [ids.to(o.device)], []
        if uniforms is None:
            uniforms = torch.rand(len(ids), c.dspark_block_size)
        for j in range(c.dspark_block_size):
            e = self.weights[prefix + ".markov_head.embed.weight"][out[-1]]
            embeds.append(e)
            logits[:, j] += self._linear(prefix + ".markov_head.head", e.float())
            p = _probs(logits[:, j], temp, top_p)
            out.append(_draw(p, uniforms[:, j].to(o.device)))
        confidence = self._linear(
            prefix + ".confidence_head.proj",
            torch.cat((x, torch.stack(embeds, 1)), -1).float(),
        )
        return torch.stack(out, 1), logits, confidence.squeeze(-1)

    def _rewind_tail(self, end):
        # Compressed KV and index keys are append-only at floor(position / ratio).
        # Hashing writes its new span *before* gathering any n-gram lookback.
        if self.engram_hash is not None:
            self.engram_hash.cache[: self.batch, end : self.position].fill_(
                self.engram_hash.DEAD
            )
        self.position = end

    @torch.inference_mode()
    def generate(
        self,
        prompt,
        max_new_tokens,
        *,
        temperature=0.0,
        top_p=1.0,
        seed=0,
        speculative=True,
        verify_k=None,
        strict_parity=False,
    ):
        """Single-sequence block verification with one serial random stream."""
        c = self.config
        prompt = torch.as_tensor(prompt).reshape(1, -1)
        count = max_new_tokens
        if not count:
            return []
        use = (
            speculative
            and c.n_mtp_layers > 0
            and "mtp.0.main_norm.weight" in self.weights
        )
        if use:
            verification_width(c, verify_k)
        prefill = self(prompt, return_hidden=True) if use else (self(prompt), None)
        return list(
            self._generate_prefilled(
                *prefill,
                count,
                temperature,
                top_p,
                seed,
                verify_k=verify_k,
                strict_parity=strict_parity,
            )
        )

    @torch.inference_mode()
    def _generate_prefilled(
        self,
        logits,
        hidden,
        count,
        temperature,
        top_p,
        seed,
        trace=None,
        engine=None,
        *,
        verify_k=None,
        strict_parity=False,
        on_emit=None,
    ):
        c = self.config
        draws = torch.rand(
            count + c.dspark_block_size + 2,
            generator=torch.Generator().manual_seed(seed),
        )

        def sample(logits, j):
            if trace is not None:
                trace(logits)
            if temperature == 0 and 0 < top_p <= 1:
                return int(logits[0].argmax())
            p = _probs(logits[0], temperature, top_p)
            return int(_draw(p, draws[j].to(p.device)))

        if hidden is None:
            if engine is not None:
                engine.resume()
            out = [sample(logits, 0)]
            yield out[0]
            while len(out) < count:
                step = (
                    self.decode([out[-1]])
                    if getattr(self, "cuda_graph", False)
                    else self([[out[-1]]], self.position)
                )
                out.append(sample(step, len(out)))
                yield out[-1]
                if on_emit is not None:
                    on_emit(len(out))
            return out
        out = [sample(logits, 0)]
        yield out[0]
        if count == 1:
            return out
        block_width = verification_width(c, verify_k)
        self.forward_spec(out[-1:], hidden)
        # Advance the draft window with committed main states only. The
        # unconsumed token anchors the next parallel target verification.
        pos = self.position
        logits, hidden = self([[out[0]]], pos, return_hidden=True)
        out.append(sample(logits, 1))
        yield out[-1]
        if engine is not None:
            engine.resume(pos)
        self.accepted = self.proposed = self.checks = 0
        while len(out) < count:
            n = len(out)
            u = draws[n : n + c.dspark_block_size + 1]
            draft, q, _ = self.forward_spec(
                out[-1:],
                hidden,
                pos,
                temperature=temperature,
                top_p=top_p,
                uniforms=u[None],
                verify_k=verify_k,
                strict_parity=strict_parity,
            )
            pos = self.position
            width = min(block_width, c.max_seq_len - pos)
            k = min(count - n, width - 1)
            target, h = self.verify_block(draft[:, :width], strict_parity=strict_parity)
            verified = verify_draft(
                target[0, : k + 1],
                q[0, :k],
                draft[0, 1 : k + 1],
                temperature=temperature,
                top_p=top_p,
                uniforms=u[: k + 1],
            )
            self.checks += 1
            self.proposed += k
            committed = min(count - n, len(verified))
            self.accepted += min(len(verified) - 1, committed)
            out.extend(verified[:committed].tolist())
            if trace is not None:
                trace(target[0, :committed])
            self.commit_verified(committed)
            hidden = h[:, :committed]
            yield from out[n:]
            if on_emit is not None:
                on_emit(len(out))
        return


__all__ = [
    "DeepSeekV41Config",
    "DeepSeekV41Model",
    "ExpertBank",
    "TorchOps",
    "_Cache",
    "normalize_checkpoint",
    "verify_draft",
]
