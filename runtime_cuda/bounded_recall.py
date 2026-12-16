"""Bounded global attention and residual retrieval for hybrid text decoders."""

from __future__ import annotations

import copy
import inspect
import math
import sys
import time
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from dataclasses import replace
from functools import partial
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from runtime_mlx._bounded_common import (
    _VOTE_ELEMENTS,
    BinaryIndex,
    BoundedField,
    Centroids,
    CompactNoPEKeyIndex,
    DeviceVotes,
    NoPEKeyIndex,
    RecallSession,
    ReverseAnchorIndex,
    bos_token,
    dimension_selector,
    fork_native_layer,
    pq_schedule,
    query_input,
    residual_layers,
)
from runtime_mlx._bounded_common import (
    Projection as BaseProjection,
)
from runtime_mlx.bounded_kv_config import (
    LEVELS_2BIT,
    RHT_C1,
    RHT_C2,
    THRESHOLD_2BIT,
    double_hadamard_basis_np,
    parse_bounded_kv_config,
    resolve_base_kind,
)

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


_QWEN_TEXT = ("qwen3_5_text", "qwen3_5_moe_text")
_CONV_OPTIONS = ("seq_idx", "initial_state", "return_final_states", "final_states_out", "cu_seqlens")


def _install_conv(module, fwd, update):
    orig_fn, orig_update = module.causal_conv1d_fn, module.causal_conv1d_update

    def causal_conv1d_fn(hidden_states, weight, bias=None, activation=None, **kwargs):
        if (
            not hidden_states.is_cuda
            or hidden_states.ndim != 3
            or not hidden_states.shape[-1]
            or activation not in (None, "silu", "swish")
            or kwargs.get("dilation", 1) != 1
            or any(kwargs.get(key) is not None for key in _CONV_OPTIONS)
        ):
            return orig_fn(hidden_states, weight, bias, activation=activation, **kwargs)
        x = hidden_states.transpose(1, 2)
        if x.dtype != weight.dtype:
            x = x.to(weight.dtype)
        out = fwd(
            x=x,
            weight=weight,
            bias=bias,
            residual=None,
            initial_state=None,
            output_final_state=False,
            activation=activation,
        )
        y = out[0] if isinstance(out, tuple) else out
        return y.transpose(1, 2).to(hidden_states.dtype)

    def causal_conv1d_update(hidden_states, conv_state, weight, bias=None, activation=None):
        if not (
            hidden_states.is_cuda
            and conv_state.is_cuda
            and hidden_states.ndim == 3
            and hidden_states.shape[-1] == 1
            and conv_state.dtype == weight.dtype
            and activation in (None, "silu", "swish")
        ):
            return orig_update(hidden_states, conv_state, weight, bias, activation=activation)
        x = hidden_states.transpose(1, 2)
        if x.dtype != weight.dtype:
            x = x.to(weight.dtype)
        # FLA shifts the cache in place using packed [batch, channel, width] strides.
        cache = conv_state.contiguous()
        out = update(x=x, cache=cache, residual=None, weight=weight, bias=bias, activation=activation)
        if cache is not conv_state:
            conv_state.copy_(cache)
        y = out[0] if isinstance(out, tuple) else out
        return y.transpose(1, 2).to(hidden_states.dtype)

    causal_conv1d_fn._lamq_orig = orig_fn
    causal_conv1d_update._lamq_orig = orig_update
    causal_conv1d_fn._lamq_fla_patched = causal_conv1d_update._lamq_fla_patched = True
    module.causal_conv1d_fn = causal_conv1d_fn
    module.causal_conv1d_update = causal_conv1d_update


def patch_qwen35_causal_conv1d() -> bool:
    """Use the optional FLA convolution kernels for Qwen3.5 text decoders."""
    if not torch.cuda.is_available():
        return False
    try:
        from fla.modules.causal_conv1d import causal_conv1d_fwd, causal_conv1d_update
    except (ImportError, OSError, RuntimeError, AttributeError):
        return False

    available = False
    for name in ("qwen3_5", "qwen3_5_moe"):
        try:
            module = import_module(f"transformers.models.{name}.modeling_{name}")
        except (ImportError, OSError, RuntimeError, AttributeError):
            continue
        if not hasattr(module, "causal_conv1d_fn") or not hasattr(module, "causal_conv1d_update"):
            continue
        if not getattr(module.causal_conv1d_fn, "_lamq_fla_patched", False):
            _install_conv(module, causal_conv1d_fwd, causal_conv1d_update)
        available = True
    return available


@contextmanager
def _native_qwen35_conv1d():
    """Temporarily restore HF's original Qwen3.5 conv1d during exact-fit native calls."""
    saved = []
    for name in ("qwen3_5", "qwen3_5_moe"):
        module = sys.modules.get(f"transformers.models.{name}.modeling_{name}")
        if module is None:
            continue
        fn = getattr(module, "causal_conv1d_fn", None)
        upd = getattr(module, "causal_conv1d_update", None)
        if getattr(fn, "_lamq_fla_patched", False) or getattr(upd, "_lamq_fla_patched", False):
            saved.append((module, fn, upd))
            if getattr(fn, "_lamq_fla_patched", False):
                module.causal_conv1d_fn = fn._lamq_orig
            if getattr(upd, "_lamq_fla_patched", False):
                module.causal_conv1d_update = upd._lamq_orig
    try:
        yield
    finally:
        for module, fn, upd in saved:
            module.causal_conv1d_fn = fn
            module.causal_conv1d_update = upd


def nope_mask_for_rope_torch(rope, head_dim):
    """Global rotary pairs with zero frequency and the unrotated head tail."""
    freq = getattr(rope, "full_attention_inv_freq", None)
    if freq is None:
        freq = rope.inv_freq
    freq = freq.detach().float().cpu().numpy().reshape(-1)
    d = 2 * len(freq)
    if d > head_dim:
        raise ValueError("Invalid rotary dimension")
    mask = np.arange(head_dim) >= d
    mask[:d] = np.tile((freq == 0) | ~np.isfinite(freq), 2)
    return mask


class Projection(BaseProjection):
    def __call__(self, h):
        return F.normalize(self.whiten(h.float()), dim=-1)


def fit_projection(x, *, layer=0, bits=128, ridge=0.01, seed=42):
    """Fold the inverse covariance square root into the binary projection."""
    x = (x[1:] if len(x) > 2 else x).float()
    n, d = x.shape
    mean = x.mean(0)
    h = torch.as_tensor(double_hadamard_basis_np(d, bits, seed), device=x.device)
    if n < 32:
        return Projection(layer, mean, h)
    x = x - mean
    cov = (x @ x.T if n < d else x.T @ x) / (n - 1)
    lam = (ridge * cov.trace() / d).clamp_min(1e-12)
    vals, u = torch.linalg.eigh(cov)
    vals = vals.clamp_min(0)
    scale = (vals + lam).rsqrt()
    if n < d:
        base = lam.rsqrt()
        coeff = torch.where(vals > 1e-8, (scale - base) / ((n - 1) * vals).clamp_min(1e-12), 0)
        matrix = base * h + x.T @ (u @ (coeff[:, None] * (u.T @ (x @ h))))
    else:
        matrix = u @ (scale[:, None] * (u.T @ h))
    return Projection(layer, mean, matrix)


def pack_signs(x):
    shifts = torch.arange(8, device=x.device, dtype=torch.uint8)
    return ((x >= 0).to(torch.uint8).unflatten(-1, (-1, 8)) << shifts).sum(-1, dtype=torch.uint8)


def unpack_signs(x, dtype=torch.float32):
    shifts = torch.arange(8, device=x.device, dtype=torch.uint8)
    return ((x[..., None] >> shifts) & 1).flatten(-2).to(dtype).mul_(2).sub_(1)


def span_scores(maxima, eligible, tau=2.5):
    count = eligible.sum(dtype=torch.float32)
    center = (maxima - maxima.masked_fill(~eligible, 0).sum(-1, keepdim=True) / count).masked_fill(~eligible, 0)
    std = (center.square().sum(-1, keepdim=True) / count).sqrt()
    logp = (tau * (center / (std + 1e-6))).masked_fill(~eligible, -torch.inf).log_softmax(-1)
    p = logp.exp()
    weight = (p * (logp.masked_fill(~eligible, 0) + count.log())).sum(-1).clamp_min(0)
    return (p * weight[:, None]).sum(0)


def _sync(*xs):
    if xs and xs[0].is_cuda:
        torch.cuda.synchronize(xs[0].device)


class _TorchOps(DeviceVotes):
    _int32 = torch.int32
    _float32 = torch.float32
    _sqrt = staticmethod(torch.sqrt)
    _round = staticmethod(torch.round)
    _clip = staticmethod(torch.clamp)
    _cat = staticmethod(torch.cat)
    _stack = staticmethod(torch.stack)
    _max = staticmethod(torch.amax)
    _maximum = staticmethod(torch.maximum)
    _where = staticmethod(torch.where)
    _span_scores = staticmethod(span_scores)
    _half = staticmethod(torch.Tensor.half)
    _float = staticmethod(torch.Tensor.float)

    @staticmethod
    def _chunk_limit(tensor=None):
        return 1 << 23 if tensor is not None and tensor.is_cuda else _VOTE_ELEMENTS

    @staticmethod
    def _array(x, like):
        return torch.as_tensor(x, device=like.device)

    @staticmethod
    def _numpy(x):
        return x.detach().cpu().numpy()

    @staticmethod
    def _top_indices(scores, count):
        return scores.topk(count).indices.sort().values

    @staticmethod
    def _center_votes(maxima, active):
        x = maxima.index_select(1, active).float()
        d = x - x.median(dim=-1, keepdim=True).values
        mad = d.abs().median(dim=-1, keepdim=True).values
        return d, mad, (x.amax(-1) - x.amin(-1) <= 1e-6)[:, None]

    @staticmethod
    def _pad(x, left, right, value):
        return F.pad(x, (left, right), value=value)

    @staticmethod
    def _buffer(x):
        return x.detach().to(dtype=torch.float16, copy=True)

    @staticmethod
    def _realize(*xs):
        pass

    _schedule = _realize

    @staticmethod
    def _rotate(x, matrix):
        return x.float() @ matrix


class NoPEKeyIndexTorch(_TorchOps, NoPEKeyIndex):
    @staticmethod
    def _quantize(x, bits):
        rms = x.square().mean(-1, keepdim=True).sqrt()
        if bits == 1:
            if x.size(-1) % 8:
                x = F.pad(x, (0, -x.size(-1) % 8), value=-1)
            return pack_signs(x), (rms / RHT_C1).half()
        z = x / rms.clamp_min(1e-12)
        symbols = (z >= -THRESHOLD_2BIT).byte() + (z >= 0) + (z >= THRESHOLD_2BIT)
        if z.size(-1) % 4:
            symbols = F.pad(symbols, (0, -z.size(-1) % 4))
        shifts = torch.arange(0, 8, 2, dtype=torch.uint8, device=x.device)
        codes = (symbols.unflatten(-1, (-1, 4)) << shifts).sum(-1, dtype=torch.uint8)
        return codes, (rms / RHT_C2).half()

    @staticmethod
    def _unpack(codes, scales, bits, d):
        shifts = torch.arange(0, 8, bits, dtype=torch.uint8, device=codes.device)
        symbols = ((codes[..., None] >> shifts) & ((1 << bits) - 1)).flatten(-2)[..., :d]
        if bits == 2:
            levels = torch.tensor(LEVELS_2BIT, device=codes.device, dtype=torch.float16)
            values = levels[symbols.long()]
        else:
            values = symbols.half().mul_(2).sub_(1)
        return values * scales


def _pq_plusplus(x, k, generator):
    """Batched D² sampling without replacement, including coincident points."""
    b, n, d = x.shape
    available = torch.ones(b, n, device=x.device, dtype=torch.bool)
    nearest = x.new_full((b, n), torch.inf)
    draws = torch.rand(k, b, 1, device=x.device, generator=generator)
    ids = (draws[0] * n).long()
    centers = x.new_empty(b, k, d)
    for i in range(k):
        center = _gather(x, ids)
        centers[:, i : i + 1] = center
        if i + 1 == k:
            break
        available.scatter_(1, ids, False)
        nearest = torch.minimum(nearest, (x - center).square().sum(-1))
        weights = torch.where(nearest.amax(1, keepdim=True) > 0, nearest, available.float())
        cdf = weights.cumsum(1)
        threshold = draws[i + 1] * cdf[:, -1:]
        threshold = torch.minimum(threshold, torch.nextafter(cdf[:, -1:], torch.zeros_like(threshold)))
        ids = torch.searchsorted(cdf, threshold, right=True)
    return centers


def _nearest(x, centers):
    # ||x||² is constant over the codebook. Avoid a [batch, N, K, d] temporary.
    scores = torch.baddbmm(centers.square().sum(-1).unsqueeze(1), x, centers.transpose(1, 2), alpha=-2)
    return scores.argmin(-1)


def _revive(x, centers, dead):
    """Assign distinct high-error examples to unused codes, independently per book."""
    error = (x - _gather(centers, _nearest(x, centers))).square().sum(-1)
    worst = error.argsort(1, descending=True)
    rank = dead.long().cumsum(1).sub_(1).clamp_min_(0)
    return torch.where(dead.unsqueeze(-1), _gather(x, worst.gather(1, rank)), centers)


@torch.no_grad()
def emeans_pq_fit(x, num_subspaces, num_centroids=256, *, steps=8, seed=42):
    """Fit Euclidean e-means on [..., tokens, rank] and return [..., M, K, rank/M].

    Normalize whole keys before calling this function. Subspace norms carry
    information, so the individual codebooks are not spherical.
    """
    m = num_subspaces
    k, batch, rates = pq_schedule(x.shape, m, num_centroids, steps)
    n, d = x.shape[-2], x.shape[-1] // m
    batch_shape = x.shape[:-2]
    x = x.float().reshape(-1, n, m, d).transpose(1, 2).reshape(-1, n, d).contiguous()
    rng = torch.Generator(device=x.device).manual_seed(seed)
    centers = _pq_plusplus(x, k, rng)
    mass = x.new_full((len(x), k, 1), 1e-10)
    sums = centers * mass

    def assign(points):
        labels = _nearest(points, centers)
        # A small dense assignment avoids nondeterministic CUDA scatter-add.
        members = x.new_zeros(len(x), k, points.size(1)).scatter_(1, labels[:, None], 1)
        return members.sum(2, keepdim=True), members @ points

    for epoch in rates:
        hits = torch.zeros_like(mass)
        batches = torch.randperm(n, device=x.device, generator=rng).split(batch)
        for eta, ids in zip(epoch, batches, strict=True):
            counts, vectors = assign(x.index_select(1, ids))
            hits.add_(counts)
            mass.lerp_(counts, eta)
            sums.lerp_(vectors, eta)
            centers = sums / mass.clamp_min(1e-30)
        dead = hits == 0
        centers = _revive(x, centers, dead.squeeze(-1))
        mass.masked_fill_(dead, 1)
        sums = torch.where(dead, centers, sums)

    # Harden on the final full epoch with exact assignments and no EMA lag.
    counts, vectors = assign(x)
    centers = torch.where(counts > 0, vectors / counts.clamp_min(1), centers)
    centers = _revive(x, centers, counts.squeeze(-1) == 0)
    if k < num_centroids:
        centers = centers.index_select(1, torch.arange(num_centroids, device=x.device) % k)
    return centers.reshape(*batch_shape, m, num_centroids, d)


def _encode_pq(low, books):
    """Return [heads, tokens, M] bytes and one FP16 length per projected key."""
    h, n, _ = low.shape
    m, k, d = books.shape[-3:]
    norm = low.norm(dim=-1, keepdim=True)
    points = (low / norm.clamp_min(1e-12)).view(h, n, m, d).transpose(1, 2)
    labels = _nearest(points.reshape(h * m, n, d), books.view(h * m, k, d))
    return labels.view(h, m, n).transpose(1, 2).byte(), norm.squeeze(-1).half()


def _lookup_table(q, books):
    return torch.einsum("hqmd,hmkd->hqmk", q.unflatten(-1, (books.size(1), -1)), books)


def _lut_scores(lut, codes, scales):
    """Score [head, row, subspace, code] tables without expanding any key vectors."""
    ids = codes.transpose(1, 2).long()
    values = lut.gather(-1, ids[:, None].expand(-1, lut.size(1), -1, -1))
    return values.sum(2) * scales[:, None, :]


if triton is not None:

    @triton.jit
    def _lut_pool_kernel(
        tables,
        codes,
        scales,
        invalid,
        output,
        n,
        M: tl.constexpr,
        K: tl.constexpr,
        PAGE: tl.constexpr,
        WIDTH: tl.constexpr,
    ):
        """One page of one query row. Only span maxima leave the kernel."""
        page, row, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        query = head * tl.num_programs(1) + row
        pos = page * PAGE + tl.arange(0, PAGE)
        scores = tl.full((PAGE,), 0.0, tl.float32)
        for m in tl.static_range(M):
            code = tl.load(codes + (head * M + m) * n + pos).to(tl.int32)
            scores += tl.load(tables + (query * M + m) * K + code)
        scores *= tl.load(scales + head * n + pos).to(tl.float32)
        scores = tl.where(tl.load(invalid + pos), -float("inf"), scores)
        maxima = tl.max(tl.reshape(scores, (PAGE // WIDTH, WIDTH)), axis=1)
        col = page * (PAGE // WIDTH) + tl.arange(0, PAGE // WIDTH)
        tl.store(output + query * (n // WIDTH) + col, maxima)


def _lut_maxima(lut, codes, scales, invalid, page, width):
    h, rows, m, k = lut.shape
    n = len(invalid)
    if lut.is_cuda and triton is not None and page == 256:
        out = lut.new_empty(h * rows, n // width)
        with torch.cuda.device(lut.device):
            _lut_pool_kernel[(n // page, rows, h)](
                lut.contiguous(),
                codes.transpose(1, 2).contiguous(),
                scales.contiguous(),
                invalid,
                out,
                n,
                m,
                k,
                page,
                width,
            )
        return out
    # Bound temporary storage on the portable path independently of N.
    elements = (1 << 24) if lut.is_cuda else (1 << 21)
    block = max(1, elements // (h * rows * m * page)) * page
    maxima = []
    for lo in range(0, n, block):
        part = slice(lo, lo + block)
        x = _lut_scores(lut, codes[:, part], scales[:, part])
        x.masked_fill_(invalid[part], -torch.inf)
        maxima.append(x.unflatten(-1, (-1, width)).amax(-1))
    return torch.cat(maxima, -1).flatten(0, 1)


class CompactNoPEKeyIndexTorch(_TorchOps, CompactNoPEKeyIndex):
    _float16 = torch.float16
    _min = staticmethod(torch.amin)
    _minimum = staticmethod(torch.minimum)
    _bound_product = staticmethod(torch.bmm)
    _log_softmax = staticmethod(partial(F.log_softmax, dim=-1))
    _ready = None

    @staticmethod
    def _sample(x):
        return x.detach().clone()

    def _arange(self, n):
        return torch.arange(n, device=self.codebooks.device)

    @staticmethod
    def _repeat_pages(scores, count):
        return scores.repeat_interleave(count, dim=1)

    @staticmethod
    def _svd_basis(centered, rank):
        # A short calibration may need null-space columns to complete the basis.
        _, _, vt = torch.linalg.svd(centered, full_matrices=centered.size(1) < rank)
        return vt[:, :rank].transpose(1, 2).clone(memory_format=torch.contiguous_format)

    @staticmethod
    def _fit_books(training, m, k):
        return emeans_pq_fit(F.normalize(training, dim=-1), m, k)

    @staticmethod
    def _lut_maxima(q, books, codes, scales, invalid, page, width):
        return _lut_maxima(_lookup_table(q, books), codes, scales, invalid, page, width)

    @staticmethod
    def _outward(x, upper):
        half = x.half()
        inward = half < x if upper else half > x
        direction = torch.full_like(half, torch.inf if upper else -torch.inf)
        return torch.where(inward, torch.nextafter(half, direction), half)

    def _empty(self, shape, dtype):
        return torch.empty(shape, dtype=dtype, device=self.codebooks.device)

    def _allocate(self, size):
        device = self.codebooks.device
        self._pinned = self.storage_tier == "host" and device.type == "cuda"
        storage = {
            "device": "cpu" if self._pinned else device,
            "pin_memory": self._pinned,
        }
        shape = (size, self.active_kv_heads)
        codes = torch.empty(*shape, self.pq_subspaces, dtype=torch.uint8, **storage)
        scales = torch.empty(*shape, dtype=torch.float16, **storage)
        if self.n_tokens:
            self._wait_for_host()
            codes[: self.n_tokens].copy_(self.codes[: self.n_tokens])
            scales[: self.n_tokens].copy_(self.scales[: self.n_tokens])
        self.codes, self.scales = codes, scales

    def _wait_for_host(self):
        if self._ready is not None:
            self._ready.synchronize()
            self._ready = None

    def _write_codes(self, low, start, end):
        codes, scales = _encode_pq(low, self.codebooks)
        self.codes[start:end].copy_(codes.transpose(0, 1), non_blocking=self._pinned)
        self.scales[start:end].copy_(scales.T, non_blocking=self._pinned)
        if self._pinned:
            self._ready = torch.cuda.current_stream(low.device).record_event()

    def _fetch(self, pages):
        """Do the gather on the storage device. Only selected bytes cross PCIe."""
        storage = self.codes.device
        p = self.page_tokens
        ids = pages.to(storage)
        aligned = self.n_tokens % p == 0
        if not aligned:
            ids = (ids[:, None] * p + torch.arange(p, device=storage)).flatten().clamp_max_(self.n_tokens - 1)
        self._wait_for_host()

        def take(src):
            if aligned:
                src = src[: self.n_tokens].unflatten(0, (-1, p))
            if self._pinned:
                # index_select otherwise allocates pageable CPU output.
                out = torch.empty(len(ids), *src.shape[1:], dtype=src.dtype, pin_memory=True)
                torch.index_select(src, 0, ids, out=out)
                out = out.to(pages.device, non_blocking=True)
            else:
                out = src.index_select(0, ids)
            return out.flatten(0, 1) if aligned else out

        return take(self.codes).transpose(0, 1), take(self.scales).T


class ReverseAnchorIndexTorch(_TorchOps, ReverseAnchorIndex):
    pass


_RESIDUAL_CHUNK = 32768


class _PackedPages:
    """Expose the packed host tensor as pages without duplicating its storage."""

    def __init__(self, data, length, page_size):
        self.data, self.length, self.page_size = data, length, page_size
        self.ready = None

    def wait(self):
        if self.ready is not None:
            self.ready.synchronize()
            self.ready = None

    def __len__(self):
        return math.ceil(self.length / self.page_size)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        self.wait()
        start = i * self.page_size
        return self.data[:, start : min(start + self.page_size, self.length)].unbind()


class ResidualBinaryIndexTorch(_TorchOps, BinaryIndex):
    _fit = staticmethod(fit_projection)
    _sync = staticmethod(_sync)
    _pack_signs = staticmethod(pack_signs)
    _normalize = staticmethod(partial(F.normalize, dim=-1))
    _packed = _copy_stream = None
    _reserved = 0

    def _binary_bytes(self):
        return self._packed.nbytes if self._packed is not None else super()._binary_bytes()

    @property
    def codes(self):
        if self.storage_tier == "gpu":
            return super().codes
        if not self.n_tokens:
            return ()
        self._pages.wait()
        return self._packed[:, : self.n_tokens].unbind()

    def reserve(self, n_tokens, *, device=None):
        """Reserve host storage now, or defer until the compute device is known."""
        if n_tokens < 0:
            raise ValueError("Expected a nonnegative archive length")
        if self.storage_tier != "host":
            return
        self._reserved = max(self._reserved, n_tokens)
        if self._packed is not None:
            device = self._copy_stream.device if self._copy_stream is not None else self._packed.device
        elif device is None and self.projections:
            device = self.projections[0].matrix.device
        if device is not None:
            self._ensure_capacity(n_tokens, torch.device(device))

    def _ensure_capacity(self, end, device):
        if end <= self._capacity:
            return
        size = max(end, len(self._ids), self._reserved, 2 * self._capacity)
        pinned = device.type == "cuda"
        data = torch.empty(2, size, self.cfg.bits // 8, dtype=torch.uint8, device="cpu", pin_memory=pinned)
        if pinned and self._copy_stream is None:
            self._copy_stream = torch.cuda.Stream(device=device)
        if self.n_tokens:
            self._pages.wait()
            data[:, : self.n_tokens].copy_(self._packed[:, : self.n_tokens])
        self._packed, self._capacity = data, size
        self._pages = _PackedPages(data, self.n_tokens, self.page_size)

    def _store(self, codes):
        if self.storage_tier == "gpu":
            return super()._store(codes)
        start, end = self.n_tokens, self.n_tokens + len(codes[0])
        if start == end:
            return
        device = codes[0].device
        self._ensure_capacity(end, device)
        pinned = self._copy_stream is not None
        if pinned:
            writer = torch.cuda.current_stream(device)
            if self._pages.ready is not None:
                writer.wait_event(self._pages.ready)
        for i, tap in enumerate(codes):
            self._packed[i, start:end].copy_(tap.contiguous(), non_blocking=pinned)
        if pinned:
            self._pages.ready = writer.record_event()
        self.n_tokens = self._pages.length = end

    def _seed_codes(self, seeds, scale):
        codes = super()._seed_codes(seeds, scale)
        return codes.to(self._copy_stream.device) if self._copy_stream is not None else codes

    def _chunks(self, taps, device):
        """Prefetch one block while the compute stream scores the preceding block."""
        src = self._packed[taps, : self.n_tokens]
        starts = range(0, self.n_tokens, _RESIDUAL_CHUNK)
        transfer = self._copy_stream
        if transfer is None or device.type != "cuda":
            self._pages.wait()
            for start in starts:
                yield start, src[:, start : start + _RESIDUAL_CHUNK]
            return

        compute = torch.cuda.current_stream(device)
        if self._pages.ready is not None:
            transfer.wait_event(self._pages.ready)
        slots = min(2, len(starts))
        with torch.cuda.stream(transfer):
            buffers = torch.empty(
                slots, len(src), min(self.n_tokens, _RESIDUAL_CHUNK), src.size(-1), device=device, dtype=src.dtype
            )
        # record_stream protects the allocation after the scan. Within the scan,
        # consumed protects each slot from being refilled while still in use.
        buffers.record_stream(compute)
        ready = [torch.cuda.Event() for _ in range(slots)]
        consumed = [torch.cuda.Event() for _ in range(slots)]

        def stage(i):
            slot, start = i % slots, starts[i]
            length = min(_RESIDUAL_CHUNK, self.n_tokens - start)
            block = buffers[slot, :, :length]
            with torch.cuda.stream(transfer):
                if i >= slots:
                    transfer.wait_event(consumed[slot])
                for dst, tap in zip(block, src, strict=True):
                    dst.copy_(tap[start : start + length], non_blocking=True)
                transfer.record_event(ready[slot])
            return block

        block = stage(0)
        for i, start in enumerate(starts):
            slot = i % slots
            following = stage(i + 1) if i + 1 < len(starts) else None
            compute.wait_event(ready[slot])
            yield start, block
            if i + slots < len(starts):
                compute.record_event(consumed[slot])
            block = following

    @torch.no_grad()
    def _search(self, q, taps, sink_skip):
        """Scan every sign code, pooling only after masking individual sink tokens."""
        width = self.span_size
        binary = q.dtype == torch.uint8
        if binary:
            q = unpack_signs(q, torch.bfloat16 if q.is_cuda else torch.float32)
        else:
            q = q.float()
        divisor = self.cfg.bits if binary else math.sqrt(self.cfg.bits)
        if q.ndim == 2:
            q = q.unsqueeze(1)
        output = q.new_empty(q.size(0) * q.size(1), math.ceil(self.n_tokens / width), dtype=torch.float32)
        if not self.n_tokens:
            return output
        for start, packed in self._chunks(taps, q.device):
            sim = q @ unpack_signs(packed, q.dtype).transpose(1, 2)
            col, offset = divmod(start, width)
            maxima = self._pool(sim.div_(divisor), width, skip=max(0, sink_skip - start), offset=offset)
            # Standard widths divide the transfer size. Join a split span for custom widths.
            if offset:
                maxima[:, 0] = torch.maximum(maxima[:, 0], output[:, col])
            output[:, col : col + maxima.size(1)].copy_(maxima)
            del sim
        return output

    def _joint_maxima(self, queries, sink_skip):
        if self.storage_tier == "host" and all(q.shape == queries[0].shape for q in queries):
            q = queries if torch.is_tensor(queries) else torch.stack(tuple(queries))
            return self._search(q, slice(0, len(q)), sink_skip)
        return super()._joint_maxima(queries, sink_skip)

    @staticmethod
    def _dense(q):
        return unpack_signs(q) / math.sqrt(q.size(-1) * 8) if q.dtype == torch.uint8 else q

    @staticmethod
    def _fit_block_centroids(x, cap, sink_skip):
        x = x[:, sink_skip:]
        n = x.size(1)
        if n <= cap:
            return F.pad(x.half(), (0, 0, 0, cap - n))
        old = None
        batch = min(n, 256)
        decay = math.exp(-1 / math.sqrt(math.ceil(n / batch)))
        for start in range(0, n, batch):
            k = x[None, :, start : start + batch].float()
            zeros = k.new_zeros(k.shape[:-1])
            if old is not None:
                old.mass = old.mass * decay
            old = emeans(old, Centroids(k, zeros[..., None], torch.ones_like(zeros), zeros), cap)
        return old.k[0].half()

    @staticmethod
    def _pack(proj, x):
        return pack_signs(proj.whiten(x.float()))

    def _maxima(self, query, i, sink_skip=0):
        if self.storage_tier == "host":
            return self._search(query.unsqueeze(0), slice(i, i + 1), sink_skip)
        binary = query.dtype == torch.uint8
        q = unpack_signs(query, torch.bfloat16 if query.is_cuda else torch.float32) if binary else query.float()
        divisor = self.cfg.bits if binary else math.sqrt(self.cfg.bits)
        reduced = []
        for j, page in enumerate(self._pages):
            sim = (q @ unpack_signs(page[i], q.dtype).T) / divisor
            reduced.append(self._pool(sim, self.span_size, skip=max(0, sink_skip - j * self.page_size)))
        return torch.cat(reduced, -1).float()

    def score_spans(self, queries, eligible):
        if self.storage_tier == "host":
            queries = tuple(queries)
            counts = [1 if q.ndim == 1 else len(q) for q in queries]
            rows = self._joint_maxima(queries, 0).split(counts)
            return sum(span_scores(x, eligible, self.cfg.tau) for x in rows)
        return sum(span_scores(self._maxima(q, i), eligible, self.cfg.tau) for i, q in enumerate(queries))

    def _rank(self, queries, eligible, count):
        mask = torch.as_tensor(eligible, device=queries[0].device)
        scores = self.score_spans(queries, mask)
        return scores.masked_fill(~mask, -torch.inf).argsort(descending=True, stable=True)[:count].tolist()


def _gather(x, idx):
    return x.gather(-2, idx[..., None].expand(*idx.shape, x.size(-1)))


def _plusplus(keys, cap):
    unit = F.normalize(keys.float(), dim=-1)
    rng = torch.Generator(device=keys.device).manual_seed(42)
    draws = torch.rand((*keys.shape[:-2], cap), device=keys.device, generator=rng)
    free = torch.ones(keys.shape[:-1], device=keys.device, dtype=torch.bool)
    dist = torch.full_like(free, 4, dtype=torch.float32)
    seeds = []
    for draw in draws.split(1, -1):
        cdf = torch.where(dist.amax(-1, keepdim=True) > 0, dist, free.float()).cumsum(-1)
        top = cdf[..., -1:]
        threshold = torch.minimum(draw * top, torch.nextafter(top, torch.zeros_like(top)))
        idx = (cdf <= threshold).sum(-1, keepdim=True)
        seeds.append(idx)
        free.scatter_(-1, idx, False)
        dist = torch.minimum(dist, (unit - _gather(unit, idx)).square().sum(-1)).masked_fill_(~free, 0)
    return torch.cat(seeds, -1)


def emeans(old, incoming, cap, stale_after=8):
    """Group unit directions, key lengths, values and timestamps by historical mass."""
    seeds = None
    if old is None or old.stale is None:
        if old is not None:
            incoming = Centroids(
                *(
                    torch.cat((getattr(old, name), getattr(incoming, name)), axis)
                    for name, axis in (("k", -2), ("v", -2), ("mass", -1), ("pos", -1))
                )
            )
        if incoming.n <= cap:
            return incoming
        seeds = _plusplus(incoming.k, cap)
        zeros = torch.zeros_like(seeds, dtype=torch.float32)
        old = Centroids(_gather(incoming.k, seeds), _gather(incoming.v, seeds), zeros, zeros, torch.zeros_like(seeds))
    centers = F.normalize(old.k.float(), dim=-1)
    unit = F.normalize(incoming.k.float(), dim=-1)
    sim, buckets = (unit @ centers.transpose(-1, -2)).max(-1)
    slots = torch.arange(cap, device=unit.device)
    if seeds is not None:
        buckets.scatter_(-1, seeds, slots.expand_as(seeds))
    count = torch.zeros_like(old.mass).scatter_add_(-1, buckets, incoming.mass)
    stale = torch.where(count > 0, 0, old.stale + 1)
    dead = (stale >= stale_after) & (count == 0)
    rank = old.mass.masked_fill(~dead, torch.inf).argsort(stable=True).argsort()
    revive = dead & (rank < incoming.n)
    nearest = (centers @ centers.transpose(-1, -2)).masked_fill(revive.unsqueeze(-2), -torch.inf).argmax(-1)
    dest = torch.where(revive, nearest, slots)
    order = sim.argsort(stable=True).argsort()
    dead_ids = rank.argsort().gather(-1, order.clamp_max(cap - 1))
    buckets = torch.where(order < revive.sum(-1, keepdim=True), dead_ids, buckets)
    dest = torch.cat((dest, buckets), -1)
    weights = torch.cat((old.mass, incoming.mass), -1)
    mass = torch.zeros_like(old.mass).scatter_add_(-1, dest, weights)

    def update(x, y):
        both = torch.cat((x.float(), y.float()), -2)
        out = torch.zeros_like(x, dtype=torch.float32)
        out.scatter_add_(-2, dest[..., None].expand_as(both), both * weights[..., None])
        return out / mass.clamp_min(1)[..., None]

    direction = F.normalize(update(centers, unit), dim=-1)
    norm = update(old.k.float().norm(dim=-1, keepdim=True), incoming.k.float().norm(dim=-1, keepdim=True))
    k = (direction * norm).to(old.k.dtype)
    v = update(old.v, incoming.v).to(old.v.dtype)
    pos = update(old.pos[..., None], incoming.pos[..., None]).squeeze(-1)
    src = sim.argsort(stable=True).gather(-1, rank.clamp_max(incoming.n - 1))
    k = torch.where(revive[..., None], _gather(incoming.k, src), k)
    return Centroids(k, v, mass, pos, stale.masked_fill(revive, 0))


def _rotate(x, cos, sin):
    d = cos.shape[-1]
    a, b = x[..., :d].chunk(2, -1)
    rotated = x[..., :d] * cos + torch.cat((-b, a), -1) * sin
    return rotated if d == x.shape[-1] else torch.cat((rotated, x[..., d:]), -1)


class _GlobalField(BoundedField):
    @staticmethod
    def _alloc(x, n):
        return x.new_zeros((*x.shape[:-2], n, x.shape[-1]))

    @staticmethod
    def _join(xs):
        return xs[0] if len(xs) == 1 else torch.cat(xs, -2)

    _clone = staticmethod(torch.clone)

    def _flush(self, k, v, start):
        pos = torch.arange(start, start + k.size(-2), device=k.device, dtype=torch.float32).expand(k.shape[:-1])
        batch = Centroids(k.clone(), v.clone(), torch.ones_like(pos), pos.clone())
        self.gist = emeans(self.gist, batch, self.cfg.gist, self.cfg.stale_after)

    def _gist_positions(self):
        p = self.gist.pos
        n, low, high = self.gist.n, self.cfg.anchor, self.cfg.anchor + self.cfg.span - 1
        recent = self.window + self.cfg.bridge
        fraction = (self.length - p - recent) / (self.length - p.amin(-1, keepdim=True) - recent).clamp_min(1)
        x, order = (high - fraction.clamp(0, 1) * (high - low)).sort(-1)
        gap = min(1.0, (high - low) / max(1, n - 1))
        offset = torch.arange(n, device=p.device) * gap
        prime = x.clamp(low + offset, high - (n - 1) * gap + offset)
        spaced = torch.cummax(prime - offset, -1).values + offset
        return torch.empty_like(spaced).scatter_(-1, order, spaced)

    def _angles(self, pos, dtype):
        prefix = "full_attention_" if hasattr(self.rope, "full_attention_inv_freq") else ""
        inv = getattr(self.rope, prefix + "inv_freq")
        scale = getattr(self.rope, prefix + "attention_scaling", 1.0)
        phase = pos[..., None].float() * inv.float()
        phase = torch.cat((phase, phase), -1)
        return (phase.cos() * scale).to(dtype), (phase.sin() * scale).to(dtype)

    def _rotate(self, x, pos):
        if isinstance(pos, int):
            pos = torch.arange(pos, pos + x.size(-2), device=x.device)
        return _rotate(x, *self._angles(pos, x.dtype))

    def _bias(self, k, size):
        bias = k.new_zeros((*k.shape[:2], 1, size))
        if self.gist is not None:
            a = self.cfg.anchor
            bias[..., 0, a : a + self.gist.n] = self.gist.mass.clamp_min(1).log()
        return bias

    def make_mask(self, t):
        a = self.cfg.anchor
        prefix = min(a, self.length) + self.n + (self.gist.n if self.gist else 0)
        if not prefix and (self.merge or t <= a + self.window):
            return None
        device = self.tail[0].device if self.tail is not None else next(self.rope.buffers()).device
        j = torch.arange(prefix + t, device=device)
        i = j[-t:, None]
        valid = j <= i
        if not self.merge and not self.local_readout:
            valid &= (j < a) | (j > i - self.window)
        if self.gist is None:
            return valid
        return self._bias(self.tail[0], prefix + t).masked_fill(~valid, -torch.inf)

    def attend(self, q, read, scale):
        k, v, bias, cursor = read
        shape = q.shape
        rotated = self._rotate(q, cursor)
        # Relative angles in a rolling window are translation invariant. Only
        # the fixed anchor needs a correction as the virtual cursor advances.
        a = self.cfg.anchor
        if self._needs_anchor_correction(cursor, q.size(-2)):
            fixed = torch.arange(cursor, cursor + q.size(-2), device=q.device).clamp_max(a + self.window - 1)
            delta = (self._rotate(q, fixed).float() - rotated.float()).unflatten(1, (k.size(1), -1))
            correction = (delta @ k[..., :a, :].float().unsqueeze(2).transpose(-1, -2)).flatten(1, 2) * scale
            corr = F.pad(correction, (0, k.size(-2) - a))
            bias = corr.masked_fill(~bias, -torch.inf) if bias is not None else corr
        groups = q.size(1) // k.size(1)
        if bias is not None and bias.is_floating_point():
            bias = bias.to(q.dtype)
            if groups > 1 and q.size(-2) == 1:
                rotated = rotated.reshape(q.size(0), k.size(1), groups, q.size(-1))
                if bias.size(1) == q.size(1):
                    bias = bias.reshape(q.size(0), k.size(1), groups, -1)
                groups = 1
            elif bias.size(1) != q.size(1):
                bias = bias.repeat_interleave(groups, 1)
        out = F.scaled_dot_product_attention(
            rotated, k, v, attn_mask=bias, scale=scale, is_causal=bias is None and q.size(-2) > 1, enable_gqa=groups > 1
        )
        return out.reshape(shape)


def _backbone(model):
    inner = getattr(model, "model", None)
    for base in (getattr(inner, "language_model", None), inner, model):
        if hasattr(base, "layers"):
            return base
    raise ValueError("Bounded attention requires a Qwen3.5 or Gemma 4 text decoder")


def _cache_key(module):
    fn = getattr(module, "forward", module)
    return "cache" if "cache" in inspect.signature(fn).parameters else "past_key_values"


def _query_metadata(base, h, pos):
    from transformers.masking_utils import (
        create_causal_mask,
        create_sliding_window_causal_mask,
    )

    args = {
        "config": base.config,
        "inputs_embeds": h,
        "attention_mask": None,
        _cache_key(create_causal_mask): None,
        "position_ids": pos,
    }
    masks = {"full_attention": create_causal_mask(**args), "linear_attention": None}
    if hasattr(base, "unique_layer_types"):
        if "sliding_attention" in base.unique_layer_types:
            masks["sliding_attention"] = create_sliding_window_causal_mask(**args)
        angles = {kind: base.rotary_emb(h, pos, kind) for kind in base.unique_layer_types}
    else:
        rope = base.rotary_emb(h, pos[None].expand(3, -1, -1))
        angles = {"linear_attention": rope, "full_attention": rope}
    return masks, angles


def _query_layers(base, tokens, h, pos, masks, angles, taps, last, **cache):
    gemma = hasattr(base, "unique_layer_types")
    shared, tapped, pli = {}, {}, None
    if gemma and base.hidden_size_per_layer_input:
        pli = base.project_per_layer_inputs(h, base.get_per_layer_inputs(tokens, h))
    for i in range(last + 1):
        kind = base.config.layer_types[i]
        kwargs = cache.copy()
        if gemma:
            kwargs.update(
                shared_kv_states=shared,
                per_layer_input=pli[:, :, i, :] if pli is not None else None,
            )
        h = base.layers[i](
            h,
            position_embeddings=angles.get(kind),
            attention_mask=masks[kind],
            position_ids=pos,
            use_cache=bool(cache),
            **kwargs,
        )
        if i in taps:
            tapped[i] = h[0]
    return tuple(tapped[i] for i in taps)


@torch.no_grad()
def extract_query_residuals_torch(model, query_ids, tokenizer=None, taps=None):
    """Run the stateless prefix of the text decoder without a cache or output head."""
    base = _backbone(model)
    taps = taps or residual_layers(len(base.layers))
    ids, skip = query_input(tokenizer, query_ids, base.config)
    tokens = torch.as_tensor(ids, device=next(base.parameters()).device, dtype=torch.long).view(1, -1)
    h = base.embed_tokens(tokens)
    pos = torch.arange(h.size(1), device=h.device)[None]
    masks, angles = _query_metadata(base, h, pos)
    hidden = _query_layers(base, tokens, h, pos, masks, angles, taps, max(taps))
    return tuple(x[skip:] for x in hidden)


def _native_attention(model):
    """Keep Qwen prefill and decode on the same deterministic CUDA kernel."""
    if next(model.parameters()).is_cuda and "linear_attention" in _backbone(model).config.layer_types:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        return sdpa_kernel(SDPBackend.FLASH_ATTENTION)
    return nullcontext()


def _native_bytes(cache):
    """Count attention and recurrent tensors in DynamicCache or legacy layer tuples."""

    def payload(value):
        if torch.is_tensor(value):
            return value.nbytes
        if isinstance(value, dict):
            return sum(map(payload, value.values()))
        if isinstance(value, (list, tuple)):
            return sum(map(payload, value))
        return 0

    if hasattr(cache, "layers"):
        return sum(payload(vars(layer) if hasattr(layer, "__dict__") else layer) for layer in cache.layers)
    return payload(cache.to_legacy_cache() if hasattr(cache, "to_legacy_cache") else cache)


class _NativeCacheTorch:
    def __init__(self, model):
        self.model = model
        self.device = next(model.parameters()).device
        self.cache = None

    @torch.no_grad()
    def step(self, ids, keep=0):
        tokens = torch.as_tensor(ids, device=self.device, dtype=torch.long).view(1, -1)
        kwargs = {"past_key_values": self.cache} if self.cache is not None else {}
        with _native_attention(self.model), _native_qwen35_conv1d():
            out = self.model(input_ids=tokens, use_cache=True, logits_to_keep=keep or 1, **kwargs)
        self.cache = out.past_key_values
        return out.logits if keep else None

    def memory_bytes(self):
        return _native_bytes(self.cache) if self.cache is not None else 0


class BoundedCacheTorch:
    """Keep the native recurrent and sliding layers, replacing only global attention."""

    def __init__(self, model, cfg):
        from transformers import DynamicCache

        self.model = model
        self.base = base = _backbone(model)
        config = base.config
        if getattr(config, "model_type", "") not in (*_QWEN_TEXT, "gemma4_text"):
            raise ValueError("Bounded attention requires a Qwen3.5 or Gemma 4 text decoder")
        if not cfg.exact_fit:
            config._attn_implementation = "sdpa"
        heads = getattr(config, "num_global_key_value_heads", None) or config.num_key_value_heads
        kind = resolve_base_kind(cfg, num_kv_heads=heads, use_k_eq_v=getattr(config, "attention_k_eq_v", False))
        self.cfg = replace(cfg, base=kind)
        self.trained = config.max_position_embeddings
        self.device = next(base.parameters()).device
        if not cfg.exact_fit and self.device.type == "cuda" and config.model_type in _QWEN_TEXT:
            patch_qwen35_causal_conv1d()
        self.position = 0
        self.observer = None
        self.cache = DynamicCache(config=config)
        self.cache_arg = _cache_key(base)
        self.fields, self.owners = {}, {}
        owner = None
        for i, layer in enumerate(base.layers):
            if config.layer_types[i] != "full_attention":
                continue
            if not getattr(layer.self_attn, "is_kv_shared_layer", False):
                self.fields[i] = _GlobalField(self.cfg, self.trained, base.rotary_emb)
                owner = i
            self.owners[i] = owner

    def memory_bytes(self):
        return _native_bytes(self.cache) + sum(field.memory_bytes() for field in self.fields.values())

    def fork_for_readout(self, readout_window=4096, **options):
        branch = copy.copy(self)
        branch.cache = copy.copy(self.cache)
        branch.cache.layers = [fork_native_layer(layer, torch.Tensor, torch.clone) for layer in self.cache.layers]
        branch.fields = {
            i: field._copy_into(_GlobalField(field.cfg, self.trained, field.rope), readout_window, **options)
            for i, field in self.fields.items()
        }
        field = next(iter(branch.fields.values()))
        if field.local_readout:
            branch.position = field.offset
            # Gemma's sliding keys are already rotated. Translate them by the
            # same amount as the query so their relative angles are unchanged.
            for _, kind, layer in _native_cache_layers(branch):
                if kind != "sliding_attention" or layer.keys is None:
                    continue
                start = max(0, layer.keys.size(-2) - branch.position)
                phase = self.base.rotary_emb.sliding_attention_inv_freq.float() * (branch.position - self.position)
                phase = torch.cat((phase, phase))
                keys = layer.keys[..., start:, :]
                layer.keys = _rotate(keys.float(), phase.cos(), phase.sin()).to(keys.dtype)
                layer.values = layer.values[..., start:, :]
                layer.cumulative_length = branch.position
        return branch

    @contextmanager
    def attached(self):
        originals = {}
        try:
            for i in self.owners:
                module = self.base.layers[i].self_attn
                originals[module] = vars(module).get("forward")
                module.forward = partial(self._attention, i)
            yield
        finally:
            for module, original in originals.items():
                if original is None:
                    del module.forward
                else:
                    module.forward = original

    def _attention(
        self, i, hidden_states, position_embeddings=None, attention_mask=None, shared_kv_states=None, **kwargs
    ):
        a = self.base.layers[i].self_attn
        field = self.fields[self.owners[i]]
        b, t, _ = hidden_states.shape
        shape = (b, t, -1, a.head_dim)
        q = a.q_proj(hidden_states)
        gate = None
        if not hasattr(a, "is_kv_shared_layer"):
            q, gate = q.view(b, t, -1, 2 * a.head_dim).chunk(2, -1)
        q = a.q_norm(q.reshape(shape)).transpose(1, 2)
        if i in self.fields:
            raw = a.k_proj(hidden_states).view(shape)
            v = raw if a.v_proj is None else a.v_proj(hidden_states).view(shape)
            if hasattr(a, "v_norm"):
                v = a.v_norm(v)
            k = a.k_norm(raw).transpose(1, 2)
            if self.observer is not None:
                self.observer(i, q, k)
            read = field.update(k, v.transpose(1, 2))
            if getattr(a, "store_full_length_kv", False):
                shared_kv_states["full_attention"] = read
        else:
            if self.observer is not None:
                self.observer(i, q)
            read = shared_kv_states["full_attention"]
        out = field.attend(q, read, a.scaling).transpose(1, 2).reshape(b, t, -1)
        if gate is not None:
            out = out * gate.reshape(b, t, -1).sigmoid()
        return a.o_proj(out), None

    def _chunk(self, ids):
        t = ids.size(-1)
        masks = {"full_attention": None, "linear_attention": None}
        if "sliding_attention" in self.base.config.layer_types:
            window = self.base.config.sliding_window
            prev = min(self.position, window - 1)
            j = torch.arange(prev + t, device=ids.device)
            i = j[-t:, None]
            masks["sliding_attention"] = ((j <= i) & (j > i - window))[None, None] if t > 1 else None
        pos = torch.arange(self.position, self.position + t, device=self.device)[None]
        result = self.base(
            input_ids=ids, use_cache=True, position_ids=pos, attention_mask=masks, **{self.cache_arg: self.cache}
        )
        self.position += t
        return result.last_hidden_state

    @torch.no_grad()
    def step(self, ids, keep=0):
        if self.device.type == "cuda" and self.base.config.model_type in _QWEN_TEXT:
            patch_qwen35_causal_conv1d()
        tokens = torch.as_tensor(ids, device=self.device, dtype=torch.long).view(1, -1)
        outputs = []
        with self.attached():
            start = 0
            while start < tokens.size(1):
                size = min(tokens.size(1) - start, self.cfg.prefill_chunk)
                if self.position < self.trained:
                    size = min(size, self.trained - self.position)
                field = next(iter(self.fields.values()))
                if field.merge:
                    size = min(size, max(0, self.cfg.anchor - self.position) + field.capacity - field.n)
                states = self._chunk(tokens[:, start : start + size])
                start += size
                take = min(size, keep - (tokens.size(1) - start))
                if take > 0:
                    outputs.append(states[:, -take:])
        if outputs:
            logits = self.model.lm_head(torch.cat(outputs, 1))
            cap = getattr(self.base.config, "final_logit_softcapping", None)
            return logits if cap is None else (logits / cap).tanh() * cap


_CAPTURE_ERRORS = (RuntimeError, ValueError, TypeError, AttributeError, AssertionError, LookupError)


def _observed_layers(observe):
    if observe is None:
        return ()
    return tuple(sorted(i for i, (slot, _, _) in observe.select.items() if slot is not None))


class _QueryBucket:
    """Inputs and outputs live outside the runner's graph pool and outlast capture."""

    def __init__(self, base, taps, length, observe, layers):
        self.base, self.taps = base, taps
        self.last = max((*taps, *layers))
        self.select = {i: observe.select[i][2] for i in layers}
        device = next(base.parameters()).device
        self.ids = torch.zeros((1, length), dtype=torch.long, device=device)
        self.pos = torch.arange(length, device=device)[None]
        self.tap_bufs, self.q_bufs = {}, {}
        self.graph = None

    def record(self, i, q, k=None):
        if i in self.select:
            selected = self.select[i](q[0])
            if i not in self.q_bufs:
                self.q_bufs[i] = torch.empty_like(selected)
            self.q_bufs[i].copy_(selected)

    def forward(self, masks, angles=None, **cache):
        h = self.base.embed_tokens(self.ids)
        if angles is None:
            # The read-only global fields supply their own rotary embeddings.
            angles = {}
            if "sliding_attention" in masks:
                angles["sliding_attention"] = self.base.rotary_emb(h, self.pos, "sliding_attention")
        hidden = _query_layers(self.base, self.ids, h, self.pos, masks, angles, self.taps, self.last, **cache)
        for i, x in zip(self.taps, hidden, strict=True):
            if i not in self.tap_bufs:
                self.tap_bufs[i] = torch.empty_like(x)
            self.tap_bufs[i].copy_(x)

    def result(self, observe, length, skip):
        hidden = tuple(self.tap_bufs[i][skip:length].clone() for i in self.taps)
        heads = None
        if observe is not None:
            heads = {observe.select[i][0]: self.q_bufs[i][:, :length].clone() for i in self.select}
        return hidden, heads


def _check_replay(actual, reference, *, cached):
    hidden, heads = actual
    expected, queries = reference
    if (heads or {}).keys() != (queries or {}).keys():
        raise ValueError("Query graph returned different attention layers")
    pairs = list(zip(hidden, expected, strict=True))
    pairs.extend((q, queries[i]) for i, q in (heads or {}).items())
    if any(x.shape != y.shape for x, y in pairs):
        raise ValueError("Query graph output shape mismatch")
    checks = []
    for x, y in pairs:
        if not x.numel():
            continue
        ref = y.float()
        diff = x.float() - ref
        if x.dtype == torch.float32:
            limit = 1e-3
        elif cached:
            # Padding can change rounding. Bound both the overall deviation
            # and individual outliers at the scale of each tap or query tensor.
            relative = diff.norm() / ref.norm().clamp_min(1e-6)
            checks.append(("relative L2 error", relative, 2e-2))
            limit = 5e-2 + 3e-2 * ref.abs().amax()
        else:
            limit = 2e-2 + 1e-2 * ref.abs().amax()
        checks.append(("maximum absolute error", diff.abs().amax(), limit))
    if checks:
        # Synchronize once for the whole bucket.
        passed = torch.stack([value < limit for _, value, limit in checks]).tolist()
        for ok, (metric, value, limit) in zip(passed, checks, strict=True):
            if not ok:
                raise ValueError(f"Query graph {metric} {value:g} exceeds tolerance {limit:g}")


class _QueryRunner:
    """Capture each shape once. Only private buffers and model weights are live on replay."""

    def __init__(self, stats):
        self.stats = stats
        self.buckets = {}
        self.disabled = False
        self.pool = self.side = None

    def close(self):
        for bucket in self.buckets.values():
            if bucket.graph is not None:
                # An interrupted capture may already have invalidated its handle.
                with suppress(RuntimeError):
                    bucket.graph.reset()
        self.buckets.clear()
        self.pool = self.side = None

    def _capture(self, bucket, cache, observe, reference):
        current = torch.cuda.current_stream()
        self.side.wait_stream(current)
        try:
            with torch.cuda.stream(self.side), self._attached(bucket, cache) as forward:
                forward()
                forward()
                if reference is None:
                    reference = bucket.result(observe, bucket.ids.size(1), 0)
                bucket.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(bucket.graph, pool=self.pool, stream=self.side):
                    forward()
        finally:
            current.wait_stream(self.side)
        for buf in (*bucket.tap_bufs.values(), *bucket.q_bufs.values()):
            buf.record_stream(current)
            buf.zero_()
        return reference

    def bucket(self, base, taps, length, observe, cache):
        size = next(n for n in self.sizes if n >= length)
        layers = _observed_layers(observe)
        key = (size, layers)
        bucket = self.buckets.get(key)
        if bucket is None:
            bucket = _QueryBucket(base, taps, size, observe, layers)
            self._allocate(bucket, cache)
            self.buckets[key] = bucket
        return bucket

    def replay(self, bucket, ids, observe, skip, cache, reference):
        length = len(ids)
        tokens = torch.as_tensor(ids, dtype=torch.long, device=bucket.ids.device).view(1, -1)
        bucket.ids[:, :length].copy_(tokens)
        # Every mixer is causal. The padded suffix cannot affect real query tokens.
        bucket.ids[:, length:].zero_()
        if cache is not None:
            self._load(bucket, cache, length)
        if bucket.graph is None:
            reference = self._capture(bucket, cache, observe, reference)
        bucket.graph.replay()
        result = bucket.result(observe, length, skip)
        if reference is not None:
            actual = result if cache is not None else bucket.result(observe, bucket.ids.size(1), 0)
            _check_replay(actual, reference, cached=cache is not None)
            self.stats[self.name + "_captures"] += 1
        self.stats[self.name + "_replays"] += 1
        return result


class _StatelessQueryRunner(_QueryRunner):
    name = "stateless"
    sizes = (64, 128, 256, 384, 512, 768, 1024)

    @staticmethod
    def _allocate(bucket, cache):
        h = bucket.base.embed_tokens(bucket.ids)
        bucket.masks, bucket.angles = _query_metadata(bucket.base, h, bucket.pos)

    @staticmethod
    @contextmanager
    def _attached(bucket, cache):
        def record(i, module, args, output):
            bucket.record(i, output.transpose(1, 2))

        with ExitStack() as hooks:
            for i in bucket.select:
                norm = bucket.base.layers[i].self_attn.q_norm
                hooks.enter_context(norm.register_forward_hook(partial(record, i)))
            yield partial(bucket.forward, bucket.masks, bucket.angles)


def _prefix_capacity(field):
    return field.cfg.anchor + (field.cfg.gist if field.merge else 0) + field.capacity


class _ReadOnlyGlobal:
    """Fixed query slots follow a variable-length prefix and a masked gap."""

    def __init__(self, field, pos, causal):
        self.start = _prefix_capacity(field)
        self.causal = causal
        size = self.start + pos.size(1)
        self.k, self.v = (field._alloc(x, size) for x in field.anchor)
        heads = self.k.size(1) if field.merge else 1
        self.bias = self.k.new_zeros((1, heads, 1, size))
        self.cos, self.sin = field._angles(pos, self.k.dtype)

    def load(self, field, length, positions):
        # Mirror the readout fork's window and chronological tail without
        # copying its storage. _prefix only reads these views.
        view = copy.copy(field)
        view.window = max(field.cfg.readout_window, field.n)
        view.n = min(field.n, max(0, field.cfg.readout_window - length))
        view.first = 0
        view.tail = tuple(field._ordered(x)[..., field.n - view.n :, :] for x in field.tail)
        keys, values, cursor = view._prefix(field.length + length > field.trained)
        end = 0
        for k, v in zip(keys, values, strict=True):
            start, end = end, end + k.size(-2)
            self.k[..., start:end, :].copy_(k)
            self.v[..., start:end, :].copy_(v)
        self.bias.zero_()
        self.bias[..., end : self.start].fill_(-torch.inf)
        if field.gist is not None:
            a = field.cfg.anchor
            self.bias[..., 0, a : a + field.gist.n].copy_(field.gist.mass.clamp_min(1).log())
        cos, sin = field._angles(positions + cursor, self.k.dtype)
        self.cos.copy_(cos)
        self.sin.copy_(sin)

    def update(self, k, v):
        self.k[..., self.start :, :].copy_(_rotate(k, self.cos, self.sin))
        self.v[..., self.start :, :].copy_(v)
        return self.k, self.v, self.bias + self.causal, self.cos, self.sin

    @staticmethod
    def attend(q, read, scale):
        k, v, bias, cos, sin = read
        groups = q.size(1) // k.size(1)
        if groups > 1 and bias.size(1) > 1:
            bias = bias.repeat_interleave(groups, 1)
        return F.scaled_dot_product_attention(
            _rotate(q, cos, sin),
            k,
            v,
            attn_mask=bias,
            scale=scale,
            enable_gqa=groups > 1,
        )


def _native_cache_layers(cache):
    """Shared sliding layers consume their owner's keys and have no local state."""
    for i, layer in enumerate(cache.cache.layers):
        kind = cache.base.config.layer_types[i]
        if kind == "sliding_attention" and getattr(cache.base.layers[i].self_attn, "is_kv_shared_layer", False):
            continue
        yield i, kind, layer


class _ReadOnlyNativeCache:
    """Give native layers private sliding buffers and immutable recurrent inputs."""

    def __init__(self, cache, pos):
        self.layers, self.sliding = {}, {}
        self.masks = {"full_attention": None, "linear_attention": None}
        config = cache.base.config
        for i, kind, layer in _native_cache_layers(cache):
            if kind == "linear_attention":
                self.layers[i] = SimpleNamespace(
                    conv_states={0: torch.empty_like(layer.conv_states[0])},
                    recurrent_states={0: torch.empty_like(layer.recurrent_states[0])},
                    record_past=False,
                )
            elif kind == "sliding_attention":
                self.start = config.sliding_window - 1
                size = self.start + pos.size(1)
                self.sliding[i] = tuple(_GlobalField._alloc(x, size) for x in (layer.keys, layer.values))
        if self.sliding:
            self.rows = pos[0, :, None]
            self.cols = torch.arange(self.start, device=pos.device)
            mask = torch.empty(
                (1, 1, pos.size(1), self.start + pos.size(1)),
                dtype=torch.bool,
                device=pos.device,
            )
            mask[..., self.start :] = (pos <= self.rows) & (self.rows - pos < config.sliding_window)
            self.masks["sliding_attention"] = mask

    def load(self, cache):
        layers = cache.cache.layers
        for i, buffers in self.layers.items():
            buffers.conv_states[0].copy_(layers[i].conv_states[0])
            buffers.recurrent_states[0].copy_(layers[i].recurrent_states[0])
        if self.sliding:
            prev = layers[next(iter(self.sliding))].keys.size(-2)
            for i, (k, v) in self.sliding.items():
                k[..., :prev, :].copy_(layers[i].keys)
                v[..., :prev, :].copy_(layers[i].values)
            valid = (self.cols < prev) & (self.cols > prev + self.rows - cache.base.config.sliding_window)
            self.masks["sliding_attention"][..., : self.start].copy_(valid)

    def update(self, k, v, layer_idx, *args, **kwargs):
        keys, values = self.sliding[layer_idx]
        keys[..., self.start :, :].copy_(k)
        values[..., self.start :, :].copy_(v)
        return keys, values

    def has_previous_state(self, layer_idx, state_idx=0):
        return True

    def get_conv_state(self, layer_idx, state_idx=0):
        return self.layers[layer_idx].conv_states[state_idx]

    def get_recurrent_state(self, layer_idx, state_idx=0):
        return self.layers[layer_idx].recurrent_states[state_idx]

    def get_recurrent_states_to_keep(self, layer_idx):
        return 0

    def is_recording_past(self, layer_idx):
        return False

    def increase_count(self, layer_idx, state_idx=0):
        pass

    def update_conv_state(self, mixed_qkv, layer_idx, state_idx=0, **kwargs):
        return torch.cat([self.layers[layer_idx].conv_states[state_idx], mixed_qkv], dim=-1)

    def update_recurrent_state(self, val, layer_idx, **kwargs):
        return val


class _CachedQueryRunner(_QueryRunner):
    name = "cached"
    sizes = (64, 128, 256)

    @staticmethod
    def eligible(cache, length):
        if cache.position <= 0 or not cache.fields:
            return False
        cfg = cache.cfg
        for field in cache.fields.values():
            # Eager readout splits a query at the training boundary and changes
            # rotary frames. One set of prefix keys cannot represent both.
            if field.length < field.trained < field.length + length:
                return False
            if not field.merge and field.length > field.trained:
                return False
            window = max(cfg.readout_window, field.n)
            if not field.merge and length > window:
                return False
            if field.merge and field.n + length >= window + cfg.bridge:
                return False
            tail = min(field.n, max(0, cfg.readout_window - length))
            prefix = min(field.length, cfg.anchor) + tail + (field.gist.n if field.gist else 0)
            if prefix > _prefix_capacity(field):
                return False
        config = cache.base.config
        for _, kind, layer in _native_cache_layers(cache):
            if kind == "linear_attention" and not layer.has_previous_state.get(0, False):
                return False
            if kind == "sliding_attention" and (
                getattr(layer, "keys", None) is None or layer.keys.size(-2) > config.sliding_window - 1
            ):
                return False
        return True

    @staticmethod
    def _allocate(bucket, cache):
        length = bucket.ids.size(1)
        field = next(iter(cache.fields.values()))
        capacity = _prefix_capacity(field)
        causal = field.anchor[0].new_full((length, capacity + length), -torch.inf).triu_(capacity + 1)
        bucket.fields = {i: _ReadOnlyGlobal(f, bucket.pos, causal[None, None]) for i, f in cache.fields.items()}
        bucket.native = _ReadOnlyNativeCache(cache, bucket.pos)
        bucket.steps, bucket.pos = bucket.pos, torch.empty_like(bucket.pos)

    @staticmethod
    def _load(bucket, cache, length):
        torch.add(bucket.steps, cache.position, out=bucket.pos)
        for i, buffers in bucket.fields.items():
            buffers.load(cache.fields[i], length, bucket.steps)
        bucket.native.load(cache)

    @staticmethod
    @contextmanager
    def _attached(bucket, cache):
        # Reuse the normal projections, gating and KV sharing. Neither the
        # observer nor the attention wrappers survive capture on the model.
        reader = copy.copy(cache)
        reader.cache, reader.fields, reader.observer = bucket.native, bucket.fields, bucket.record

        with reader.attached():
            yield partial(bucket.forward, bucket.native.masks, **{reader.cache_arg: bucket.native})


class BoundedRecallSessionTorch(RecallSession):
    _binary_class = ResidualBinaryIndexTorch
    _key_class = NoPEKeyIndexTorch
    _compact_key_class = CompactNoPEKeyIndexTorch
    _reverse_class = ReverseAnchorIndexTorch

    def __init__(self, model, tokenizer, cfg, projections=None):
        self.model, self.tokenizer, self.cfg = model, tokenizer, cfg
        self.projections = projections
        base = _backbone(model)
        self.taps = residual_layers(len(base.layers))
        if not cfg.exact_fit and next(base.parameters()).is_cuda and base.config.model_type in _QWEN_TEXT:
            patch_qwen35_causal_conv1d()
        self.query_graph_stats = {
            "stateless_captures": 0,
            "stateless_replays": 0,
            "stateless_fallbacks": 0,
            "cached_captures": 0,
            "cached_replays": 0,
            "cached_fallbacks": 0,
            "last_error": None,
        }
        self._stateless_runner = _StatelessQueryRunner(self.query_graph_stats)
        self._cached_runner = _CachedQueryRunner(self.query_graph_stats)
        self._query_signature = None
        self.reset()

    def reset(self, *, opening=(), query_prefix_skip=0):
        super().reset(opening=opening, query_prefix_skip=query_prefix_skip)
        base = _backbone(self.model)
        param = next(base.parameters())
        signature = (
            self.model,
            base,
            param.device,
            param.dtype,
            param.data_ptr(),
            tuple(self.taps),
            (self.cfg.base, self.cfg.anchor, self.cfg.gist, self.cfg.window, self.cfg.bridge),
            tuple(base.config.layer_types),
            getattr(base.config, "sliding_window", None),
        )
        if self._query_signature is not None and signature != self._query_signature:
            self.close_query_graphs()
        self._query_signature = signature

    def close_query_graphs(self):
        """Release all captured graphs and allow the next query to capture afresh."""
        for runner in (self._stateless_runner, self._cached_runner):
            runner.close()
            runner.disabled = False

    @torch.inference_mode()
    def _run_query_graph(self, runner, ids, observe, skip=0, cache=None):
        reference = None
        try:
            if (
                not runner.disabled
                and 1 <= len(ids) <= runner.sizes[-1]
                and (cache is None or runner.eligible(cache, len(ids)))
            ):
                base = _backbone(self.model)
                with torch.cuda.device(next(base.parameters()).device):
                    if runner.pool is None:
                        # Resetting a failed capture can unmap its stream's cuBLAS workspace.
                        runner.pool = torch.cuda.graph_pool_handle()
                        runner.side = torch.cuda.Stream()
                    bucket = runner.bucket(base, self.taps, len(ids), observe, cache)
                    if cache is not None and bucket.graph is None:
                        reference = super()._query_with_cache(ids)
                    return runner.replay(bucket, ids, observe, skip, cache, reference)
        except _CAPTURE_ERRORS as exc:
            runner.disabled = True
            runner.close()
            self.query_graph_stats["last_error"] = f"{runner.name}: {type(exc).__name__}: {exc}"
        self.query_graph_stats[runner.name + "_fallbacks"] += 1
        return reference

    def _fresh_cache(self):
        cache = BoundedCacheTorch(self.model, self.cfg)
        self.cfg, self.trained = cache.cfg, cache.trained
        self._bos = bos_token(self.tokenizer, cache.base.config)
        return cache

    def _layout(self):
        base = self.cache.base
        owners, layout, selectors = {}, [], {}
        for i, owner in self.cache.owners.items():
            attn = base.layers[i].self_attn
            if attn.head_dim not in selectors:
                mask = nope_mask_for_rope_torch(base.rotary_emb, attn.head_dim)
                selectors[attn.head_dim] = dimension_selector(mask, torch.cat) if mask.any() else None
            select = selectors[attn.head_dim]
            if select is not None:
                slot = owners.setdefault(owner, len(owners))
                layout.append((i, slot, select, attn.scaling))
        return layout

    def _fresh_exact_cache(self):
        return _NativeCacheTorch(self.model)

    def _fork(self, **options):
        return self.cache.fork_for_readout(self.cfg.readout_window, **options)

    @staticmethod
    def _fields(cache):
        return cache.fields.values()

    def _sync(self, *xs):
        if self.cache.device.type == "cuda":
            torch.cuda.synchronize(self.cache.device)

    def _query_hidden(self, ids, observe=None):
        base = _backbone(self.model)
        if not self.model.training and next(base.parameters()).is_cuda:
            prepared, skip = query_input(self.tokenizer, ids, base.config)
            result = self._run_query_graph(self._stateless_runner, prepared, observe, skip)
            if result is not None:
                hidden, heads = result
                for slot, q in (heads or {}).items():
                    observe._queries.setdefault(slot, []).append(q)
                return hidden
        return self._eager_query_hidden(ids, observe)

    def _eager_query_hidden(self, ids, observe=None):
        if observe is None:
            return extract_query_residuals_torch(self.model, ids, self.tokenizer, self.taps)

        def tap(i, module, args, output):
            observe(i, output.transpose(1, 2))

        # The stateless pass uses the native attention modules. Their normalized
        # queries are available immediately before the rotary embedding.
        with ExitStack() as hooks:
            base = _backbone(self.model)
            layers = _observed_layers(observe)
            for i in layers:
                norm = base.layers[i].self_attn.q_norm
                hooks.enter_context(norm.register_forward_hook(partial(tap, i)))
            taps = (*self.taps, layers[-1]) if layers else self.taps
            return extract_query_residuals_torch(self.model, ids, self.tokenizer, taps)[: len(self.taps)]

    def _query_with_cache(self, ids):
        if isinstance(self.cache, BoundedCacheTorch) and self.cache.device.type == "cuda" and not self.model.training:
            observe = self._observe(queries=self.qk_index is not None, keys=False)
            result = self._run_query_graph(self._cached_runner, ids, observe, cache=self.cache)
            if result is not None:
                return result
        return super()._query_with_cache(ids)

    @staticmethod
    def _memory(cache):
        return cache.memory_bytes()

    @staticmethod
    def _step(cache, ids, *, last=True):
        if not last:
            return cache.step(ids)
        return cache.step(ids, keep=1)[0, -1]

    _step_exact = _step

    def _archive_chunks(self, ids, size):
        # Keep the caller's chunk boundaries. BoundedCacheTorch.step handles
        # the additional splits needed for centroid flushes within each chunk.
        return self._chunks(ids, size, self.cache.position)

    def archive(self, token_ids, chunk_size=512):
        if len(token_ids) and self.cfg.residual_storage_tier == "host":
            self.index.reserve(len(self.index.cold_ids) + len(token_ids), device=self.cache.device)
        return super().archive(token_ids, chunk_size)

    @torch.no_grad()
    def _capture_chunk(self, cache, part, observe):
        collected = {i: [] for i in self.taps}

        def tap(i, module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            collected[i].append(h[0].detach())

        with ExitStack() as hooks:
            for i in collected:
                hooks.enter_context(cache.base.layers[i].register_forward_hook(partial(tap, i)))
            if observe is not None:
                cache.observer = observe
                hooks.callback(setattr, cache, "observer", None)
            cache.step(part)
        return tuple(torch.cat(collected[i]) if len(collected[i]) > 1 else collected[i][0] for i in self.taps)

    def stream_answer(
        self,
        prompt_ids,
        *,
        max_tokens,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        seed=None,
        blocked_token=None,
        eos_ids=(),
        stats_out=None,
        explicit_query_start=None,
        explicit_query_end: int | None = None,
        query_prefix_skip=0,
        prefill_chunk=None,
    ):
        from .qwen4.model import _sample_next

        stats = {} if stats_out is None else stats_out
        rng = None
        if temperature and seed is not None:
            rng = torch.Generator(device=self.cache.device).manual_seed(seed)
        if max_tokens <= 0:
            return
        branch, logits = self._prepare(
            prompt_ids, stats, explicit_query_start, prefill_chunk, max_tokens, explicit_query_end, query_prefix_skip
        )
        token = None
        start = time.perf_counter()
        try:
            for i in range(max_tokens):
                if i:
                    logits = self._step(branch, [token])
                if blocked_token is not None:
                    logits[blocked_token] = -torch.inf
                token = _sample_next(logits, temperature, top_p, top_k, generator=rng)
                yield token
                if token in eos_ids:
                    break
        finally:
            stats.update(decode_tokens=i, rounds_s=time.perf_counter() - start, kv_bytes=branch.memory_bytes())


def stream_tokens_bounded(model, ids, *, explicit_query_end: int | None = None, **kwargs):
    if model.bounded_session is None:
        cfg = model.bounded_cfg or parse_bounded_kv_config(model.global_kv)
        model.bounded_session = BoundedRecallSessionTorch(model.target, model.tokenizer, cfg)
    return model.bounded_session.stream_answer(ids, explicit_query_end=explicit_query_end, **kwargs)
