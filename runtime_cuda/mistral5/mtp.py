"""Nano draft companions, lossless three-token verification."""

from functools import partial
from pathlib import Path
from random import Random
from weakref import proxy

import torch
from safetensors.torch import load_file

from runtime_mlx.mistral5 import FORMAT, VARIANTS

from . import codecs as codec
from . import triton_kernels as kernels
from .arch import MTP, Weights
from .cuda_graph import (
    BatchState,
    packed_linear,
)
from .disk_stores import ChunkedFileReader
from .pack_layers import check_file, load_pt, packed_matrix, read_json

VERIFY_K = 3


def probabilities(
    logits,
    temperature=1.0,
    top_p=1.0,
    min_p=0.005,
    top_k=0,
):
    """Restrict the vocabulary, then apply nucleus and relative cutoffs."""
    if not 0 < top_p <= 1 or top_k < 0 or temperature < 0 or not 0 <= min_p <= 1:
        raise ValueError("invalid sampling parameters")
    if temperature == 0:
        return torch.zeros_like(logits, dtype=torch.float64).scatter_(
            -1, logits.argmax(-1, keepdim=True), 1.0
        )
    x = logits.double()
    p = ((x - x.amax(-1, keepdim=True)) / temperature).exp()
    indices = None
    if 0 < top_k < p.size(-1):
        p, indices = p.topk(top_k, dim=-1, sorted=top_p < 1)
    if top_p < 1:
        if indices is None:
            p, indices = p.sort(dim=-1, descending=True)
        cdf = p.cumsum(-1)
        p[..., 1:].masked_fill_(cdf[..., :-1] >= top_p * cdf[..., -1:], 0)
    p.masked_fill_(p < min_p, 0)
    p = p / p.sum(-1, keepdim=True)
    if indices is None:
        return p
    return torch.zeros_like(x).scatter_(-1, indices, p)


def categorical(p, uniforms):
    """One independent uniform per row. Token order is the common coupling."""
    cdf = p.cumsum(-1)
    u = torch.as_tensor(uniforms, dtype=p.dtype, device=p.device).reshape(
        *p.shape[:-1], 1
    )
    return (
        torch.searchsorted(cdf, u * cdf[..., -1:], right=True)
        .squeeze(-1)
        .clamp_max(p.size(-1) - 1)
    )


def sample_logits(logits, rngs, temperature=1.0, min_p=0.005, top_p=1.0, top_k=0):
    if temperature == 0:
        return logits.argmax(-1)
    return categorical(
        probabilities(logits, temperature, top_p, min_p, top_k),
        [r.random() for r in rngs],
    )


def acceptance(target, proposal):
    """Pointwise acceptance and the normalized positive residual on rejection."""
    ratio = torch.where(proposal > 0, (target / proposal).clamp_max(1), 0)
    residual = (target - proposal).clamp_min(0)
    mass = residual.sum(-1, keepdim=True)
    return ratio, torch.where(mass > 0, residual / mass, target)


def reject_sample(
    target, proposal, drafts, rng, *, temperature=1.0, min_p=0.005, top_p=1.0, top_k=0
):
    """Rejection sampling. Return the accepted prefix followed by one fresh token.

    Inputs are logits. Apply exactly the same sampling law used to draw drafts.
    The last target row supplies the bonus when all proposals are accepted.
    """
    k = len(drafts)
    if (
        target.ndim != 2
        or target.size(0) != k + 1
        or proposal.shape != target[:-1].shape
    ):
        raise ValueError("expected k draft and k+1 target distributions")
    if temperature == 0:
        best = target.argmax(-1).tolist()
        for j, token in enumerate(drafts):
            if token != best[j]:
                return best[: j + 1]
        return best
    p, q = (
        probabilities(z, temperature, top_p, min_p, top_k) for z in (target, proposal)
    )
    ratios, residuals = acceptance(p[:-1], q)
    ids = torch.as_tensor(drafts, device=q.device).view(-1, 1)
    selected = ratios.gather(1, ids).flatten()
    uniforms = torch.tensor(
        [rng.random() for _ in drafts], device=p.device, dtype=p.dtype
    )
    accepted = int((uniforms < selected).long().cumprod(0).sum().item())
    dist = p[-1] if accepted == k else residuals[accepted]
    return list(drafts[:accepted]) + [int(categorical(dist, rng.random()).item())]


def load_mtp(model, variant, root, *, verify=True):
    if variant not in VARIANTS:
        raise ValueError(variant)
    c, device = model.config, model.device
    root = Path(root)
    if (root / "dense.safetensors").is_file():
        path = root
        index = None
    else:
        path = root / variant
        index = read_json(root / "manifest.json")
    if index is not None and (
        index["format"],
        index["count"],
        index["dim"],
        index["inter"],
    ) != (
        FORMAT,
        c.experts,
        c.latent,
        c.expert_hidden,
    ):
        raise ValueError("MTP dimensions do not match target")
    meta = read_json(path / "manifest.json")
    rate = meta["experts"]["rate"]
    if (index is not None and meta != index["variants"][variant]) or rate != (
        "mxfp4" if variant == "mtp_stock" else "rtr2"
    ):
        raise ValueError("wrong companion manifest")
    if verify:
        for key, name in (
            ("dense", "dense.safetensors"),
            ("experts", "experts.bin"),
            ("codebooks", "codebooks.pt"),
        ):
            check_file(path / name, meta[key])
    data = load_file(path / "dense.safetensors")
    matrices = {
        name: packed_matrix(data, name, info, device)
        for name, info in meta["dense"]["matrices"].items()
    }
    tables = {k: v.to(device) for k, v in load_pt(path / "codebooks.pt").items()}
    base = {
        k: v.to(device)
        for k, v in data.items()
        if not k.endswith((".codes", ".scales"))
    }
    size = codec.expert_bytes(c.latent, c.expert_hidden, rate)
    records = ChunkedFileReader.load(
        path / "experts.bin", torch.empty(c.experts, size, dtype=torch.uint8)
    ).to(device)

    def experts(prefix, x, ids):
        return kernels.moe(x, ids, c, rate, records=records, table=tables.get(rate))

    w = Weights(base, c, experts=experts)
    w.linear = partial(packed_linear, proxy(w), matrices, tables)
    return MTP(w).eval()


class DraftEngine:
    """The one-layer DSA cache is shared across all three proposal depths."""

    def __init__(self, target, head):
        self.model, self.head, self.target = target.model, head, target
        c = self.model.config
        if c.mtp_depth != VERIFY_K or c.mtp_layers != 1:
            raise ValueError("expected the Nano depth-three companion")
        self.state = BatchState(1, target.capacity, self.model.device)
        self.graph = None

    def seek(self, position):
        # DSA only appends. Everything after the cursor is masked and replaced.
        self.state.position = position
        self.state.cursor.fill_(position)

    @torch.no_grad()
    def align(self, tokens, previous_hidden):
        if not len(tokens):
            return
        if previous_hidden.size(1) != len(tokens):
            raise ValueError(
                "draft alignment requires one prior target state per token"
            )
        for j in range(0, len(tokens), 512):
            ids = torch.as_tensor(tokens[j : j + 512], dtype=torch.long)[None]
            self.state.visible = self.state.position + ids.size(1)
            self.head(
                self.model.embed(ids), previous_hidden[:, j : j + 512], self.state
            )
        self.state.visible = None

    def _run(self, x, h):
        result, _ = self.head(x, h, self.state)
        return self.model.logits(result)[0, 0], result

    @torch.no_grad()
    def _step(self, token, hidden):
        x = self.model.embed(torch.tensor([[token]]))
        if not self.target.capture:
            return self._run(x, hidden)
        if self.graph is None:
            self.x, self.h = x.clone(), hidden.clone()
            mark = self.state.position
            current = torch.cuda.current_stream(x.device)
            stream = torch.cuda.Stream(device=x.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._run(self.x, self.h)
                    self.seek(mark)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.output = self._run(self.x, self.h)
                self.seek(mark)
            current.wait_stream(stream)
        self.x.copy_(x)
        self.h.copy_(hidden)
        self.graph.replay()
        self.state.position += 1
        return self.output

    def step(self, token, hidden):
        logits, result = self._step(token, hidden)
        if self.target.capture:
            return logits.clone(), result.clone()
        return logits, result


class SpecDecoder:
    """One target token plus three proposals per static verification grid."""

    def __init__(
        self,
        target,
        head,
        *,
        temperature=1.0,
        min_p=0.005,
        top_p=1.0,
        top_k=0,
        seed=0,
        verify_k=VERIFY_K,
    ):
        if verify_k != 3:
            raise ValueError("Nano verifies three proposals")
        self.target, self.draft = target, DraftEngine(target, head)
        self.temperature, self.rng, self.min_p = temperature, Random(seed), min_p
        self.top_p, self.top_k = top_p, top_k
        self.accepted = self.proposed = self.blocks = 0

    def _sample(self, logits):
        return int(
            sample_logits(
                logits, [self.rng], self.temperature, self.min_p, self.top_p, self.top_k
            ).item()
        )

    @torch.no_grad()
    def start(self, prompt):
        logits, hidden = self.target.start([prompt], return_hidden=True)
        self.draft.seek(0)
        self.draft.align(prompt[1:], hidden[0][:, :-1])
        self.hidden = hidden[0][:, -1:].clone()
        self.root = self._sample(logits)

    @torch.no_grad()
    def block(self, *, remaining=VERIFY_K + 1, eos_id=None):
        token = kernels.serial_rows.set(False)
        try:
            return self._block(remaining, eos_id)
        finally:
            kernels.serial_rows.reset(token)

    def _block(self, remaining, eos_id):
        target, draft = self.target, self.draft
        width = min(VERIFY_K + 1, remaining, target.capacity - target.state.position)
        if width < 1:
            raise ValueError("no remaining verification capacity")
        if width == 1 or self.root == eos_id:
            # Commit just the root. There is no draft proposal to verify.
            root = self.root
            draft.align([root], self.hidden)
            p, h = target._forward([[root]])
            self.hidden = h.clone()
            self.root = self._sample(p[:, 0])
            return [root]
        snapshot = target.checkpoint(width)
        mark = draft.state.position
        proposals, logits = [self.root], []
        h = self.hidden
        for _ in range(width - 1):
            q, h = draft._step(proposals[-1], h)
            # Graph output storage is reused at the next draft step.
            logits.append(q.clone())
            proposals.append(self._sample(q[None]))
            if proposals[-1] == eos_id:
                break
        p, verified = target._forward([proposals])
        decision = reject_sample(
            p[0],
            torch.stack(logits),
            proposals[1:],
            self.rng,
            temperature=self.temperature,
            min_p=self.min_p,
            top_p=self.top_p,
            top_k=self.top_k,
        )
        count = len(decision)
        if count < len(proposals):
            # Restore recurrence, convolution, both DSA caches and the cursor.
            # Only the accepted prefix is advanced, never the correction token.
            target.restore(snapshot)
            _, verified = target._forward([proposals[:count]])
        # The root used a real target state. Replace speculative draft states
        # for accepted tokens with their actual predecessor's target states.
        draft.seek(mark + 1)
        draft.align(proposals[1:count], verified[:, : count - 1])
        self.hidden = verified[:, count - 1 : count].clone()
        self.root = decision[-1]
        self.accepted += count - 1
        self.proposed += len(logits)
        self.blocks += 1
        return proposals[:count]
