"""Single-sequence generation. Each verifier input is the bonus token plus K drafts."""

import time

import numpy as np

from . import EOS, VERIFY_K
from .cache import CHUNK, GenerationStats


def check_cancelled(gone):
    if gone and gone():
        from ..server import ClientGone

        raise ClientGone()


class ProposalProbabilities(list):
    """Already-filtered MLX distributions, one per proposed token."""


def _nucleus(mx, p, fraction):
    """Keep the smallest stable descending prefix whose mass reaches fraction."""
    mass = fraction * mx.sum(p, axis=-1, keepdims=True)
    if p.shape[-1] <= 4096:
        order = mx.argsort(-p, axis=-1)
        sorted_p = mx.take_along_axis(p, order, axis=-1)
        keep = mx.cumsum(sorted_p, axis=-1, inclusive=False) < mass
        return mx.put_along_axis(mx.zeros_like(p), order, sorted_p * keep, axis=-1)

    # No small top-k shortlist. Positive float32 bit patterns are ordered, so
    # select the exact cutoff by mass without sorting the whole vocabulary.
    bits = p.view(mx.uint32)
    cutoff = mx.zeros_like(mass, dtype=mx.uint32)
    for bit in reversed(range(30)):  # weights are in [0, 1]
        trial = cutoff | (1 << bit)
        above = mx.sum(mx.where(bits >= trial, p, 0), axis=-1, keepdims=True)
        cutoff = mx.where(above >= mass, trial, cutoff)
    higher = bits > cutoff
    tied = bits == cutoff
    before = mx.sum(mx.where(higher, p, 0), axis=-1, keepdims=True)
    rank = mx.cumsum(tied.astype(mx.int32), axis=-1, inclusive=False)
    return mx.where(higher | (tied & (before + rank * p < mass)), p, 0)


class Sampler:
    def __init__(
        self, temp=0.0, top_p=1.0, top_k=0, min_p=0.0, seed=None, *, blocked=None
    ):
        if (
            not 0 <= top_p <= 1
            or not 0 <= min_p <= 1
            or top_k < 0
            or not 0 <= temp <= 2
        ):
            raise ValueError("invalid sampling parameters")
        self.greedy = not temp or not top_p or top_k == 1
        self.temp, self.top_p, self.top_k, self.min_p = temp, top_p, top_k, min_p
        self.blocked = blocked
        self.rng = np.random.default_rng(None if seed is None else seed % (1 << 64))

    def _mask(self, logits):
        if self.blocked is None:
            return logits
        if hasattr(logits, "detach"):
            logits = logits.clone()
        elif type(logits).__module__ == "mlx.core":
            import mlx.core as mx

            logits = mx.array(logits)
        else:
            logits = np.array(logits, copy=True)
        logits[..., self.blocked] = -float("inf")
        return logits

    def distribution(self, logits):
        logits = self._mask(logits)
        if type(logits).__module__ == "mlx.core":
            import mlx.core as mx

            z = logits.astype(mx.float32)
            indices = None
            if 0 < self.top_k < z.shape[-1]:
                indices = mx.argpartition(-z, self.top_k - 1, axis=-1)[
                    ..., : self.top_k
                ]
                z = mx.take_along_axis(z, indices, axis=-1)
            p = mx.exp((z - mx.max(z, axis=-1, keepdims=True)) / self.temp)
            if self.min_p:
                p = mx.where(p >= self.min_p, p, 0)
            if self.top_p < 1:
                p = _nucleus(mx, p, self.top_p)
            p = p / mx.sum(p, axis=-1, keepdims=True)
            if indices is not None:
                p = mx.put_along_axis(
                    mx.zeros(logits.shape, mx.float32), indices, p, axis=-1
                )
            return p
        if hasattr(logits, "detach"):
            logits = logits.detach().float().cpu().numpy()
        z = np.asarray(logits, dtype=np.float64)
        p = np.exp((z - z.max()) / self.temp)
        if self.top_k and self.top_k < len(p):
            p[np.argpartition(-p, self.top_k)[self.top_k :]] = 0
        if self.min_p:
            p[p < self.min_p] = 0
        if self.top_p < 1:
            order = np.argsort(-p, kind="stable")
            sorted_p = p[order]
            p[order[np.cumsum(sorted_p) - sorted_p >= self.top_p * p.sum()]] = 0
        return p / p.sum()

    def _key(self, mx):
        return mx.random.key(int(self.rng.bit_generator.random_raw()))

    def sample(self, p):
        if type(p).__module__ == "mlx.core":
            import mlx.core as mx

            return int(mx.random.categorical(mx.log(p), key=self._key(mx)).item())
        return int(self.rng.choice(len(p), p=p))

    def draw(self, logits):
        if self.greedy:
            return int(self._mask(logits).argmax().item())
        return self.sample(self.distribution(logits))

    def verify(self, tokens, proposal, target):
        if len(target) != len(tokens) + 1 or len(proposal) != len(tokens):
            raise ValueError("expected K draft and K+1 target predictions")
        if self.greedy:
            best = self._mask(target).argmax(-1).tolist()
            for j, token in enumerate(tokens):
                if best[j] != token:
                    return j, best[j]
            return len(tokens), best[-1]
        if type(target).__module__ == "mlx.core":
            import mlx.core as mx

            p = self.distribution(target)
            q = (
                mx.stack(proposal)
                if isinstance(proposal, ProposalProbabilities)
                else self.distribution(proposal)
            )
            index = (mx.arange(len(tokens)), mx.array(tokens))
            u = mx.random.uniform(shape=(len(tokens),), key=self._key(mx))
            proposed, wanted = q[index], p[index]
            rejected = (proposed > wanted) & (u * proposed >= wanted)
            keep = int(mx.argmax(mx.concatenate([rejected, mx.array([True])])).item())
            if keep == len(tokens):
                return keep, self.sample(p[-1])
            return keep, self.sample(mx.maximum(p[keep] - q[keep], 0))
        for j, token in enumerate(tokens):
            p = self.distribution(target[j])
            q = self.distribution(proposal[j])
            if self.rng.random() * q[token] >= p[token]:
                residual = np.maximum(p - q, 0)
                return j, int(self.rng.choice(len(p), p=residual / residual.sum()))
        return len(tokens), self.draw(target[-1])


class _StreamingDraftController:
    """Adapt the next block using completed verifications only."""

    def __init__(self, max_steps, *, warm=False):
        self.max_steps = max_steps
        self.steps = max_steps if warm else min(2, max_steps)
        self.hit_ema = self.accept_ema = None

    def update(self, hits, misses, accepted, proposed):
        hit = hits / max(1, hits + misses)
        accept = accepted / proposed
        if self.hit_ema is None:
            self.hit_ema, self.accept_ema = hit, accept
        else:
            self.hit_ema += 0.25 * (hit - self.hit_ema)
            self.accept_ema += 0.25 * (accept - self.accept_ema)
        if self.hit_ema < 0.70 or self.accept_ema < 0.25:
            self.steps = (self.steps + 1) // 2
        elif self.hit_ema >= 0.85 and self.accept_ema >= 0.45:
            self.steps = min(self.max_steps, self.steps + 1)


def stream_tokens(
    model,
    ids,
    *,
    max_tokens,
    chunk_size=CHUNK,
    checkpoint_prefix=None,
    cache_end=None,
    prompt_cache=None,
    image=None,
    steps=VERIFY_K,
    adaptive_draft=True,
    eos_id=EOS,
    variant=None,
    temp=0.0,
    top_k=0,
    top_p=1.0,
    min_p=0.0,
    seed=None,
    capacity=None,
    gone=None,
    blocked_token=None,
    force_token=None,
):
    if len(ids) == 0 or max_tokens < 1 or chunk_size < 1 or not 1 <= steps <= VERIFY_K:
        raise ValueError(
            "expected a nonempty prompt, positive length and 1 to 4 draft steps"
        )
    sampler = Sampler(temp, top_p, top_k, min_p, seed, blocked=blocked_token)
    eos = {eos_id} if isinstance(eos_id, int) else set(eos_id)
    variant = variant or model.drafter
    stats = model.stats = GenerationStats(prompt_tokens=len(ids))
    bank = getattr(model, "bank", None)
    arena = None if getattr(bank, "resident", True) else bank.cache
    controller = None
    if arena is not None:
        stats.memory_preset = bank.preset
        initial = arena.hits, arena.misses, arena.transferred
        if variant and adaptive_draft:
            controller = _StreamingDraftController(steps, warm=arena.hits > 0)

    def record_experts():
        stats.expert_hits = arena.hits - initial[0]
        stats.expert_misses = arena.misses - initial[1]
        stats.expert_read_bytes = arena.transferred - initial[2]

    start = time.perf_counter()
    out = model.prefill_tokens(
        ids,
        capacity or len(ids) + max_tokens,
        chunk_size=chunk_size,
        checkpoint_prefix=checkpoint_prefix if prompt_cache is not None else None,
        prompt_cache=prompt_cache,
        image=image,
        cache_end=cache_end,
        gone=gone,
    )
    check_cancelled(gone)
    hidden = out.hidden[-1:]
    token = force_token if force_token is not None else sampler.draw(out.logits[-1])
    ready = time.perf_counter()
    stats.prefill_seconds = ready - start
    stats.generated = 1
    if arena is not None:
        record_experts()
    yield token
    while stats.generated < max_tokens and token not in eos:
        check_cancelled(gone)
        depth = controller.steps if controller else steps
        n = min(depth, max_tokens - stats.generated - 1) if variant else 0
        if n:
            pos = model.cache.length
            candidates, q = model.draft(
                token, hidden, n, variant=variant, sampler=sampler
            )
        if controller:
            hits, misses = arena.hits, arena.misses
        out = model.verify_tokens([token, *candidates] if n else [token])
        if arena is not None:
            record_experts()
        if n:
            keep, bonus = sampler.verify(candidates, q, out.logits)
            # The GPU can propose past EOS in a single submission. Rewind to
            # the actual end of the delivered prefix, including its stop token.
            keep = next(
                (j + 1 for j, tok in enumerate(candidates[:keep]) if tok in eos), keep
            )
            model.cache.seek(pos + keep + 1)
            hidden = out.hidden[keep : keep + 1]
            stats.proposed += n
            stats.accepted += keep
            stats.blocks += 1
            if controller:
                controller.update(arena.hits - hits, arena.misses - misses, keep, n)
            for token in candidates[:keep]:
                stats.generated += 1
                stats.decode_seconds = time.perf_counter() - ready
                yield token
                if token in eos:
                    return
            token = bonus
        else:
            hidden = out.hidden
            token = sampler.draw(out.logits[-1])
        stats.generated += 1
        stats.decode_seconds = time.perf_counter() - ready
        yield token
