"""Categorical sampling and speculative verification on the target device."""

import torch


def draw(logits, sample, generator):
    if not sample:
        return logits.argmax(-1, keepdim=True)
    return torch.multinomial(logits.float().softmax(-1), 1, generator=generator)


def verify(draft, proposal, target, *, sample=False, generator=None):
    """Return the accepted prefix length and one target-distributed correction."""
    if (
        draft.shape[0] != 1
        or target.shape[1] != draft.shape[1] + 1
        or proposal.shape[1] != draft.shape[1]
    ):
        raise ValueError("expected K drafts and K+1 target predictions")
    if not sample:
        # One batched argmax and one host check for the whole greedy block.
        best = target.argmax(-1)
        matches = (best[:, :-1] == draft)[0].tolist()
        keep = matches.index(False) if False in matches else len(matches)
        return keep, best[:, keep : keep + 1]

    for j in range(draft.size(1)):
        token = draft[:, j : j + 1]
        p = target[:, j].float().softmax(-1)
        q = proposal[:, j].float().softmax(-1)
        u = torch.rand((1, 1), device=p.device, generator=generator)
        if (u * q.gather(1, token) >= p.gather(1, token)).item():
            residual = (p - q).clamp_min(0)
            return j, torch.multinomial(residual, 1, generator=generator)
    return draft.size(1), draw(target[:, -1], sample, generator)
