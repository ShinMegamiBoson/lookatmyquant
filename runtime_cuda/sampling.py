"""Categorical sampling shared by Turbo4, Inkling and DeepSeek."""

import torch


def sampling_probs(logits, temperature, top_p, top_k=0):
    """Keep exactly k logits, then take the smallest nucleus reaching top_p."""
    if not 0 <= top_p <= 1 or temperature < 0 or top_k < 0:
        raise ValueError("Expected nonnegative temperature and top_k, top_p in [0,1]")
    scores = logits.float()
    if temperature == 0 or top_p == 0 or top_k == 1:
        return torch.zeros_like(scores).scatter_(-1, scores.argmax(-1, keepdim=True), 1.0)
    indices = None
    if 0 < top_k < scores.shape[-1]:
        scores, indices = scores.topk(top_k, dim=-1, sorted=top_p < 1)
    elif top_p < 1:
        scores, indices = scores.sort(descending=True)
    centered = scores - scores.amax(dim=-1, keepdim=True)
    probs = (centered / max(temperature, torch.finfo(scores.dtype).tiny)).softmax(-1)
    if top_p < 1:
        probs[..., 1:].masked_fill_(probs[..., :-1].cumsum(-1) >= top_p, 0.0)
        probs = probs / probs.sum(-1, keepdim=True)
    if indices is not None:
        return torch.zeros_like(logits, dtype=probs.dtype).scatter_(-1, indices, probs)
    return probs
