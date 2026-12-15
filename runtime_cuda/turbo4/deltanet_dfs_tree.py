"""Light-first Gated DeltaNet verification on PyTorch and CUDA.

Inputs are projected operands. Supply normalized, scaled queries, normalized
keys, a multiplicative decay alpha (exp of log decay), and a write gate beta.
Each read happens in float32 before rounding the state for the next token.
Verification and commit leave the caller's live state untouched.

The plan lives in the dependency-free part of the sibling MLX strategy so
that both runtimes use exactly the same ordering without importing MLX here.
"""

from __future__ import annotations

import torch

from runtime_mlx.strategies.tree_gdn_dfs_q35 import (
    POP_SNAP,
    PUSH_SNAP,
    STEP_NODE,
    TreeTraversalPlan as TreeTraversalPlan,
    build_light_first_dfs_plan,
    peak_stats as _peak_stats,
    validate_shapes as _validate_shapes,
    warn_fp8 as _warn_fp8,
)

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _step_kernel(
        Q,
        K,
        V,
        A,
        B,
        State,
        Out,
        G: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        E: tl.constexpr,
        TILE: tl.constexpr,
    ):
        # One program owns its value columns from load through store. No
        # temporary full-size FP32 state, including for a half-precision pool.
        head = tl.program_id(0)
        kh = (head // H) * G + (head % H) // (H // G)
        dk = tl.arange(0, D)
        dv = tl.program_id(1) * TILE + tl.arange(0, TILE)
        addr = (head * D + dk[:, None]) * E + dv[None, :]
        q = tl.load(Q + kh * D + dk).to(tl.float32)
        k = tl.load(K + kh * D + dk).to(tl.float32)
        v = tl.load(V + head * E + dv, dv < E, 0.0).to(tl.float32)
        state = tl.load(State + addr, dv[None, :] < E, 0.0).to(tl.float32)
        state = state * tl.load(A + head).to(tl.float32)
        update = (v - tl.sum(state * k[:, None], 0)) * tl.load(B + head).to(tl.float32)
        state = state + k[:, None] * update[None, :]
        tl.store(Out + head * E + dv, tl.sum(state * q[:, None], 0), dv < E)
        tl.store(State + addr, state, dv[None, :] < E)


def _precision(state_init, state_dtype, allow_fp8):
    dtype = state_init.dtype if state_dtype is None else state_dtype
    fp8 = isinstance(dtype, torch.dtype) and str(dtype).startswith("torch.float8_")
    if fp8 or str(state_init.dtype).startswith("torch.float8_"):
        _warn_fp8(allow_fp8)
    if not fp8 and dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("state_dtype must be float32, float16 or bfloat16")
    return dtype


def _step(q, k, v, alpha, beta, state, out):
    """Update an owned slot in place. The same step serves the two traversals and commit."""
    g, d = k.shape[-2:]
    h, e = v.shape[-2:]
    if state.is_cuda and triton is not None and d <= 256 and d & (d - 1) == 0 and state.element_size() >= 2:
        tile = 32
        _step_kernel[(v.numel() // e, triton.cdiv(e, tile))](
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            alpha.contiguous(),
            beta.contiguous(),
            state,
            out,
            g,
            h,
            d,
            e,
            tile,
            enable_fp_fusion=False,
        )
        return
    if g != h:
        q = q.repeat_interleave(h // g, dim=-2)
        k = k.repeat_interleave(h // g, dim=-2)
    k = k.float().unsqueeze(-1)
    s = state.float()
    s.mul_(alpha.float()[..., None, None])
    error = (v.float() - (s * k).sum(-2)) * beta.float().unsqueeze(-1)
    s.add_(k * error.unsqueeze(-2))
    out.copy_((s * q.float().unsqueeze(-1)).sum(-2))
    if state.dtype != torch.float32:
        if state.element_size() == 1:
            limit = torch.finfo(state.dtype).max
            s.clamp_(-limit, limit)
        state.copy_(s)


@torch.no_grad()
def _execute(
    q,
    k,
    v,
    alpha,
    beta,
    state_init,
    parents,
    *,
    mode,
    accepted_nodes=None,
    conv_step_fn=None,
    conv_state_init=None,
    state_dtype=None,
    allow_fp8=False,
    return_peak_stats=False,
):
    plan = build_light_first_dfs_plan(parents)
    dtype = _precision(state_init, state_dtype, allow_fp8)
    layered = state_init.ndim == 4
    if layered:
        if q.ndim != 4:
            raise ValueError("expected [L,N,H,K] queries for [L,H,K,V] state")
        q, k, v, alpha, beta = (x.transpose(0, 1) for x in (q, k, v, alpha, beta))
        if q.is_cuda:
            # Materialize node-major inputs once, outside the launch loop.
            q, k, v, alpha, beta = (x.contiguous() for x in (q, k, v, alpha, beta))
    _validate_shapes(plan, q, k, v, alpha, beta, state_init)
    if any(t.device != state_init.device for t in (q, k, v, alpha, beta)):
        raise ValueError("all tensors must share a device")
    if conv_state_init is not None and (conv_step_fn is None or conv_state_init.device != state_init.device):
        raise ValueError("conv_state_init requires a conv_step_fn and the same device as state_init")

    if mode == "commit":
        path = plan.accepted_path(accepted_nodes)
        ops = ((STEP_NODE, i) for i in path)
        slots = 1
    elif mode == "bfs":
        ops = ((STEP_NODE, i) for i in plan.bfs_order)
        slots = len(plan.parents)
    else:
        ops = plan.ops
        slots = plan.peak_snapshots

    pool = torch.empty((slots, *state_init.shape), device=state_init.device, dtype=dtype)
    pool[0].copy_(state_init)
    conv = None
    if conv_state_init is not None:
        conv = conv_state_init.new_empty((slots, *conv_state_init.shape))
        conv[0].copy_(conv_state_init)
    outputs = v.new_empty(v.shape[1:] if mode == "commit" else v.shape)
    top = 0
    for op, node in ops:
        if op == POP_SNAP:
            top -= 1
            continue
        if op == PUSH_SNAP or (mode == "bfs" and node):
            src, top = (top, top + 1) if op == PUSH_SNAP else (plan.parents[node], node)
            pool[top].copy_(pool[src])
            if conv is not None:
                conv[top].copy_(conv[src])
            if op == PUSH_SNAP:
                continue
        qi, ki, vi = q[node], k[node], v[node]
        if conv_step_fn is not None:
            current = None if conv is None else conv[top]
            qi, ki, vi, new_conv = conv_step_fn(node, current, qi, ki, vi)
            if conv is not None:
                current.copy_(new_conv)
            elif new_conv is not None:
                raise ValueError("provide conv_state_init for a stateful convolution")
            if (qi.shape, ki.shape, vi.shape) != (q.shape[1:], k.shape[1:], v.shape[1:]):
                raise ValueError("conv_step_fn changed operand shapes")
        out = outputs if mode == "commit" else outputs[node]
        _step(qi, ki, vi, alpha[node], beta[node], pool[top], out)

    if mode == "commit":
        return pool[0] if conv is None else (pool[0], conv[0])
    if layered:
        outputs = outputs.transpose(0, 1)
    if return_peak_stats:
        per_slot = pool[0].nbytes + (0 if conv is None else conv[0].nbytes)
        return outputs, _peak_stats(plan, per_slot, bfs=mode == "bfs")
    return outputs


def verify_gdn_tree_dfs(
    q,
    k,
    v,
    alpha,
    beta,
    state_init,
    parents,
    *,
    conv_step_fn=None,
    state_dtype=None,
    allow_fp8=False,
    return_peak_stats=False,
    conv_state_init=None,
):
    """Return [N,H,V] in node order or (outputs, storage statistics).

    parents can be a sequence or a prebuilt plan. State is [H,K,V]. Optional
    conv_step_fn(node, history, q, k, v) returns (q, k, v, new_history). The
    supplied history belongs to that branch, so in-place updates are safe.
    """
    return _execute(
        q,
        k,
        v,
        alpha,
        beta,
        state_init,
        parents,
        mode="dfs",
        conv_step_fn=conv_step_fn,
        conv_state_init=conv_state_init,
        state_dtype=state_dtype,
        allow_fp8=allow_fp8,
        return_peak_stats=return_peak_stats,
    )


def verify_gdn_tree_bfs_reference(q, k, v, alpha, beta, state_init, parents, **kwargs):
    """Full-copy oracle. Each child starts from its parent's saved post-token state."""
    return _execute(q, k, v, alpha, beta, state_init, parents, mode="bfs", **kwargs)


def commit_gdn_tree_path(q, k, v, alpha, beta, state_init, parents, accepted_nodes, **kwargs):
    """Replay just the accepted prefix and return the new state (and convolution history if used)."""
    return _execute(
        q, k, v, alpha, beta, state_init, parents, mode="commit", accepted_nodes=accepted_nodes, **kwargs
    )


def verify_multilayer_gdn_tree_dfs(q, k, v, alpha, beta, state_init, parents, *, return_peak_stats=True, **kwargs):
    """Verify [L,N,H,K/V] operands in one traversal and return (outputs, stats).

    Each slot includes all L recurrent matrices and any convolution history.
    bytes_saved counts only the difference in allocated snapshot storage,
    excluding the input, readouts, allocator rounding and transient arithmetic.
    """
    if state_init.ndim != 4 or q.ndim != 4:
        raise ValueError("expected [L,H,K,V] state and [L,N,H,K] queries")
    return verify_gdn_tree_dfs(
        q, k, v, alpha, beta, state_init, parents, return_peak_stats=return_peak_stats, **kwargs
    )
