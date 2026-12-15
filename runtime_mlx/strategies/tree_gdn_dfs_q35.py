"""Light-first verification of speculative Gated DeltaNet trees.

The execution plan is pure Python and shared by the MLX and PyTorch backends.
A slot includes the working state. Each outstanding light edge needs one more
slot. The last (largest) child takes over its parent's slot.
"""

from __future__ import annotations

import operator
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

PUSH_SNAP = "PUSH_SNAP"
STEP_NODE = "STEP_NODE"
POP_SNAP = "POP_SNAP"


@dataclass(frozen=True)
class TreeTraversalPlan:
    parents: tuple[int, ...]
    subtree_sizes: tuple[int, ...]
    children: tuple[tuple[int, ...], ...]
    bfs_order: tuple[int, ...]
    ops: tuple[tuple[str, int], ...]
    peak_snapshots: int

    def accepted_path(self, nodes: Sequence[int]) -> tuple[int, ...]:
        """Accept only a contiguous, root-inclusive prefix. Empty means reject all."""
        path = _indices(nodes)
        previous = -1
        for node in path:
            if not 0 <= node < len(self.parents) or self.parents[node] != previous:
                raise ValueError("accepted_nodes must follow a path starting at the root")
            previous = node
        return path


def _indices(values):
    try:
        return tuple(operator.index(i) for i in values)
    except TypeError as exc:
        raise ValueError("node indices must be integers") from exc


def build_light_first_dfs_plan(parents: Sequence[int]) -> TreeTraversalPlan:
    """Schedule an arbitrary rooted tree without recursion or a topological numbering requirement.

    On a light edge the subtree size at least halves, so the stack including
    working storage needs at most floor(log2(N)) + 1 slots. A 64-node beam can
    need three slots, while a complete binary tree of that size needs six.
    """
    if isinstance(parents, TreeTraversalPlan):
        return parents
    parents = _indices(parents)
    n = len(parents)
    if not n or parents[0] != -1:
        raise ValueError("expected root parents[0] == -1")
    children = [[] for _ in parents]
    for node, p in enumerate(parents[1:], 1):
        if not 0 <= p < n:
            raise ValueError("expected exactly one root and in-range parents")
        children[p].append(node)
    order = [0]
    for node in order:
        order.extend(children[node])
    if len(order) != n:
        raise ValueError("cycle in parent array")
    sizes = [1] * n
    for node in reversed(order[1:]):
        sizes[parents[node]] += sizes[node]
    for kids in children:
        kids.sort(key=sizes.__getitem__)

    # Emit a push/pop pair around each light subtree. Siblings reuse the
    # same slot. Never clone the parent to visit its final child.
    ops = []
    pending = [(STEP_NODE, 0)]
    depth = peak = 1
    while pending:
        op, node = pending.pop()
        ops.append((op, node))
        if op == PUSH_SNAP:
            depth += 1
            peak = max(peak, depth)
        elif op == POP_SNAP:
            depth -= 1
        elif kids := children[node]:
            pending.append((STEP_NODE, kids[-1]))
            for child in reversed(kids[:-1]):
                pending.extend(((POP_SNAP, node), (STEP_NODE, child), (PUSH_SNAP, node)))
    return TreeTraversalPlan(parents, tuple(sizes), tuple(map(tuple, children)), tuple(order), tuple(ops), peak)


def peak_stats(plan, bytes_per_slot, *, bfs=False):
    naive = len(plan.parents) * bytes_per_slot
    dfs = plan.peak_snapshots * bytes_per_slot
    return {
        "peak_snapshots": len(plan.parents) if bfs else plan.peak_snapshots,
        "naive_snapshots": len(plan.parents),
        "bytes_per_snapshot": bytes_per_slot,
        "dfs_bytes": dfs,
        "bfs_bytes": naive,
        "bytes_saved": 0 if bfs else naive - dfs,
    }


def warn_fp8(allow_fp8):
    message = "FP8 recurrent state can reduce reasoning accuracy. Prefer float32 or float16."
    if not allow_fp8:
        raise ValueError(message + " Explicit opt-in requires allow_fp8=True.")
    warnings.warn(message, RuntimeWarning, stacklevel=3)


def validate_shapes(plan, q, k, v, alpha, beta, state):
    """Node-major arrays. Optional leading layer axis within a node, grouped query/key heads."""
    n = len(plan.parents)
    if q.ndim not in (3, 4) or q.shape[0] != n or q.shape != k.shape:
        raise ValueError("expected matching query and key arrays for every node")
    if v.shape[:-2] != q.shape[:-2] or v.ndim != q.ndim or min(*q.shape, *v.shape) <= 0:
        raise ValueError("value shape does not match the tree")
    if v.shape[-2] % q.shape[-2]:
        raise ValueError("value head count must be a multiple of key head count")
    if alpha.shape != v.shape[:-1] or beta.shape != alpha.shape:
        raise ValueError("expected one alpha and beta per node and value head")
    if state.shape != (*v.shape[1:-1], k.shape[-1], v.shape[-1]):
        raise ValueError("expected state_init ending in [heads, key_dim, value_dim]")


@lru_cache(maxsize=1)
def _metal_scan():
    import mlx.core as mx

    # As in block_q35, one SIMD group owns a value row. Traverse the entire
    # program in registers. Casting back to T at *each* token reproduces a
    # serial half-precision cache, even on a long sequence of heavy edges.
    return mx.fast.metal_kernel(
        name="lamq_gdn_light_first_128",
        input_names=["q", "k", "v", "alpha", "beta", "initial", "program"],
        output_names=["y", "final_state"],
        source=r"""
            const uint lane = thread_position_in_threadgroup.x;
            const uint dv = thread_position_in_grid.y, h = thread_position_in_grid.z;
            const uint hk = h / (H / G);
            T slots[DEPTH][4];
            for (int j = 0; j < 4; ++j)
                slots[0][j] = initial[(h * 128 + 4 * lane + j) * V + dv];
            int top = 0;
            for (int pc = 0; pc < program_shape[0]; ++pc) {
                const int t = program[pc];
                if (t == -1) {
                    for (int j = 0; j < 4; ++j) slots[top+1][j] = slots[top][j];
                    ++top;
                    continue;
                }
                if (t == -2) { --top; continue; }
                const uint ki = (t * G + hk) * 128 + 4 * lane;
                const uint hi = t * H + h, vi = hi * V + dv;
                float row[4], pred = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    row[j] = float(slots[top][j]) * float(alpha[hi]);
                    pred += row[j] * float(k[ki+j]);
                }
                const float change = (float(v[vi]) - simd_sum(pred)) * float(beta[hi]);
                float o = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    row[j] += float(k[ki+j]) * change;
                    o += row[j] * float(q[ki+j]);
                    slots[top][j] = T(row[j]);
                }
                o = simd_sum(o);
                if (lane == 0) y[vi] = o;
            }
            if (COMMIT)
                for (int j = 0; j < 4; ++j)
                    final_state[(h * 128 + 4 * lane + j) * V + dv] = slots[0][j];
        """,
    )


def _run_metal(operands, state, program, depth, commit):

    q, _, v, _, _ = operands
    _, heads, width = v.shape
    return _metal_scan()(
        inputs=[*operands, state, program],
        template=[
            ("T", state.dtype),
            ("G", q.shape[1]),
            ("H", heads),
            ("V", width),
            ("DEPTH", depth),
            ("COMMIT", commit),
        ],
        grid=(32, width, heads),
        threadgroup=(32, 1, 1),
        output_shapes=[v.shape, state.shape if commit else (1,)],
        output_dtypes=[v.dtype, state.dtype],
    )


def _convolve(q, k, v, parents, conv_x, conv_w, history):
    """Gather only the ancestors in the convolution window (oldest tap first)."""
    import mlx.core as mx

    n, groups, d = q.shape
    channels = 2 * groups * d + v.shape[1] * v.shape[2]
    if conv_x.shape != (n, channels) or conv_w.ndim != 2 or conv_w.shape[0] != channels:
        raise ValueError("expected conv_x [N,C] and conv_w [C,W] for concatenated Q,K,V")
    kept = conv_w.shape[1] - 1
    if kept < 0:
        raise ValueError("convolution must have at least one tap")
    if history is None:
        history = mx.zeros((kept, channels), conv_x.dtype)
    if history.shape not in ((kept, channels), (1, kept, channels)):
        raise ValueError("expected convolution history [W-1,C] or [1,W-1,C]")
    source = mx.concatenate([history.reshape(kept, channels), conv_x])
    indices = []
    for node in range(n):
        row = [node + kept]
        for _ in range(kept):
            node = parents[node] if node >= 0 else node - 1
            row.append(node + kept)
        indices.append(row[::-1])
    windows = source[mx.array(indices, mx.int32)]
    pre = (windows.astype(mx.float32) * conv_w.T.astype(mx.float32)).sum(axis=1)
    pre = pre * mx.sigmoid(pre)
    q, k, v = mx.split(pre, [groups * d, 2 * groups * d], axis=-1)

    def norm(x):
        x = x.reshape(n, groups, d)
        return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6)

    return norm(q) / d, norm(k) * (d**-0.5), v, source[-kept:].reshape(history.shape) if kept else history


def _store(x, dtype):
    import mlx.core as mx

    return mx.to_fp8(x) if dtype == mx.uint8 else x.astype(dtype)


def _step(operands, state):
    import mlx.core as mx

    q, k, v, a, beta = (t.astype(mx.float32) for t in operands)
    if k.shape[0] != v.shape[0]:
        repeats = v.shape[0] // k.shape[0]
        q, k = (mx.repeat(x, repeats, axis=0) for x in (q, k))
    s = mx.from_fp8(state, mx.float32) if state.dtype == mx.uint8 else state.astype(mx.float32)
    s = s * a[:, None, None]
    error = (v - (s * k[:, :, None]).sum(axis=1)) * beta[:, None]
    s = s + k[:, :, None] * error[:, None, :]
    out = (s * q[:, :, None]).sum(axis=1).astype(operands[2].dtype)
    return out, _store(s, state.dtype)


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
    conv_x=None,
    conv_w=None,
    conv_state_init=None,
    state_dtype=None,
    allow_fp8=False,
    return_peak_stats=False,
):
    import mlx.core as mx

    plan = build_light_first_dfs_plan(parents)
    if q.ndim != 3:
        raise ValueError("expected [N,H,K] queries")
    # block_q35 stores the value dimension before the key dimension.
    native = state_init.ndim == 4 and state_init.shape[0] == 1
    if native:
        state_init = state_init[0].swapaxes(1, 2)

    def committed(state, history):
        if native:
            state = state.swapaxes(1, 2)[None]
        return state if history is None else (state, history)

    validate_shapes(plan, q, k, v, alpha, beta, state_init)
    dtype = state_init.dtype if state_dtype is None else state_dtype
    fp8 = dtype in (mx.uint8, "float8_e4m3fn", "e4m3", "fp8")
    if fp8 or state_init.dtype == mx.uint8:
        warn_fp8(allow_fp8)
    if fp8:
        dtype = mx.uint8
    elif dtype not in (mx.float32, mx.float16, mx.bfloat16):
        raise ValueError("state_dtype must be float32, float16 or bfloat16")
    if state_init.dtype == mx.uint8:
        state = mx.from_fp8(state_init, dtype) if dtype != mx.uint8 else state_init
    else:
        state = _store(state_init, dtype)
    if (conv_x is None) != (conv_w is None) or (conv_x is None and conv_state_init is not None):
        raise ValueError("provide both conv_x and conv_w to convolve Q,K,V")

    if mode == "commit":
        path = plan.accepted_path(accepted_nodes)
        if not path:
            if conv_x is not None and conv_state_init is None:
                conv_state_init = mx.zeros((conv_w.shape[1] - 1, conv_x.shape[1]), conv_x.dtype)
            return committed(state, conv_state_init)
        indices = mx.array(path, mx.int32)
        q, k, v, alpha, beta = (x[indices] for x in (q, k, v, alpha, beta))
        if conv_x is not None:
            conv_x = conv_x[indices]
        plan = build_light_first_dfs_plan(range(-1, len(path) - 1))

    history = None
    if conv_x is not None:
        shape = v.shape
        q, k, v, history = _convolve(q, k, v, plan.parents, conv_x, conv_w, conv_state_init)
        v = v.reshape(shape)
    operands = q, k, v, alpha, beta
    metal = q.shape[-1] == 128 and dtype != mx.uint8 and mx.default_device() == mx.gpu and mx.metal.is_available()
    if metal and mode != "bfs":
        program = mx.array(
            [node if op == STEP_NODE else -1 if op == PUSH_SNAP else -2 for op, node in plan.ops], mx.int32
        )
        outputs, state = _run_metal(operands, state, program, plan.peak_snapshots, mode == "commit")
    else:
        # Immutable MLX arrays let all light siblings share a saved parent.
        # Materialize each step to keep the lazy output graph from retaining
        # an entire chain of old states.
        results = [None] * len(plan.parents)
        snapshots = []
        ops = ((STEP_NODE, i) for i in plan.bfs_order) if mode == "bfs" else plan.ops
        if mode == "bfs":
            snapshots = [None] * len(plan.parents)
        single = mx.array([0], mx.int32) if metal else None
        for op, node in ops:
            if op == PUSH_SNAP:
                snapshots.append(state)
            elif op == POP_SNAP:
                state = snapshots.pop()
            else:
                if mode == "bfs" and node:
                    state = snapshots[plan.parents[node]]
                if metal:
                    out, state = _run_metal([x[node : node + 1] for x in operands], state, single, 1, True)
                    out = out[0]
                else:
                    out, state = _step([x[node] for x in operands], state)
                mx.eval(out, state)
                results[node] = out
                if mode == "bfs":
                    snapshots[node] = state
        outputs = mx.stack(results)
    if mode == "commit":
        return committed(state, history)
    if return_peak_stats:
        return outputs, peak_stats(plan, state_init.size * dtype.size, bfs=mode == "bfs")
    return outputs


def verify_gdn_tree_dfs_mlx(
    q,
    k,
    v,
    alpha,
    beta,
    state_init,
    parents,
    *,
    conv_x=None,
    conv_w=None,
    conv_state_init=None,
    state_dtype=None,
    allow_fp8=False,
    return_peak_stats=False,
):
    """Return [N,H,V] readouts in node order, optionally with peak storage statistics.

    State is [H,K,V] or the native Qwen cache [1,H,V,K]. Commit preserves
    its layout. Use pre-normalized, scaled Q/K and multiplicative decay
    alpha. If conv_x [N,C] and conv_w [C,W] are given, their concatenated
    projections replace Q/K/V after causal convolution, SiLU and Qwen scaling.
    MLX stores opt-in E4M3 codes as uint8.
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
        conv_x=conv_x,
        conv_w=conv_w,
        conv_state_init=conv_state_init,
        state_dtype=state_dtype,
        allow_fp8=allow_fp8,
        return_peak_stats=return_peak_stats,
    )


def verify_gdn_tree_bfs_ref_mlx(q, k, v, alpha, beta, state_init, parents, **kwargs):
    """Full snapshot oracle with one independent step per node."""
    return _execute(q, k, v, alpha, beta, state_init, parents, mode="bfs", **kwargs)


def commit_gdn_tree_path_mlx(q, k, v, alpha, beta, state_init, parents, accepted_nodes, **kwargs):
    """Replay the accepted root-to-node prefix. Return new state and optional convolution history."""
    return _execute(
        q, k, v, alpha, beta, state_init, parents, mode="commit", accepted_nodes=accepted_nodes, **kwargs
    )
