"""Exact MLX verification, including the 128-channel Metal program on Apple Silicon."""

import random

import mlx.core as mx
import pytest

from .strategies.tree_gdn_dfs_q35 import (
    build_light_first_dfs_plan,
    commit_gdn_tree_path_mlx,
    verify_gdn_tree_bfs_ref_mlx,
    verify_gdn_tree_dfs_mlx,
)

# Target-scored width-12 beam with uneven branches.
BEAM = [
    -1,
    0,
    0,
    0,
    0,
    1,
    2,
    3,
    4,
    1,
    1,
    1,
    4,
    3,
    2,
    2,
    2,
    5,
    6,
    8,
    7,
    10,
    5,
    9,
    9,
    5,
    12,
    7,
    11,
    17,
    17,
    17,
    19,
    20,
    18,
    18,
    20,
    22,
    17,
    21,
    18,
    31,
    29,
    29,
    30,
    29,
    30,
    32,
    30,
    30,
    29,
    37,
    39,
    41,
    47,
    42,
    44,
    42,
    45,
    43,
    43,
    41,
    46,
    45,
]


def random_beam(n, seed):
    rng = random.Random(seed)
    parents, frontier = [-1], [0]
    while len(parents) < n:
        width = min(len(frontier) * 4, 12, n - len(parents))
        candidates = rng.sample(frontier * 4, width)
        frontier = list(range(len(parents), len(parents) + width))
        parents.extend(candidates)
    return parents


TREES = [
    [-1],
    [-1, 0, 0],
    [-1, 2, 0, 1],
    list(range(-1, 31)),
    [-1] + [0] * 63,
    [(i - 1) // 2 for i in range(64)],
    BEAM[:32],
    BEAM,
    random_beam(32, 3),
    random_beam(64, 15),
    random_beam(91, 77),
]


def test_topology_and_bound():
    assert build_light_first_dfs_plan(BEAM).peak_snapshots == 3
    assert build_light_first_dfs_plan(TREES[5]).peak_snapshots == 6
    assert build_light_first_dfs_plan([-1, 0, 0]).peak_snapshots == 2
    assert build_light_first_dfs_plan(range(-1, 3999)).peak_snapshots == 1
    for parents in TREES + [random_beam(64, seed) for seed in range(20)]:
        plan = build_light_first_dfs_plan(parents)
        assert plan.peak_snapshots <= len(parents).bit_length()
        stack, current, peak, seen = [], -1, 1, set()
        for op, node in plan.ops:
            if op == "STEP_NODE":
                assert current == parents[node] and node not in seen
                seen.add(node)
                current = node
            elif op == "PUSH_SNAP":
                assert node == current
                stack.append(node)
                peak = max(peak, len(stack) + 1)
            else:
                assert op == "POP_SNAP"
                current = stack.pop()
                assert current == node
        assert not stack and len(seen) == len(parents) and peak == plan.peak_snapshots
        for kids in plan.children:
            sizes = [plan.subtree_sizes[i] for i in kids]
            assert sizes == sorted(sizes)


@pytest.mark.parametrize("parents", [[], [0], [-1, -1], [-1, 1], [-1, 2, 1], [-1, 2], [-1, 0.1]])
def test_invalid_tree(parents):
    with pytest.raises(ValueError):
        build_light_first_dfs_plan(parents)


def path_to(parents, node):
    path = []
    while node != -1:
        path.append(node)
        node = parents[node]
    return path[::-1]


def inputs(n, dtype, d=7, e=6):
    mx.random.seed(971)
    q, k = mx.random.normal((2, n, 2, d))
    v = mx.random.normal((n, 4, e))
    alpha, beta = mx.random.uniform(shape=(2, n, 4))
    state = mx.random.normal((4, d, e)).astype(dtype)
    return q / d, k / d**0.5, v, alpha, beta, state


def serial(args, path):
    q, k, v, alpha, beta, state = args
    results = []
    for node in path:
        qi, ki = [mx.repeat(t[node], 2, axis=0)[:, :, None] for t in (q, k)]
        prev = state.astype(mx.float32) * alpha[node, :, None, None]
        delta = (v[node] - mx.sum(ki * prev, axis=1)) * beta[node, :, None]
        s = prev + ki * delta[:, None, :]
        results.append(mx.sum(s * qi, axis=1))
        state = s.astype(state.dtype)
    return mx.stack(results), state


def equal(a, b):
    return a.dtype == b.dtype and mx.array_equal(a, b).item()


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16])
@pytest.mark.parametrize("parents", TREES)
def test_exact_replay(dtype, parents):
    args = inputs(len(parents), dtype)
    plan = build_light_first_dfs_plan(parents)
    actual, stats = verify_gdn_tree_dfs_mlx(*args, plan, return_peak_stats=True)
    ref = verify_gdn_tree_bfs_ref_mlx(*args, parents)
    assert equal(actual, ref)
    assert stats["peak_snapshots"] == plan.peak_snapshots
    assert stats["dfs_bytes"] == args[-1].nbytes * plan.peak_snapshots
    path = path_to(parents, len(parents) - 1)
    outputs, final = serial(args, path)
    assert equal(actual[mx.array(path)], outputs)
    assert equal(commit_gdn_tree_path_mlx(*args, parents, path), final)
    assert equal(commit_gdn_tree_path_mlx(*args, parents, []), args[-1])


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16])
@pytest.mark.parametrize("n", [8, 16, 32, 64])
def test_metal_scan_against_individual_steps(dtype, n):
    args = inputs(n, dtype, d=128, e=128)
    parents = BEAM[:n]
    outputs = verify_gdn_tree_dfs_mlx(*args, parents)
    assert equal(outputs, verify_gdn_tree_bfs_ref_mlx(*args, parents))
    path = path_to(parents, n - 1)
    state = args[-1]
    for node in path:
        token = [x[node : node + 1] for x in args[:-1]]
        state = commit_gdn_tree_path_mlx(*token, state, [-1], [0])
        mx.eval(state)
    assert equal(state, commit_gdn_tree_path_mlx(*args, parents, path))
    # Cross-check the fused math against an independent, unfused FP32 recurrence.
    if dtype == mx.float32:
        ref, expected = serial(args, path)
        assert mx.max(mx.abs(outputs[mx.array(path)] - ref)).item() < 1e-6
        assert mx.max(mx.abs(state - expected)).item() < 1e-6


def test_fp8_guard_and_invalid_inputs():
    args = inputs(3, mx.float32)
    parents = [-1, 0, 0]
    with pytest.raises(ValueError, match="allow_fp8"):
        verify_gdn_tree_dfs_mlx(*args, parents, state_dtype="float8_e4m3fn")
    with pytest.warns(RuntimeWarning, match="FP8"):
        out = verify_gdn_tree_dfs_mlx(*args, parents, state_dtype=mx.uint8, allow_fp8=True)
    assert mx.all(mx.isfinite(out)).item()
    with pytest.raises(ValueError, match="FP8"):
        verify_gdn_tree_dfs_mlx(*args[:-1], mx.to_fp8(args[-1]), parents)
    with pytest.raises(ValueError):
        verify_gdn_tree_dfs_mlx(*args, parents, state_dtype=mx.int16)
    for path in ([1], [0, 1, 2], [0, 4]):
        with pytest.raises(ValueError, match="path"):
            commit_gdn_tree_path_mlx(*args, parents, path)
    with pytest.raises(ValueError):
        verify_gdn_tree_dfs_mlx(*args, [-1, 0])
    assert equal(
        verify_gdn_tree_dfs_mlx(*args, parents, state_dtype=mx.float16),
        verify_gdn_tree_bfs_ref_mlx(*args[:-1], args[-1].astype(mx.float16), parents),
    )


@pytest.mark.parametrize("d", [7, 128])
def test_native_qwen_cache_layout(d):
    args = inputs(16, mx.float16, d=d)
    native = (*args[:-1], args[-1].swapaxes(1, 2)[None])
    parents = BEAM[:16]
    path = path_to(parents, 14)
    reference, stats = verify_gdn_tree_bfs_ref_mlx(*args, parents, return_peak_stats=True)
    assert stats["peak_snapshots"] == 16
    assert equal(verify_gdn_tree_dfs_mlx(*native, parents), reference)
    state = commit_gdn_tree_path_mlx(*native, parents, path)
    assert equal(state[0].swapaxes(1, 2), commit_gdn_tree_path_mlx(*args, parents, path))


@pytest.mark.parametrize("d", [7, 128])
def test_branch_convolution_and_commit(d):
    args = inputs(len(BEAM), mx.float32, d=d)
    channels = 4 * d + 4 * 6
    x = mx.random.normal((len(BEAM), channels))
    weights = mx.random.normal((channels, 4))
    history = mx.random.normal((1, 3, channels))
    kwargs = {"conv_x": x, "conv_w": weights, "conv_state_init": history}
    out = verify_gdn_tree_dfs_mlx(*args, BEAM, **kwargs)
    assert equal(out, verify_gdn_tree_bfs_ref_mlx(*args, BEAM, **kwargs))
    path = path_to(BEAM, 60)
    final, tail = commit_gdn_tree_path_mlx(*args, BEAM, path, **kwargs)
    assert equal(tail[0], x[mx.array(path[-3:])])
    state = args[-1]
    for i in path:
        token = [a[i : i + 1] for a in args[:-1]]
        kw = {"conv_x": x[i : i + 1], "conv_w": weights, "conv_state_init": history}
        one = verify_gdn_tree_dfs_mlx(*token, state, [-1], **kw)
        assert equal(one[0], out[i])
        state, history = commit_gdn_tree_path_mlx(*token, state, [-1], [0], **kw)
    assert equal(final, state) and equal(tail, history)
