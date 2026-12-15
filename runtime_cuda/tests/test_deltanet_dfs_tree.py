"""Snapshot accounting and independent serial GDN checks, on CPU and CUDA when available."""

import random

import pytest
import torch

from ..turbo4.deltanet_dfs_tree import (
    build_light_first_dfs_plan,
    commit_gdn_tree_path,
    verify_gdn_tree_bfs_reference,
    verify_gdn_tree_dfs,
    verify_multilayer_gdn_tree_dfs,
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


def inputs(n, dtype, device="cpu", *, d=8, e=5, groups=2):
    gen = torch.Generator().manual_seed(971)
    q, k = torch.nn.functional.normalize(torch.randn(2, n, groups, d, generator=gen), dim=-1)
    v = torch.randn(n, 4, e, generator=gen)
    alpha, beta = torch.rand(2, n, 4, generator=gen)
    initial = torch.randn(4, d, e, generator=gen).to(dtype)
    return tuple(x.to(device) for x in (q / d**0.5, k, v, alpha, beta, initial))


def serial(args, path):
    q, k, v, alpha, beta, state = args
    repeat = v.shape[1] // k.shape[1]
    result = []
    for node in path:
        qi, ki = [t[node].repeat_interleave(repeat, dim=0).unsqueeze(-1) for t in (q, k)]
        prev = state.float() * alpha[node, :, None, None]
        delta = (v[node].float() - (prev * ki).sum(1)) * beta[node, :, None]
        s = prev + ki * delta[:, None, :]
        result.append((s * qi).sum(1).to(v.dtype))
        state = s.to(state.dtype)
    return torch.stack(result), state


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("parents", TREES)
def test_exact_replay(parents, dtype, device):
    args = inputs(len(parents), dtype, device)
    initial = args[-1].clone()
    plan = build_light_first_dfs_plan(parents)
    actual, stats = verify_gdn_tree_dfs(*args, plan, return_peak_stats=True)
    ref = verify_gdn_tree_bfs_reference(*args, parents)
    assert torch.equal(actual, ref)
    assert stats["peak_snapshots"] == plan.peak_snapshots
    assert stats["dfs_bytes"] == initial.nbytes * plan.peak_snapshots
    for node in {len(parents) // 2, len(parents) - 1}:
        path = path_to(parents, node)
        outputs, final = serial(args, path)
        committed = commit_gdn_tree_path(*args, plan, path)
        if device == "cpu":
            assert torch.equal(actual[path], outputs) and torch.equal(committed, final)
        else:
            chain = [x[path] for x in args[:-1]]
            chain_parents = list(range(-1, len(path) - 1))
            expected = commit_gdn_tree_path(*chain, initial, chain_parents, range(len(path)))
            assert torch.equal(committed, expected)
    assert torch.equal(commit_gdn_tree_path(*args, plan, []), initial)
    assert torch.equal(args[-1], initial)


def test_precision_and_path_errors():
    args = inputs(3, torch.float32)
    parents = [-1, 0, 0]
    for path in ([2], [0, 1, 2], [0, 0], [0, 3], [-1]):
        with pytest.raises(ValueError):
            commit_gdn_tree_path(*args, parents, path)
    for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        with pytest.raises(ValueError, match="allow_fp8"):
            verify_gdn_tree_dfs(*args, parents, state_dtype=dtype)
        with pytest.raises(ValueError, match="FP8"):
            verify_gdn_tree_dfs(*args[:-1], args[-1].to(dtype), parents)
        with pytest.warns(RuntimeWarning, match="FP8"):
            out = verify_gdn_tree_dfs(*args, parents, state_dtype=dtype, allow_fp8=True)
        assert torch.isfinite(out).all()
    with pytest.raises(ValueError):
        verify_gdn_tree_dfs(*args, parents, state_dtype=torch.int8, allow_fp8=True)
    with pytest.raises(ValueError):
        verify_gdn_tree_dfs(*args, [-1])
    half = verify_gdn_tree_dfs(*args, parents, state_dtype=torch.float16)
    assert torch.equal(half, verify_gdn_tree_bfs_reference(*args[:-1], args[-1].half(), parents))
    bf = commit_gdn_tree_path(*args, parents, [0], state_dtype=torch.bfloat16)
    assert bf.dtype == torch.bfloat16


@pytest.mark.parametrize("layers", [24, 30])
def test_multilayer(layers):
    args = [x.unsqueeze(0).repeat(layers, *([1] * x.ndim)) for x in inputs(64, torch.float16)]
    args[2].add_(torch.arange(layers)[:, None, None, None] / 8)
    out, stats = verify_multilayer_gdn_tree_dfs(*args, BEAM)
    assert stats["bytes_saved"] == (64 - 3) * args[-1].nbytes
    assert stats["bfs_bytes"] == 64 * args[-1].nbytes
    oracle, bfs_stats = verify_gdn_tree_bfs_reference(*args, BEAM, return_peak_stats=True)
    assert bfs_stats["peak_snapshots"] == 64 and torch.equal(oracle, out)
    path = path_to(BEAM, 50)
    committed = commit_gdn_tree_path(*args, BEAM, path)
    for layer in (0, layers - 1):
        ref = verify_gdn_tree_bfs_reference(*(x[layer] for x in args), BEAM)
        assert torch.equal(out[layer], ref)
        assert torch.equal(committed[layer], serial([x[layer] for x in args], path)[1])


def test_recorded_qwen_shape_storage():
    # Exercise all indexing and allocations on the original 24-layer shapes
    # without reserving the gigabytes of backing memory on this test host.
    with torch.device("meta"):
        q = torch.empty(24, 64, 16, 128)
        v = torch.empty(24, 64, 32, 128)
        gate = torch.empty(24, 64, 32)
        state = torch.empty(24, 32, 128, 128)
        outputs, stats = verify_multilayer_gdn_tree_dfs(q, q, v, gate, gate, state, BEAM)
        assert outputs.shape == v.shape
    assert stats["dfs_bytes"] == 144 * 1024**2
    assert stats["bfs_bytes"] == 3072 * 1024**2
    assert stats["bytes_saved"] == 2928 * 1024**2


def test_branch_local_convolution_and_commit():
    args = inputs(64, torch.float32)
    history = torch.zeros_like(args[2][0])

    def conv(node, past, q, k, v):
        mixed = v + 0.5 * past
        past.copy_(v)
        return q, k, mixed, past

    kwargs = {"conv_step_fn": conv, "conv_state_init": history}
    out, stats = verify_gdn_tree_dfs(*args, BEAM, return_peak_stats=True, **kwargs)
    assert stats["bytes_per_snapshot"] == args[-1].nbytes + history.nbytes
    assert torch.equal(out, verify_gdn_tree_bfs_reference(*args, BEAM, **kwargs))
    path = path_to(BEAM, 60)
    final, tail = commit_gdn_tree_path(*args, BEAM, path, **kwargs)
    v = args[2].clone()
    v[path[1:]] += args[2][path[:-1]] * 0.5
    outputs, expected = serial((*args[:2], v, *args[3:]), path)
    assert torch.equal(final, expected) and torch.equal(out[path], outputs)
    assert torch.equal(tail, args[2][60]) and not torch.count_nonzero(history)
