"""Prefill must preserve serial recurrence, routing, and turn boundaries."""

from contextlib import closing
from unittest.mock import patch

import numpy as np
import pytest
import test_mistral5_mixed as fixtures

from runtime_mlx.mistral5 import MIXED_RATES, PromptCache

text_pack, tiny, mixed = fixtures.text_pack, fixtures.tiny, fixtures.mixed

LENGTHS = (1, 4, 16, 64, 512)


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    torch = pytest.importorskip("torch")
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("backend", ["torch", "mlx"])
@pytest.mark.parametrize("t", [1, 15, 16, 32, 37, 64, 128, 512])
@pytest.mark.parametrize("floor", [None, -0.017])
def test_delta_chunks(backend, t, floor):
    import torch

    from runtime_cuda.mistral5 import arch

    rng = torch.Generator().manual_seed(305 + t)
    # Include the production head count. Flattened Metal index arithmetic
    # with non-power-of-two strides can differ from small synthetic shapes.
    b, h, d, v = (1, 24, 128, 64) if t == 512 else (2, 3, 32, 16)
    dtype = torch.float32 if t == 37 else torch.bfloat16

    def rand(*shape):
        return torch.randn(*shape, generator=rng)

    g = -rand(b, t, h).abs() * 0.08
    if floor is not None:
        g.clamp_min_(floor)
    elif t >= 16:
        # Real gates reach -47,000. The next, much milder decay still
        # applies to updates made after this reset.
        g[:, 2, 0] = -47000
    args = [
        rand(b, t, h, d).to(dtype),
        rand(b, t, h, 3, d).to(dtype),
        rand(b, t, h, 3, v).to(dtype),
        g,
        rand(b, t, h, 3).sigmoid(),
    ]
    initial = rand(b, h, d, v)
    ref = arch.delta_product(*args, initial)
    if backend == "mlx":
        mx = pytest.importorskip("mlx.core")
        from runtime_mlx.mistral5.metal_kernels import delta_product

        def convert(a):
            return mx.array(a.float().numpy()).astype(
                mx.bfloat16 if a.dtype == torch.bfloat16 else mx.float32
            )

        def array(a):
            return np.asarray(a.astype(mx.float32))
    else:
        from runtime_cuda.mistral5.kernels import cuda_delta as delta_product

        def convert(a):
            return a.to("cuda" if torch.cuda.is_available() else "cpu", copy=True)

        def array(a):
            return a.float().cpu().numpy()

    inputs = [convert(x) for x in args]
    full = delta_product(*inputs, convert(initial))
    for actual, expected in zip(full, ref, strict=True):
        assert np.abs(array(actual) - expected.float().numpy()).max() < 2e-3
    if t > 1:
        k = min(29, t // 2)
        left, state = delta_product(*(x[:, :k] for x in inputs), convert(initial))
        right, final = delta_product(*(x[:, k:] for x in inputs), state)
        together = np.concatenate([array(left), array(right)], 1)
        assert np.abs(together - array(full[0])).max() < 2e-3
        assert np.abs(array(final) - array(full[1])).max() < 2e-3


def _serial_check(mx, x, project, *, relative):
    # Evaluate each row through the actual single-token dispatch, including
    # rotation, clamped-ReLU and activation quantization where applicable.
    rows = [project(x[:, j : j + 1], slice(j, j + 1)) for j in range(x.shape[1])]
    ref = mx.concatenate(rows, 1).astype(mx.float32)
    mx.eval(ref)
    for t in LENGTHS:
        out = project(x[:, :t], slice(t)).astype(mx.float32)
        error = out - ref[:, :t]
        assert mx.isfinite(out).all().item()
        if t <= 4:
            assert mx.abs(error).max().item() == 0
        else:
            rms = mx.sqrt(mx.mean(mx.square(error)) / mx.mean(mx.square(ref[:, :t])))
            assert rms.item() < relative
            assert mx.max(mx.abs(error)).item() < 0.02 * mx.max(mx.abs(ref)).item()


@pytest.mark.parametrize("rate", ["lm6", "lm8"])
@pytest.mark.parametrize("n", [128, 768])
def test_dense(rate, n):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5 import metal_kernels as metal

    rng = np.random.default_rng(99)
    rows = 96
    p = {
        "shape": (rows, n),
        "seed": 751,
        "rate": rate,
        "codes": mx.array(
            rng.integers(256, size=(rows, metal._row_bytes(rate, n)), dtype=np.uint8)
        ),
        "scales": mx.array(rng.uniform(0.005, 0.04, size=rows), mx.float16),
    }
    table = mx.linspace(-2, 2, 1 << int(rate[2:])).astype(mx.float16)
    x = mx.array(rng.normal(size=(1, 512, n)), mx.bfloat16)
    _serial_check(mx, x, lambda z, _: metal.dense(z, p, table), relative=0.007)


def test_affine(mixed):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5.model import load_tier

    with load_tier(mixed) as runtime:
        layer = runtime.target
        name = fixtures.Q4.removesuffix(".weight")
        n = layer.packed[fixtures.Q4]["shape"][1]
        x = mx.array(np.random.default_rng(4).normal(size=(1, 512, n)), mx.bfloat16)
        _serial_check(mx, x, lambda z, _: layer.linear(z, name), relative=0.008)


@pytest.mark.parametrize("mixed_rate", [False, True])
def test_experts(mixed, mixed_rate):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5 import metal_kernels as metal
    from runtime_mlx.mistral5.model import load_tier

    with load_tier(mixed) as model:
        layer = model.target
        bank = layer.bank.slabs[1]
        rng = np.random.default_rng(49)
        x = mx.array(rng.normal(size=(1, 512, fixtures.DIM)), mx.bfloat16)
        ids = mx.array(rng.integers(len(fixtures.IDS), size=(1, 512, 4)), mx.uint32)
        if mixed_rate:

            def project(z, sl):
                return metal.mixed_moe(z, bank, ids[:, sl], layer.books, fixtures.INTER)
        else:
            e = 2
            rate = MIXED_RATES[fixtures.IDS[e]]
            offset = layer.bank.file_offsets[1][e] // 4
            size = metal.expert_bytes(fixtures.DIM, fixtures.INTER, rate) // 4
            records = mx.stack([bank[0][offset : offset + size]] * len(fixtures.IDS))

            def project(z, sl):
                return metal.moe(
                    z, records, ids[:, sl], rate, layer.tables[rate], fixtures.INTER
                )

        _serial_check(mx, x, project, relative=0.005)
        # A cold tail and a highly popular expert must each occur in just
        # one tile, including route positions larger than one byte.
        with patch.object(metal, "_expert_tile", wraps=metal._expert_tile) as tile:
            mx.eval(project(x, slice(None)))
            assert sum(call.args[0].shape[0] for call in tile.call_args_list) == len(
                fixtures.IDS
            )


@pytest.mark.parametrize("position", [0, 177])
@pytest.mark.parametrize("fp8", [True, False])
def test_causal_attention(position, fp8):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5 import metal_kernels as metal

    rng = np.random.default_rng(5)
    q = mx.array(rng.normal(size=(2, 32, 4, 256)), mx.float32)

    def kv():
        a = mx.array(rng.normal(size=(2, position + 80, 256)), mx.float32)
        return metal.pack_fp8(a, 128) if fp8 else a

    k, v = kv(), kv()
    expected = metal.sparse_mqa(
        q, k, v, position, cursor=mx.array([position], mx.uint32)
    )
    got = metal.sparse_mqa(q, k, v, position)
    assert mx.abs(expected - got).max().item() < 1e-3


@pytest.mark.parametrize("n", [2500, 4096])
def test_index(n):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5 import metal_kernels as metal

    t, h, d, top = 17, 4, 128, 2048
    rng = np.random.default_rng(n)
    q = metal.fp8_round(mx.array(rng.normal(size=(1, t, h, d)), mx.bfloat16), d)
    keys = metal.pack_fp8(mx.array(rng.normal(size=(1, n + 128, d))), d)
    w = mx.array(rng.normal(size=(1, t, h)), mx.float32)
    scores = metal._index_kernel()(
        inputs=[q, *keys, metal._fp8_book(), w, mx.array([n - t], mx.uint32)],
        template=[("D", d), ("H", h), ("FP8", True)],
        grid=(32 * n, t, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, t, n)],
        output_dtypes=[mx.float32],
    )[0]
    expected = mx.argsort(-scores, axis=-1)[..., :top]
    got = metal.index_topk(q, keys, w, n - t, top)
    assert mx.array_equal(mx.sort(got), mx.sort(expected)).item()
    ties = metal.index_topk(q, keys, mx.zeros_like(w), n - t, top)
    assert mx.all(ties == mx.arange(top)).item()


FIRST = [25 + j % 29 for j in range(600)] + [4]
NEXT = FIRST + [77, 52, 53, 66, 89, 10, 81, 4]


@pytest.mark.parametrize("preset", ["24gb_mac", "16gb", "12gb"])
def test_mlx_window(mixed, preset):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5.model import load_tier

    with load_tier(mixed) as model:
        ref = model.prefill(NEXT, last_only=True)[0]
        # An explicit checkpoint reproduces the same reduction boundaries
        # as an incremental continuation, including the short final tile.
        split = model.prefill_prompt(
            NEXT, prompt_cache=PromptCache(), checkpoint_prefix=len(FIRST)
        )[0]
        mx.eval(ref, split)
    cache = PromptCache()
    with load_tier(mixed, preset=preset) as model:
        arena = model.cache
        model.prefill_prompt(FIRST, prompt_cache=cache)
        assert arena.reads == len(fixtures.IDS)
        hot = dict(arena.offsets)
        last, state, _, hit = model.prefill_prompt(NEXT, prompt_cache=cache)
        assert state.position == len(NEXT) and hit == len(FIRST)
        assert mx.array_equal(last, split).item()
        assert all(arena.offsets.get(k) == v for k, v in hot.items())
        assert arena.used <= arena.capacity
        cold = model.prefill_prompt(NEXT)[0]
        assert mx.array_equal(model.logits(cold), ref).item()
        assert mx.argmax(model.logits(last)).item() == mx.argmax(ref).item()
        assert model.prefill_prompt(NEXT, prompt_cache=cache)[3] == len(NEXT)
    assert model.target is model.cache is None and not arena.jobs


@pytest.mark.parametrize("preset", ["24gb", "16gb"])
def test_torch_window(mixed, preset):
    import torch

    from runtime_cuda.mistral5.cuda_graph import FastDecodeEngine
    from runtime_cuda.mistral5.model import load_tier

    device = "cuda" if torch.cuda.is_available() else "cpu"
    with closing(load_tier(mixed, device=device)) as model:
        ref = FastDecodeEngine(model.model, 640).start([NEXT])
    cache = PromptCache()
    with closing(load_tier(mixed, device=device, preset=preset)) as model:
        engine = FastDecodeEngine(model.model, 640)
        lru = model.model.cache
        hot = list(lru.hot)
        cold_bytes = sum(record.nbytes for record in lru.cold.values())
        model.prefill_prompt(FIRST, engine, prompt_cache=cache)
        assert lru.transferred == cold_bytes
        h, hit = model.prefill_prompt(NEXT, engine, prompt_cache=cache)
        assert hit == len(FIRST) and engine.state.position == len(NEXT)
        assert list(lru.hot) == hot and lru.used <= lru.capacity
        assert torch.equal(model.model.logits(h)[:, 0], ref)
        assert torch.equal(model.prefill_prompt(NEXT, engine)[0], h)
        assert engine.check_replay([8]) == 0
    assert not lru.hot and not lru.cold and lru.used == 0


def test_prefill_io_split_preserves_singleton_reductions():
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5 import metal_kernels as metal

    rng = np.random.default_rng(822)
    dim, inter = 768, 4096
    blocks, records, tables = [], [], []
    offset = 0
    for rate in MIXED_RATES:
        size = metal.expert_bytes(dim, inter, rate)
        raw = rng.integers(256, size=size, dtype=np.uint8)
        mid = metal._matrix_bytes(rate, inter, dim) // 2
        raw.view(np.float16)[mid - inter : mid] = 0.03
        raw.view(np.float16)[-dim:] = 0.03
        blocks.append(offset // 16)
        records.append(mx.array(raw.view(np.uint32)))
        tables.append(mx.linspace(-1, 1, 4096).astype(mx.float16))
        offset += size
    bank = (
        mx.concatenate(records),
        mx.array(blocks, mx.uint32),
        mx.arange(len(records), dtype=mx.uint8),
    )
    books = mx.stack(tables)
    # Include one cold expert and an expert whose routes cross index 255.
    x = mx.array(rng.normal(size=(1, 128, dim)), mx.bfloat16)
    routes = rng.integers(1, len(records), size=(1, 128, 4))
    routes[0, 0, 0] = 0
    ids = mx.array(routes, mx.uint32)
    expected = metal.mixed_moe(x, bank, ids, books, inter)

    def singleton(experts, counts):
        assert counts[0] == 1
        for j in range(len(experts)):
            yield np.array([j]), bank, experts[j : j + 1]

    actual = metal._prefill(x, None, ids, "mixed", books, inter, True, load=singleton)
    assert mx.array_equal(actual, expected).item()


def test_index_workspace_at_128k():
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5 import metal_kernels as metal

    n, t, h, d = 131072, 32, 4, 128
    keys = mx.zeros((1, n, d), mx.uint8), mx.ones((1, n, 1), mx.float32)
    q = mx.ones((1, t, h, d), mx.bfloat16)
    w = mx.ones((1, t, h), mx.float32)
    mx.eval(keys, q, w)
    mx.synchronize()
    mx.reset_peak_memory()
    before = mx.get_active_memory()
    winners = metal.index_topk(q, keys, w, n - t, 2048)
    mx.eval(winners)
    assert mx.get_peak_memory() - before <= 32 << 20
    assert mx.all(winners == mx.arange(2048)).item()


@pytest.mark.parametrize("backend", ["mlx", "torch"])
def test_zero_cache_uniform_window(tiny, backend):
    # An explicit micro-chunk size bounds the mixer, while the expert layer
    # spans all chunks in the turn and transfers the three active records once.
    prompt = FIRST[:103]
    if backend == "mlx":
        mx = pytest.importorskip("mlx.core")
        from runtime_mlx.mistral5.model import load_tier

        with load_tier(tiny) as model:
            expected = model.prefill(prompt, chunk_size=16, last_only=True)[0]
        with load_tier(tiny, cache_gb=0) as model:
            actual = model.prefill(prompt, chunk_size=16, last_only=True)[0]
            assert mx.array_equal(actual, expected).item()
            assert model.cache.reads == 3 and not model.cache.hot
    else:
        import torch

        from runtime_cuda.mistral5.packed_runtime import M5PackedRuntime

        with M5PackedRuntime(tiny, device="cpu") as model:
            expected = model.prefill(prompt, chunk_size=16, last_only=True)[0]
        with M5PackedRuntime(tiny, device="cpu", cache_bytes=0) as model:
            actual = model.prefill(prompt, chunk_size=16, last_only=True)[0]
            assert torch.equal(actual, expected)
            assert model.cache.misses == 3 and not model.cache.hot
