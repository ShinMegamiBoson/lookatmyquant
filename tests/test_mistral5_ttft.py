"""Production-width Nano prefill checks and restartable exact-prefix reuse."""

import ast
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import test_mistral5_tools as fixtures

from runtime_mlx.mistral5 import MIXED_RATES, PromptCache
from runtime_mlx.mistral5.cache import expert_window, prefill_window, prompt_spans
from runtime_mlx.mistral5.session import NanoSession

base_pack, text_pack, tiny = fixtures.base_pack, fixtures.text_pack, fixtures.tiny


def test_windows_and_explicit_checkpoint_only():
    ids = [1, 3, 19, 4, 7, 20, 8] * 2600
    assert prefill_window(512) == prefill_window(8192) == 8192
    assert expert_window(512, None) == 8192
    assert expert_window(512, SimpleNamespace(capacity=12_500_000_000)) == 8192
    assert expert_window(512, SimpleNamespace(capacity=9_500_000_000)) == 4096
    for n in range(1, 5):
        assert prefill_window(n) == n
    assert list(prompt_spans(ids, 0, 8192)) == [
        (0, 8192),
        (8192, 16384),
        (16384, len(ids)),
    ]
    assert list(prompt_spans(ids, 100, 8192, checkpoint=5000)) == [
        (100, 5000),
        (5000, 13192),
        (13192, len(ids)),
    ]
    for checkpoint in [None, 0, 100, len(ids), len(ids) + 1]:
        assert list(prompt_spans(ids, 100, 8192, checkpoint=checkpoint)) == list(
            prompt_spans(ids, 100, 8192)
        )


def test_runtime_import_boundaries():
    for folder, banned in [("runtime_cuda", "opgraph"), ("runtime_mlx", "torch")]:
        for path in (Path(__file__).parents[1] / folder / "mistral5").glob("*.py"):
            for node in ast.walk(ast.parse(path.read_bytes())):
                if isinstance(node, ast.ImportFrom):
                    assert (node.module or "").split(".")[0] != banned, path
                if isinstance(node, ast.Import):
                    assert all(a.name.split(".")[0] != banned for a in node.names), path


@pytest.mark.parametrize("device", ["mlx", "cpu"])
@pytest.mark.parametrize("draft", [False, True])
def test_checkpoint_and_session_restart(tiny, device, draft):
    if device == "mlx":
        pytest.importorskip("mlx.core")
    from runtime_mlx.cli import build_parser

    directory = tiny / "prefixes"
    args = build_parser().parse_args(["run", str(tiny)])
    args.device, args.context = device, 2048
    args.prompt_cache_dir, args.prompt_cache_gb = directory, 0.125
    if draft:
        args.drafter = str(tiny / "mtp_rtr2")

    def job(session, user):
        return session.prepare(
            {
                "messages": [
                    {
                        "role": "system",
                        "content": "Use only the available tools. " * 10,
                    },
                    {"role": "user", "content": user},
                ],
                "tools": fixtures.TOOLS,
                "temperature": 0,
                "max_tokens": 1,
            }
        )

    def run(session, request):
        request = request.copy()
        request.pop("tool_names")
        with closing(session.tokens(**request)) as tokens:
            return next(tokens), session.model.stats.cached_tokens

    with closing(NanoSession(tiny, args)) as session:
        assert (
            session.prepare({"messages": [{"role": "user", "content": "Hi"}]})[
                "checkpoint_prefix"
            ]
            is None
        )
        first, new = job(session, "List files"), job(session, "Search files")
        n = first["checkpoint_prefix"]
        assert 256 <= n < len(first["ids"]) and first["ids"][n] == 3
        assert first["ids"][n - 1] == session.tok.special["[/MODEL_SETTINGS]"]
        assert run(session, first)[1] == 0
        assert list(map(len, session.cache.entries)) == [n, len(first["ids"])]
        token, hit = run(session, new)
        assert hit == n
        assert run(session, dict(new, use_cache=False)) == (token, 0)
    files = list(directory.glob("*.safetensors"))
    assert len(files) == 3
    assert sum(p.stat().st_size for p in files) <= args.prompt_cache_gb * (1 << 30)
    with closing(NanoSession(tiny, args)) as session:
        assert run(session, new) == (token, len(new["ids"]))
        assert run(session, job(session, "Something else"))[1] == n
    for path in directory.glob("*.safetensors"):
        path.write_bytes(b"truncated")
    with closing(NanoSession(tiny, args)) as session:
        assert run(session, first)[1] == 0
    PromptCache(directory=directory, max_bytes=1)
    assert not list(directory.glob("nano-*.safetensors"))


def test_embedding_lru_and_close(tiny):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5.model import load_tier

    with load_tier(tiny, cache_bytes=0) as rt:
        ids = [[20, 1, 22, 23, 1, 21]]
        actual = rt.embed(ids)
        raw = np.fromfile(tiny / "embed_bf16/embed.bin", np.uint16)
        expected = mx.array(raw.reshape(-1, rt.config.dim)[ids]).view(mx.bfloat16)
        assert mx.array_equal(actual, expected).item()
        with patch("os.pread", side_effect=AssertionError("hot embedding read")):
            assert mx.array_equal(rt.embed(ids), expected).item()
            assert mx.array_equal(rt.embed([[20]]), expected[:, :1]).item()
        assert list(rt._embeddings)[-1] == 20
        assert len(rt._embeddings) == 5
        # Replace disk reads with deterministic rows to exercise eviction
        # beyond the small fixture's vocabulary.
        rt.config.vocab_size = 5000
        row = bytes(rt.config.dim * 2)
        with patch.object(
            rt, "_read_rows", side_effect=lambda tokens: dict.fromkeys(tokens, row)
        ):
            mx.eval(rt.embed([list(range(4100))]))
        assert len(rt._embeddings) == 4096
        assert list(rt._embeddings)[:2] == [4, 5]
    assert not rt._embeddings and rt.fd is None


def _record(mx, metal, rng, rate):
    data = rng.integers(256, size=metal.expert_bytes(768, 4096, rate), dtype=np.uint8)
    end = metal._matrix_bytes(rate, 4096, 768) // 2
    data.view(np.float16)[end - 4096 : end] = 0.03
    data.view(np.float16)[-768:] = 0.02
    return mx.array(data.view(np.uint32))


@pytest.mark.parametrize("rate", ["mixed", "rtr2", "rtr2p5", "rtr3"])
def test_trellis_both_projections(rate):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5 import metal_kernels as metal

    rng = np.random.default_rng(850)
    rates = MIXED_RATES[-4:] if rate == "mixed" else [rate] * 2
    recs = [_record(mx, metal, rng, r) for r in rates]
    refs = mx.arange(len(rates), dtype=mx.uint32)
    table = mx.linspace(-1, 1, 4096).astype(mx.float16)
    if rate == "mixed":
        blocks = np.cumsum([0] + [r.nbytes // 16 for r in recs[:-1]])
        ids = mx.array([MIXED_RATES.index(r) for r in rates], mx.uint8)
        bank = mx.concatenate(recs), mx.array(blocks, mx.uint32), ids
        table = mx.stack([table * (1 - 0.04 * i) for i in range(len(MIXED_RATES))])
    else:
        bank = mx.stack(recs)
    for hits in (1, 4, 8, 17, 40, 128):
        width = (hits + 7) // 8 * 8
        x = mx.array(rng.normal(size=(len(rates), width, 768)), mx.bfloat16)
        args = x, bank, refs, rate, table, 4096, True, False, False
        ref = metal._expert_tile(*args)[:, :hits].astype(mx.float32)
        actual = metal._expert_tile(x[:, :hits], *args[1:], fused=True).astype(
            mx.float32
        )
        assert actual.shape == ref.shape
        assert mx.max(mx.abs(ref - actual)).item() <= 0.02 * mx.max(mx.abs(ref)).item()
        assert (
            mx.sum(ref * actual) / (mx.linalg.norm(ref) * mx.linalg.norm(actual))
        ).item() > 0.99999


@pytest.mark.parametrize("n", [2560, 8192, 16384])
@pytest.mark.parametrize("fp8", [True, False])
def test_shared_mqa(n, fp8):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5 import metal_kernels as metal

    t, d, h = 9, 256, 16
    rng = np.random.default_rng(30)

    def kv():
        x = mx.array(rng.normal(size=(1, n, d)), mx.bfloat16)
        return metal.pack_fp8(x, 128) if fp8 else x

    k, v = kv(), kv()
    ids = mx.array(
        np.stack([rng.choice(n - t + i + 1, 2048, replace=False) for i in range(t)])[
            None
        ],
        mx.uint32,
    )
    for dtype in (mx.float32, mx.bfloat16):
        q = mx.array(rng.normal(size=(1, t, h, d)), dtype)
        ref = metal._attention_kernel()(
            inputs=[
                q,
                *metal._cache_args(k),
                *metal._cache_args(v),
                metal._fp8_book(),
                ids,
                mx.array([n - t], mx.uint32),
            ],
            template=[
                ("D", d),
                ("H", h),
                ("G", 8),
                ("SPARSE", True),
                ("FP8", fp8),
                ("BLOCK", 128 if fp8 else d),
                ("T", dtype),
            ],
            grid=(t * h * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[q.shape],
            output_dtypes=[dtype],
        )[0]
        y = metal.sparse_mqa(q, k, v, n - t, ids)
        assert mx.allclose(
            y.astype(mx.float32),
            ref.astype(mx.float32),
            atol=1e-5,
            rtol=0 if dtype == mx.float32 else 0.008,
        ).item()


@pytest.mark.parametrize("n", [2560, 8192, 16384])
def test_key_tiled_index(n):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5 import metal_kernels as metal

    t, h, d = 57, 4, 128
    mx.random.seed(19)
    q = metal.fp8_round(mx.random.normal((1, t, h, d)).astype(mx.bfloat16), d)
    k = metal.pack_fp8(mx.random.normal((1, n + 32, d)), d)
    w = mx.random.normal((1, t, h))
    scores = metal._index_kernel()(
        inputs=[q, *k, metal._fp8_book(), w, mx.array([n - t], mx.uint32)],
        template=[("H", h), ("D", d), ("FP8", True)],
        grid=(32 * n, t, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, t, n)],
        output_dtypes=[mx.float32],
    )[0]
    winners = mx.argpartition(-scores, kth=2048, axis=-1)[..., :2048]
    got = metal.index_topk(q, k, w, n - t, 2048)
    assert mx.array_equal(mx.sort(got), mx.sort(winners)).item()


def test_wide_lm6_matches_micro_chunks():
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5 import metal_kernels as metal

    rng = np.random.default_rng(50)
    n, rows = 3072, 1536
    p = {
        "shape": (rows, n),
        "seed": 751,
        "rate": "lm6",
        "codes": mx.array(rng.integers(256, size=(rows, n * 3 // 4), dtype=np.uint8)),
        "scales": mx.full((rows,), 0.03, mx.float16),
    }
    book = mx.linspace(-2, 2, 64).astype(mx.float16)
    x = mx.array(rng.normal(size=(1, 2048, n)), mx.bfloat16)
    old = mx.concatenate(
        [metal.dense(x[:, s : s + 512], p, book) for s in range(0, 2048, 512)], 1
    )
    result = metal.dense(x, p, book)
    assert mx.array_equal(result, old).item()


def test_wide_mixer_preserves_recurrent_boundaries(tiny):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5 import ModelState, load_tier
    from runtime_mlx.mistral5 import metal_kernels as metal

    with load_tier(tiny) as rt:
        x = rt.embed([list(range(256)) * 4])
        layer = rt.target
        for fn, kernel, name in [
            (layer._gdp, "delta_product", "layers.0.attention."),
            (layer._dsa, "sparse_mqa", "layers.1.attention."),
        ]:

            def apply(value, state):
                output = fn(value, name, state)
                return output[0] if isinstance(output, tuple) else output

            wide, serial = ModelState(), ModelState()
            with patch.object(metal, kernel, wraps=getattr(metal, kernel)) as calls:
                result = apply(x, wide)
                assert [c.args[0].shape[1] for c in calls.call_args_list] == [512, 512]
            first = apply(x[:, :512], serial)
            serial.position = 512
            second = apply(x[:, 512:], serial)
            assert mx.array_equal(result, mx.concatenate([first, second], 1)).item()
            assert wide.cache.keys() == serial.cache.keys()
            for key in wide.cache:
                assert mx.array_equal(wide.cache[key], serial.cache[key]).item()


def test_full_query_workspace():
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5 import metal_kernels as metal

    n, t = 131072, 512
    q = mx.ones((1, t, 4, 128), mx.bfloat16)
    w = mx.ones((1, t, 4))
    k = mx.zeros((1, n, 128), mx.uint8), mx.ones((1, n, 1))
    data = mx.zeros((1, n, 256), mx.uint8), mx.ones((1, n, 2))
    queries = mx.ones((1, t, 16, 256), mx.bfloat16)
    mx.eval(q, w, k, data, queries)
    mx.synchronize()
    before = mx.get_active_memory()
    mx.reset_peak_memory()
    ids = metal.index_topk(q, k, w, n - t, 2048)
    output = metal.sparse_mqa(queries, data, data, n - t, ids)
    mx.eval(output)
    assert mx.get_peak_memory() - before <= 40 << 20
    assert mx.max(mx.abs(output)).item() == 0
