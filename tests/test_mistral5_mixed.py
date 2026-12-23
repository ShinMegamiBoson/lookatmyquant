"""Mixed Nano checkpoint, exact affine storage and both packed execution paths."""

import ast
import hashlib
import json
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import test_mistral5_runtime as fixtures

from runtime_mlx.mistral5 import MIXED_FORMAT, MIXED_RATES, VARIANTS
from runtime_mlx.mistral5.bundle import is_nano, resolve_nano

text_pack, tiny = fixtures.text_pack, fixtures.tiny
DIM, INTER = 128, 256
IDS = [6, 0, 2, 4, 1, 5, 3]
Q4 = "layers.1.shared_experts.w2.weight"


@pytest.fixture
def mixed(tiny):
    import torch
    from safetensors.torch import load_file, save_file

    from runtime_cuda.mistral5 import codecs

    rng = torch.Generator().manual_seed(717)
    params = fixtures._params()
    params["dsa"]["topk"] = 128
    params["moe"].update(
        num_experts=len(IDS),
        num_experts_per_tok=4,
        expert_latent_dim=DIM,
        expert_hidden_dim=INTER,
    )
    (tiny / "params.json").write_text(json.dumps(params))

    def weights(path, prefix):
        data = {k: v.clone() for k, v in load_file(path).items()}
        for key, shape in (
            ("gate.weight", (len(IDS), 32)),
            ("router_biases", (len(IDS),)),
            ("routed_expert_down_proj.weight", (DIM, 32)),
            ("routed_expert_up_proj.weight", (32, DIM)),
        ):
            data[prefix + key] = (torch.randn(*shape, generator=rng) * 0.08).to(
                data[prefix + key].dtype
            )
        data[prefix + "routed_expert_norm.weight"] = torch.ones(
            DIM, dtype=torch.bfloat16
        )
        return data

    def record(rate):
        raw = torch.randint(
            256,
            (1, codecs.expert_bytes(DIM, INTER, rate)),
            generator=rng,
            dtype=torch.uint8,
        )
        _, a, _, b = codecs.batch_parts(raw, DIM, INTER, rate)
        for scales in (a, b):
            scales.fill_(121 if rate == "mxfp4" else 0.05)
        return raw.numpy().tobytes()

    for variant, rate in zip(VARIANTS, ("rtr2", "mxfp4"), strict=True):
        root = tiny / variant
        path = root / "dense.safetensors"
        save_file(weights(path, "mtp_layers.0."), path)
        (root / "experts.bin").write_bytes(b"".join(record(rate) for _ in IDS))
        meta = json.loads((root / "manifest.json").read_bytes())
        meta["dense"].update(fixtures._fingerprint(path))
        meta["experts"].update(fixtures._fingerprint(root / "experts.bin"))
        (root / "manifest.json").write_text(json.dumps(meta))

    tables = {
        r: torch.linspace(-1, 1 + j / 16, 4096).half()
        for j, r in enumerate(MIXED_RATES)
    }
    tables["lm6"] = torch.linspace(-1, 1, 64).half()
    torch.save(tables, tiny / "codebooks.pt")
    path = tiny / "spine.safetensors"
    data = weights(path, "layers.1.")
    lm6 = "layers.0.attention.wo.weight"
    matrices = {
        Q4: {
            "rate": "q4_g64",
            "shape": list(data.pop(Q4).shape),
            "group_size": 64,
            "bits": 4,
        },
        lm6: {"rate": "lm6", "shape": list(data.pop(lm6).shape), "seed": 0},
    }
    data[Q4 + ".codes"] = torch.randint(
        256, (32, 32), generator=rng, dtype=torch.uint8
    ).view(torch.int32)
    data[Q4 + ".scales"] = torch.full((32, 1), -0.02, dtype=torch.bfloat16)
    data[Q4 + ".biases"] = torch.full((32, 1), 0.14, dtype=torch.bfloat16)
    data[lm6 + ".codes"] = torch.randint(
        256, (32, 48), generator=rng, dtype=torch.uint8
    )
    data[lm6 + ".scales"] = torch.full((32,), 0.1, dtype=torch.float16)
    save_file(data, path)

    records = [record(MIXED_RATES[r]) for r in IDS]
    offsets = np.cumsum([0, *map(len, records)]).tolist()
    (tiny / "experts_layer_01.bin").write_bytes(b"".join(records))
    size = offsets.pop()
    meta = json.loads((tiny / "manifest.json").read_bytes())
    files = {name: fixtures._fingerprint(tiny / name) for name in meta["files"]}
    meta.update(
        format=MIXED_FORMAT,
        tier="tier3",
        files=files,
        spine={"matrices": matrices},
        layers={"1": {"expert_rate_ids": IDS, "expert_offsets": offsets}},
        expert_rate_table=list(MIXED_RATES),
        expert_record_bytes={
            r: codecs.expert_bytes(DIM, INTER, r) for r in MIXED_RATES
        },
        expert_alignment=16,
        expert_offset_unit="bytes",
        expert_offset_dtype="uint32",
        expert_rate_id_dtype="uint8",
        expert_index_bytes=5 * len(IDS),
        expert_bytes=size,
        expert_budget_bytes=size,
        resident_bytes=size
        + 5 * len(IDS)
        + files["codebooks.pt"]["bytes"]
        + files["spine.safetensors"]["bytes"],
        presets={
            k: {"expert_cache_bytes": v}
            for k, v in (
                ("all", size),
                ("24gb_mac", 12_500_000_000),
                ("24gb", size // 2),
                ("16gb", size // 3),
                ("12gb", size // 6),
            )
        },
    )
    while True:
        payload = json.dumps(meta).encode()
        total = len(payload) + sum(f["bytes"] for f in files.values())
        if meta["disk_bytes"] == total:
            break
        meta["disk_bytes"] = total
    (tiny / "manifest.json").write_bytes(payload)
    return tiny


def test_affine_builder_bytes_and_matmul(mixed):
    mx = pytest.importorskip("mlx.core")
    import torch

    from runtime_cuda.mistral5.codecs import decode_dense_matrix
    from runtime_mlx.mistral5.model import load_tier

    # The builder's probe includes all-zero rows, constants and rounding ties.
    # Digests are from pareto_v2.verify_affine("cpu"), independent of MLX.
    rng = np.random.default_rng(258)
    w = torch.from_numpy(
        (rng.normal(size=(512, 3072)) * 0.021).astype("float32")
    ).bfloat16()
    w[0].zero_()
    w[1].fill_(0.375)
    w[2].copy_(torch.arange(3072) % 64)
    w[3:6].neg_()
    w[6:8].mul_(1e-6)
    weight = mx.array(w.view(torch.uint16).numpy()).view(mx.bfloat16)
    q, s, b = mx.quantize(weight, group_size=64, bits=4)
    decoded = mx.dequantize(q, s, b, group_size=64, bits=4)
    assert [
        hashlib.sha256(np.asarray(v.view(mx.uint8)).tobytes()).hexdigest()
        for v in (q, s, b, decoded)
    ] == [
        "774a1c4177a99a08c77e472bc7e72db821e0281178f063e93dcc767b58500d54",
        "bbccce56df7065db696d6dae2176743929cddefadc61320d62c0444dbdee17ab",
        "4675d417ed98283ab9c3b4ecde1ac7d73cfa4101052284c26d6785e4b704e150",
        "f100606e1d77ec0de2cb4edb805b6f457b0ff0e6bc6dadd4d4108d5d57d59e82",
    ]
    p = {
        "rate": "q4_g64",
        "codes": torch.from_numpy(np.array(q)).view(torch.int32),
        "scales": torch.from_numpy(np.array(s.view(mx.uint16))).view(torch.bfloat16),
        "biases": torch.from_numpy(np.array(b.view(mx.uint16))).view(torch.bfloat16),
    }
    assert (
        decode_dense_matrix(p, dtype=torch.bfloat16).view(torch.uint8).numpy().tobytes()
        == np.asarray(decoded.view(mx.uint8)).tobytes()
    )
    with load_tier(mixed) as model:
        p = model.target.packed[Q4]
        assert (
            p["codes"].dtype == mx.uint32 and Q4 + ".biases" not in model.target.weights
        )
        weight = mx.dequantize(
            p["codes"], p["scales"], p["biases"], group_size=64, bits=4
        )
        project = mx.compile(
            lambda x: model.target.linear(x, Q4.removesuffix(".weight"))
        )
        for rows in (1, 4, 19):
            x = mx.array(rng.normal(size=(1, rows, 64)), mx.bfloat16)
            np.testing.assert_allclose(
                np.array(project(x).astype(mx.float32)),
                np.array((x @ weight.T).astype(mx.float32)),
                atol=0.016,
                rtol=0.01,
            )


@pytest.mark.parametrize(
    "options",
    [
        {"preset": "24gb_mac"},
        {"preset": "24gb"},
        {"preset": "16gb"},
        {"preset": "12gb"},
        {"cache_gb": 0.000014},
        {"cache_gb": 0.0},
    ],
)
def test_mixed_streaming(mixed, options, monkeypatch):
    # This test inspects the MLX graph cache, including the resident reference.
    monkeypatch.setenv("LAMQ_DISABLE_NATIVE_M4", "1")
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5.model import load_tier

    def run(model):
        prompt = list(range(10, 51))
        pre, state = model.prefill(prompt, chunk_size=17)
        single, state = model.decode([53], state)
        h, work = model._verify([54, 55, 56, 57], state)
        verified = model.logits(h)
        mx.eval(verified, work.cache)
        assert model.target.graphs.keys() == {False, True}
        return [np.array(v) for v in (pre, single, verified)]

    with load_tier(mixed) as resident:
        expected = run(resident)
    with load_tier(mixed, **options) as streamed:
        arena = streamed.cache
        slab = arena.slab
        actual = run(streamed)
        assert slab is arena.slab and arena.used <= arena.capacity
        assert arena.used == sum(t.nbytes for t in arena.hot.values())
        if options.get("preset") == "24gb_mac":
            assert arena.capacity == 12_500_000_000 and arena.reads == len(IDS)
        else:
            assert arena.reads > len(IDS)
    for got, ref in zip(actual, expected, strict=True):
        assert np.isfinite(got).all() and np.any(got)
        np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("variant", VARIANTS)
def test_mixed_drafting_and_all_hits(mixed, variant, monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5 import model

    prompt = [1, 7, 17]
    with model.load_tier(mixed) as baseline:
        ref = list(baseline.generate(prompt, 10))
    call = Mock(wraps=model.fcntl.fcntl)
    monkeypatch.setattr(model.fcntl, "fcntl", call)
    with model.load_tier(mixed, preset="24gb_mac", mtp=mixed / variant) as runtime:
        if sys.platform == "darwin":
            uncached = {
                fd
                for (fd, flag, value), _ in call.call_args_list
                if flag == model.fcntl.F_NOCACHE and value == 1
            }
            assert runtime.fd not in uncached
            assert set(runtime.target.bank.fds.values()) <= uncached
        assert list(runtime.generate(prompt, 10)) == ref and runtime.stats.blocks
        _, state = runtime.prefill(prompt)
        bank = runtime.target.bank
        bank.prefetch(1, mx.arange(len(IDS), dtype=mx.uint32))
        runtime.cache.join()
        fence = Mock(side_effect=AssertionError("barrier on a cache hit"))
        monkeypatch.setattr(mx, "async_eval", fence)
        monkeypatch.setattr(runtime.cache.pool, "submit", fence)
        monkeypatch.setattr(runtime.cache, "join", fence)
        runtime.decode([5], state)
        mx.eval(runtime._verify([6, 7, 8, 9], state)[0])
        fence.assert_not_called()


def test_mixed_cuda_runtime(mixed):
    import torch

    from runtime_cuda.mistral5.cuda_graph import FastDecodeEngine
    from runtime_cuda.mistral5.pack_layers import verify_tier
    from runtime_cuda.mistral5.packed_runtime import M5PackedRuntime

    assert verify_tier(mixed)["format"] == MIXED_FORMAT
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        expected = None
        for options in (
            {},
            {"preset": "24gb"},
            {"preset": "16gb"},
            {"preset": "12gb"},
            {"cache_bytes": 0},
        ):
            model = M5PackedRuntime(mixed, device=device, **options)
            with model:
                bank, cache = model.w.experts, model.cache
                assert Q4 + ".biases" not in model.w.base
                assert model.dense[Q4]["codes"].dtype == torch.int32
                assert (
                    model.dense[Q4]["scales"].dtype
                    == model.dense[Q4]["biases"].dtype
                    == torch.bfloat16
                )
                prompt = list(range(10, 54))
                pre, state = model.prefill(prompt)
                dec, _ = model.decode([6], state)
                assert torch.isfinite(pre).all() and pre.any()
                actual = [pre, dec]
                engine = FastDecodeEngine(model, 80)
                last = engine.start([prompt])
                torch.testing.assert_close(last, pre[:, -1], atol=1e-6, rtol=1e-6)
                actual.append(last)
                for tokens in ([6], [7, 8, 9, 10], [27], [23, 24, 25, 26]):
                    assert engine.check_replay(tokens) == 0.0
                    actual.append(engine.forward([tokens])[0])
                if device == "cuda":
                    assert engine.captures == 2
                if expected is None:
                    expected = actual
                for ref, got in zip(expected, actual, strict=True):
                    torch.testing.assert_close(got, ref, atol=0, rtol=0)
                if cache is not None:
                    assert 0 <= cache.used <= cache.capacity and cache.misses
                    assert cache.used == sum(buf.nbytes for buf in cache.hot.values())
                    assert (
                        cache.used + cache.stats()["pinned_host_bytes"]
                        == model.meta["expert_bytes"]
                    )
            model.close()
            assert model.embed_store.fd is None and not model.dense and not model.tables
            assert not bank.pending and not bank.slabs and not bank.rate_ids
            assert bank.mixed is bank.transfer is bank.cache is None
            if cache is not None:
                assert not cache.hot and not cache.cold and cache.used == 0


@pytest.mark.parametrize("variant", VARIANTS)
def test_cuda_mixed_draft(mixed, variant):
    from runtime_cuda.mistral5.model import load_tier

    with load_tier(mixed, device="cpu") as reference:
        ref = list(reference.generate([1, 7, 17], 10))
    with load_tier(
        mixed,
        device="cpu",
        preset="12gb",
        cache_bytes=8192,
        mtp_variant=variant,
        mtp=mixed / variant,
    ) as model:
        assert model.model.cache.capacity == 8192
        assert list(model.generate([1, 7, 17], 10)) == ref and model.stats.blocks


def test_no_opgraph_imports():
    root = Path(__file__).resolve().parents[1] / "runtime_cuda/mistral5"
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                assert all(
                    "opgraph" not in alias.name.split(".") for alias in node.names
                ), path
            if isinstance(node, ast.ImportFrom):
                assert "opgraph" not in (node.module or "").split("."), path


def test_mixed_manifest_bounds(mixed):
    from runtime_cuda.mistral5.pack_layers import verify_tier

    raw = (mixed / "manifest.json").read_bytes()
    for field, value in (
        ("expert_alignment", 8),
        ("expert_offset_unit", "words"),
        ("expert_rate_table", list(reversed(MIXED_RATES))),
        ("expert_offset_dtype", "int32"),
        ("expert_rate_id_dtype", "uint16"),
        ("expert_record_bytes", {}),
        ("expert_index_bytes", 0),
    ):
        meta = json.loads(raw)
        meta[field] = value
        with pytest.raises(ValueError, match="expert"):
            verify_tier(mixed, meta)
    for key, bad in (
        ("expert_offsets", 16),
        ("expert_offsets", 2**32),
        ("expert_rate_ids", -1),
        ("expert_rate_ids", 7),
        ("expert_rate_ids", True),
    ):
        meta = json.loads(raw)
        meta["layers"]["1"][key][0] = bad
        with pytest.raises(ValueError, match="expert"):
            verify_tier(mixed, meta)
    meta = json.loads(raw)
    meta["spine"]["matrices"][Q4]["group_size"] = 32
    with pytest.raises(ValueError, match="q4_g64"):
        verify_tier(mixed, meta)


def test_mixed_offset_width():
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5.metal_kernels import _BLOCK_WORDS
    from runtime_mlx.mistral5.model import _blocks

    byte_offsets = [(1 << 32) + 16, 12_500_000_000, (1 << 36) - 16]
    blocks = mx.array([_blocks(off // 4) for off in byte_offsets], mx.uint32)
    # Use Metal's exact pointer expression on device without allocating 64 GiB.
    kernel = mx.fast.metal_kernel(
        name="block_words",
        input_names=["blocks"],
        output_names=["words"],
        source=f"""
        uint e=thread_position_in_grid.x;
        words[e]={_BLOCK_WORDS};
    """,
    )
    words = kernel(
        inputs=[blocks],
        grid=(3, 1, 1),
        threadgroup=(3, 1, 1),
        output_shapes=[(3,)],
        output_dtypes=[mx.uint64],
    )[0]
    assert [4 * w for w in words.tolist()] == byte_offsets
    for pos in (-1, 1, 1 << 34):
        with pytest.raises(ValueError):
            _blocks(pos)


def test_bundle_and_companions(mixed, monkeypatch):
    from runtime_mlx import cli
    from runtime_mlx.mistral5 import bundle
    from runtime_mlx.runtime import detect_format, inspect_model

    assert is_nano(mixed) and resolve_nano(mixed) == mixed
    monkeypatch.setattr(bundle, "_download", lambda *a, **kw: mixed)
    assert resolve_nano("fixture/mixed") == mixed
    assert detect_format(mixed) == inspect_model(mixed)["format"] == MIXED_FORMAT
    for flag in (["--cache-gb", "1"], ["--preset", "24gb_mac"]):
        args = cli.build_parser().parse_args(
            ["run", str(mixed), "--device", "cuda", *flag]
        )
        with pytest.raises(ValueError, match="require MLX"):
            bundle.load_model(mixed, args)
    (mixed / "manifest.json").write_text(
        json.dumps({"format": MIXED_FORMAT, "variants": {}})
    )
    assert not is_nano(mixed) and resolve_nano(mixed) is None


@pytest.mark.parametrize("command", ["run", "bench", "benchmark"])
def test_mixed_commands(mixed, command, capsys, monkeypatch):
    pytest.importorskip("mlx.core")
    from runtime_mlx import cli
    from runtime_mlx.mistral5 import bundle

    monkeypatch.setattr(bundle, "_download", lambda *a, **kw: mixed)
    args = [
        command,
        str(mixed),
        "--preset",
        "12gb",
        "--device",
        "mlx",
        "--mtp",
        "--max-tokens",
        "6",
    ]
    if command == "run":
        args += ["-p", "abc", "--json", "--cache-gb", "0.00002"]
    elif command == "bench":
        args += ["--json", "--tokens", "1", "7", "17"]
    else:
        args += ["--prompt", "abc", "--mtp-variant", "mtp_stock"]
    assert cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    if command == "run":
        assert result["generation_tokens"] == 6 and result["tokens_per_check"] >= 1
    else:
        assert len(result["generated_tokens"]) == 6 and result["proposed"] > 0
        assert result["decode_tokens_per_second"] > 0 and result["preset"] == "12gb"


def test_mixed_serve(mixed):
    pytest.importorskip("mlx.core")
    import threading
    import urllib.request

    from runtime_mlx import cli, server

    args = cli.build_parser().parse_args(
        ["serve", str(mixed), "--preset", "24gb_mac", "--drafter", str(mixed)]
    )
    with closing(server.Engine(args)) as engine:
        assert (
            engine.fmt == MIXED_FORMAT
            and engine.nano.model.cache.capacity == 12_500_000_000
        )
        handler = server.make_handler(engine, "nano")
        with server.BoundedHTTPServer(("127.0.0.1", 0), handler) as httpd:
            thread = threading.Thread(
                target=httpd.serve_forever, kwargs={"poll_interval": 0.01}
            )
            thread.start()
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{httpd.server_port}/v1/chat/completions",
                    data=json.dumps(
                        {"messages": fixtures.FIRST, "max_tokens": 6, "temperature": 0}
                    ).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=15) as response:
                    assert json.load(response)["usage"]["completion_tokens"] == 6
            finally:
                httpd.shutdown()
                thread.join()


def test_mixed_metal_matches_each_uniform_kernel():
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5 import metal_kernels as metal

    # Use production widths for the 768-column in-register transform, and
    # reuse each decoded row across all four verification tokens.
    dim, inter = 768, 4096
    rng = np.random.default_rng(97)
    x = mx.array(rng.normal(size=(1, 4, dim)), mx.bfloat16)
    expected, records, books, blocks = [], [], [], []
    pos = 0
    for i, rate in enumerate(MIXED_RATES):
        size = metal.expert_bytes(dim, inter, rate)
        data = rng.integers(256, size=size, dtype=np.uint8)
        scales = data.view(np.float16)
        middle = metal._matrix_bytes(rate, inter, dim) // 2
        scales[middle - inter : middle] = 0.04
        scales[-dim:] = 0.05
        table = mx.linspace(-1, 1 + i / 16, 4096).astype(mx.float16)
        record = mx.array(data.view(np.uint32))
        expected.append(
            metal.moe(
                x, record[None], mx.zeros((1, 4, 1), mx.uint32), rate, table, inter
            )
        )
        blocks.append(pos // 16)
        pos += size
        books.append(table)
        records.append(record)
    ids = mx.array([[list(range(len(records)))] * 4], mx.uint32)
    bank = (
        mx.concatenate(records),
        mx.array(blocks, mx.uint32),
        mx.arange(len(records), dtype=mx.uint8),
    )
    tables = mx.stack(books)
    actual = mx.compile(lambda x, ids: metal.mixed_moe(x, bank, ids, tables, inter))(
        x, ids
    )
    assert mx.array_equal(actual, mx.concatenate(expected, axis=2)).item()


def test_mixed_arena_reclaims_pages_before_reads(tmp_path):
    pytest.importorskip("mlx.core")
    from collections import OrderedDict
    from contextlib import ExitStack

    from runtime_mlx.mistral5.model import _Arena

    rng = np.random.default_rng(752)
    sizes = (16 * rng.integers(3, 10, size=(9, 23))).tolist()
    with ExitStack() as stack:
        files = []
        for i, layer in enumerate(sizes):
            path = tmp_path / str(i)
            path.write_bytes(
                b"".join(bytes([23 * i + e]) * n for e, n in enumerate(layer))
            )
            files.append(stack.enter_context(path.open("rb")).fileno())
        arena = _Arena(stack, 2345, None)
        arena.reserve(
            [s for layer in sizes for s in layer], 1, min_bytes=max(map(sum, sizes))
        )
        hot = OrderedDict()
        reads = 0
        for _ in range(100):
            i = int(rng.integers(len(files)))
            seq = rng.integers(23, size=40).tolist()
            offsets = np.cumsum([0, *sizes[i][:-1]]).tolist()
            active, jobs = arena.prefetch(i, files[i], sizes[i], seq, offsets)
            if jobs:
                arena.join()
            seen = set()
            for e in seq:
                n = sizes[i][e]
                if (i, e) in hot:
                    hot.move_to_end((i, e))
                else:
                    reads += e not in seen
                    while sum(hot.values()) + n > arena.capacity:
                        hot.popitem(last=False)
                    hot[i, e] = n
                seen.add(e)
            assert list(hot) == list(arena.hot) and sum(hot.values()) == arena.used
            assert arena.reads == reads
            for e, buf in active.items():
                assert np.shares_memory(buf, arena.host)
                assert (buf.view(np.uint8) == 23 * i + e).all()
        assert arena.moves > 0


def test_mixed_triton_against_uniform_projections():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA and Triton")
    from types import SimpleNamespace

    from runtime_cuda.mistral5 import codecs
    from runtime_cuda.mistral5 import triton_kernels as kernel

    dim, inter = 768, 4096
    count = len(MIXED_RATES)
    c = SimpleNamespace(
        latent=dim, expert_hidden=inter, top_k=count, clamp=16, mx_activations=True
    )
    rng = torch.Generator(device="cuda").manual_seed(543)
    tables, records, offsets = {}, [], []
    pos = 0
    for i, rate in enumerate(MIXED_RATES):
        tables[rate] = torch.linspace(-1, 1 + i / 16, 4096, device="cuda").half()
        size = codecs.expert_bytes(dim, inter, rate)
        record = torch.randint(
            256, (1, size), dtype=torch.uint8, device="cuda", generator=rng
        )
        _, a, _, b = codecs.batch_parts(record, dim, inter, rate)
        a.fill_(0.04)
        b.fill_(0.05)
        offsets.append(pos)
        pos += size
        records.append(record)
    bank = kernel.MixedBank(c, tables)
    layers = (
        torch.cat(records, dim=1).flatten(),
        torch.tensor(offsets, device="cuda"),
        torch.arange(count, dtype=torch.uint8, device="cuda"),
    )
    for length in (1, 4, 37):
        x = torch.randn(
            1, length, dim, device="cuda", dtype=torch.bfloat16, generator=rng
        )
        ids = torch.arange(count, device="cuda").repeat(1, length, 1)
        actual = bank.run(layers, x, ids)
        # Keep the same route count for each reference. The rotation's FP32
        # reduction order can depend on the number of input rows.
        zero = torch.zeros_like(ids)
        bm = 1 if length <= 4 else 16
        groups = kernel._groups(zero, 1, bm)
        for e, rate in enumerate(MIXED_RATES):
            parts = codecs.batch_parts(records[e], dim, inter, rate)
            z = x
            for down, n in enumerate((inter, dim)):
                z = kernel._launch(
                    kernel.rotate(kernel.fp8_round(z, 32)),
                    next(parts),
                    next(parts),
                    tables[rate],
                    rate,
                    n,
                    bm,
                    ids=zero,
                    repeat=1 if down else count,
                    groups=groups,
                )
                if not down:
                    z = kernel.clamped_relu2(z, c.clamp, routed=True)
            torch.testing.assert_close(actual[:, :, e], z[:, :, e], atol=0, rtol=0)
