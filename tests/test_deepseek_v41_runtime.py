"""Small complete release-format tiers exercise real byte layouts and decoding."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from deepseek_v41.arch import DeepSeekV41Config
from deepseek_v41.bundle import (
    CATALOG,
    COMPANIONS,
    PREFIX,
    TIERS,
    companions,
    default_preset,
    resolve_deepseek_bundle,
)
from deepseek_v41.codecs import FORMAT, expert_bytes, expert_layout, read_manifest
from deepseek_v41.generation import ASSISTANT, BOS, EOS, SYSTEM, USER

LAYOUTS = {
    "297GB": ("mxfp4", "mxfp4", "all"),
    "215GB": ("single_rate", "rtr2p5", "all"),
    "181GB": ("single_rate", "rtr2", "all"),
    "99-209GB": ("stacked_cond", "rtr1", "128gb"),
    "69-175GB": ("stacked_cond", "rtr0p5", "80gb_h100"),
    "27-177GB": ("pure_lru", "rtr2", "32gb_5090"),
}


def _engram(folder, fmt):
    folder.mkdir(parents=True)
    weights = np.repeat(np.arange(64, dtype=np.uint8), 32 if fmt == "fp8" else 16)
    if fmt == "fp8":
        for i, part in enumerate(np.split(weights, [20 * 32, 40 * 32])):
            part.tofile(folder / f"layer_1_weight.part{i}.bin")
    else:
        weights.tofile(folder / "layer_1_weight.bin")
    np.full(64, 122, dtype=np.uint8).tofile(folder / "layer_1_scale.bin")
    return folder


def _save_tokenizer(root):
    from tokenizers import Tokenizer, models, pre_tokenizers

    controls = [BOS, EOS, SYSTEM, USER, ASSISTANT, "<think>", "</think>"]
    tokens = ["?", *[str(i) for i in range(56)]]
    tokenizer = Tokenizer(
        models.WordLevel({v: i for i, v in enumerate(tokens)}, unk_token="?")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(controls)
    tokenizer.save(str(root / "tokenizer.json"))


def _bundle(tmp_path, name="297GB"):
    tier, rate, preset = LAYOUTS[name]
    root = tmp_path / name
    (root / "experts").mkdir(parents=True)
    dim, inter = 256, 128
    config = DeepSeekV41Config(
        dim=dim,
        moe_inter_dim=inter,
        vocab_size=64,
        n_heads=4,
        head_dim=64,
        qk_rope_head_dim=16,
        n_layers=2,
        o_groups=2,
        o_lora_rank=64,
        q_lora_rank=64,
        n_routed_experts=4,
        n_activated_experts=2,
        compress_ratios=(0, 2, 0),
        kv_source_layer_ids=(1,),
        index_source_layer_ids=(1,),
        index_n_heads=2,
        index_head_dim=32,
        index_topk=4,
        candidate_source_layer_id=1,
        candidate_topk_blocks=2,
        candidate_block_size=2,
        window_size=8,
        engram_layer_ids=(1,),
        engram_max_ngram_size=2,
        engram_n_heads=1,
        engram_head_dim=32,
        engram_vocab_size=61,
        engram_num_embeddings=(64,),
        engram_compressed_vocab_size=64,
        max_seq_len=128,
        max_batch_size=1,
        n_mtp_layers=1,
        dspark_block_size=3,
        dspark_target_layer_ids=(1,),
        dspark_noise_token_id=0,
        dspark_markov_rank=32,
        vision_n_layers=1,
        vision_dim=32,
        vision_inter_dim=64,
        vision_n_heads=2,
        vision_patch_size=2,
        vision_min_pixels=36,
        image_token_id=55,
    )
    rng = np.random.default_rng(1214)

    def matrix(*shape):
        return (rng.standard_normal(shape) * 0.02).astype(np.float32)

    def block():
        state = {
            "attn.attn_sink": matrix(4),
            "attn.kv_norm.weight": np.ones(64, np.float32),
            "attn.q_norm.weight": np.ones(64, np.float32),
            "attn.wq_a.weight": matrix(64, dim),
            "attn.wq_b.weight": matrix(dim, 64),
            "attn.wkv.weight": matrix(64, dim),
            "attn.wo_a.weight": matrix(128, 128),
            "attn.wo_b.weight": matrix(dim, 128),
            "ffn.gate.weight": matrix(4, dim),
            "ffn.gate.bias": matrix(4),
            "ffn.shared_experts.w1.weight": matrix(inter, dim),
            "ffn.shared_experts.w2.weight": matrix(dim, inter),
            "ffn.shared_experts.w3.weight": matrix(inter, dim),
        }
        for kind in ("attn", "ffn"):
            state[kind + "_norm.weight"] = np.ones(dim, np.float32)
            state["hc_" + kind + "_fn"] = matrix(24, 4 * dim)
            state["hc_" + kind + "_base"] = matrix(24)
            state["hc_" + kind + "_scale"] = matrix(3)
        return state

    weights = {
        "norm.weight": np.ones(dim, np.float32),
        "head.weight": matrix(64, dim),
        "engram_token_map": np.arange(64, dtype=np.int32),
        "layers.1.engram.wkv.weight": matrix(dim * 5, 32),
        "layers.1.engram.q_weight": matrix(4, dim),
        "layers.1.engram.k_weight": matrix(4, dim),
        "layers.1.attn.compressor.wkv.weight": matrix(64, dim),
        "layers.1.attn.compressor.wgate.weight": matrix(64, dim),
        "layers.1.attn.compressor.norm.weight": np.ones(64, np.float32),
        "layers.1.attn.indexer.wk.weight": matrix(32, 64),
        "layers.1.attn.indexer.k_norm.weight": np.ones(32, np.float32),
        "layers.1.attn.indexer.weights_proj.weight": matrix(2, dim),
        "layers.1.attn.indexer.wq_b.weight": matrix(64, 64),
    }
    layers, files = [], {}
    for i in range(config.n_layers):
        weights.update({f"layers.{i}." + k: v for k, v in block().items()})
        layer = {"layer_id": i, "rate": rate}
        parts = (
            {"base": rate, "res": "rtr2"}
            if tier == "stacked_cond"
            else {"single": rate}
        )
        for key, r in parts.items():
            seed = 1000003 if key == "res" else 0
            stem = "" if key == "single" else key + "_"
            path = f"experts/{stem}layer_{i:02}.bin"
            stride = expert_bytes(dim, inter, r)
            layer[key] = {"path": path, "stride": stride, "seed": seed, "rate": r}
            if r != "mxfp4":
                weights["codebooks." + r] = (
                    matrix(1024, 2) if r == "rtr0p5" else matrix(4096)
                )
                for width in (dim, inter):
                    weights[f"codebooks.paley.{width}"] = np.ones((1, 1), np.float32)
                    weights[f"codebooks.sign_scale.{width}.{seed}"] = np.full(
                        width, width**-0.5, np.float32
                    )
            with (root / path).open("wb") as f:
                for _ in range(config.n_routed_experts):
                    for rows, _, size, scales in expert_layout(dim, inter, r):
                        f.write(rng.bytes(size))
                        if r == "mxfp4":
                            f.write(bytes([120]) * scales)
                        else:
                            f.write(np.ones(rows, np.float16).tobytes())
            files[path] = (root / path).stat().st_size
        layers.append(layer)
    presets = {preset: [None, 0.0]}
    if tier == "pure_lru":
        presets = {k: [1, 0.0] for k in (preset, "48gb", "32gb_mac")}
    elif tier == "stacked_cond":
        presets = {"128gb": [1, 0.1], preset: [1, 0.1], "all": [None, 0.1]}
    m = {
        "format": FORMAT,
        "tier": tier,
        "name": name,
        "config": asdict(config),
        "dense": {},
        "layers": layers,
        "spine": "spine.safetensors",
        "embed_path": "embed.bin",
        "presets": presets,
        "files": files,
        "engram_repo": Path(PREFIX + "engram-fp8").name,
        "engram_format": "fp8",
        "engram_hf_repo": PREFIX + "engram-fp8",
        "engram_fp4_hf_repo": PREFIX + "engram-fp4",
        "dspark_hf_repo": PREFIX + "dspark",
        "vision_hf_repo": PREFIX + "vision",
        "dspark_path": None,
        "dspark_packed": False,
        "dspark_manifest": None,
        "vision_path": None,
    }
    if tier in ("stacked_cond", "pure_lru"):
        m["frozen_spine"] = "compact.safetensors"
        frozen = {"norm.weight": weights.pop("norm.weight")}
        for key, codec in (("head", "lm6"), ("layers.0.attn.wq_a", "rtr4")):
            shape = weights.pop(key + ".weight").shape
            rows, cols = shape
            weights["codebooks." + codec] = matrix(64 if codec == "lm6" else 4096)
            m["dense"][key] = {"rate": codec, "shape": shape}
            if codec == "lm6":
                codes = rng.integers(0, 256, (rows, cols * 3 // 4), dtype=np.uint8)
            else:
                codes = rng.integers(-(2**31), 2**31, (rows, cols // 8), dtype=np.int32)
            frozen[key + ".codes"] = codes
            weights[key + ".scales"] = np.ones(rows, np.float16)
        save_file(frozen, root / m["frozen_spine"])
        files[m["frozen_spine"]] = (root / m["frozen_spine"]).stat().st_size
    save_file(weights, root / m["spine"])
    files[m["spine"]] = (root / m["spine"]).stat().st_size
    (matrix(64, dim).view(np.uint32) >> 16).astype(np.uint16).tofile(root / "embed.bin")
    m["companion_bytes"] = {"embed.bin": 64 * dim * 2}
    m["total_bytes"] = sum(files.values()) + 64 * dim * 2
    (root / "manifest.json").write_text(json.dumps(m))
    _save_tokenizer(root)
    _engram(tmp_path / m["engram_repo"], "fp8")
    return root


@pytest.mark.parametrize("name", TIERS)
def test_public_layout(tmp_path, name):
    from runtime_mlx.runtime import detect_format

    root = _bundle(tmp_path, name)
    m = read_manifest(root)
    assert detect_format(root) == FORMAT
    assert default_preset(m, "cuda") == LAYOUTS[name][2]
    assert default_preset(m, "mlx") == (
        "32gb_mac" if name == "27-177GB" else LAYOUTS[name][2]
    )
    assert resolve_deepseek_bundle(root).engram_dir == root.parent / m["engram_repo"]
    (
        root / m["layers"][0].get("single", m["layers"][0].get("base"))["path"]
    ).write_bytes(b"short")
    with pytest.raises(ValueError, match="wrong size"):
        read_manifest(root)


@pytest.mark.parametrize("name", TIERS)
def test_cuda_cpu_oracle(tmp_path, name):
    torch = pytest.importorskip("torch")
    from runtime_cuda.deepseek_v41 import CUDARuntime

    root = _bundle(tmp_path, name)
    with CUDARuntime(root, device_map="cpu", dtype=torch.float32) as model:
        a = model.prefill([1, 7, 2])
        b = model.decode([3])
        full = model([1, 7, 2, 3])
        assert torch.isfinite(a).all() and a.shape == (1, 64)
        torch.testing.assert_close(b, full, rtol=1e-3, atol=2e-4)
        stats = {}
        chunks = list(model.stream_generate("1", max_tokens=3, stats_out=stats))
        assert chunks[0] == "<think>" and stats["generated_tokens"] > 0


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple Metal")
def test_metal_without_torch(tmp_path):
    roots = [_bundle(tmp_path / name, name) for name in TIERS]
    script = """
import sys
sys.modules['torch'] = None
from runtime_mlx.deepseek_v41 import MLXRuntime
import mlx.core as mx
assert mx.metal.is_available() and mx.default_device()==mx.gpu
print(mx.device_info()['device_name'])
for root in sys.argv[1:]:
    with MLXRuntime(root) as model:
        assert model.ops.dtype == mx.float32 and not model.ops.repro
        a = model.prefill([1,7,2])
        b = model.decode([3])
        assert mx.isfinite(a).all().item() and mx.isfinite(b).all().item()
        full = model([1,7,2,3])
        assert mx.allclose(b,full,rtol=1e-3,atol=2e-4).item()
        stats = {}
        text = ''.join(model.stream_generate('1',max_tokens=3,stats_out=stats))
        assert text.startswith('<think>') and stats['generated_tokens']>0
        print(model.manifest['name'], model.preset, b.argmax().item(), stats['generated_tokens'], flush=True)
assert sys.modules['torch'] is None
"""
    subprocess.run([sys.executable, "-c", script, *roots], check=True)


def _companions(root):
    from safetensors.numpy import load_file

    m = read_manifest(root)
    draft = root.parent / Path(m["dspark_hf_repo"]).name
    vision = root.parent / Path(m["vision_hf_repo"]).name
    draft.mkdir()
    vision.mkdir()
    states = load_file(root / "spine.safetensors")
    state = {
        "mtp.0." + k[len("layers.0.") :]: v
        for k, v in states.items()
        if k.startswith("layers.0.") and not k.endswith(".scales")
    }
    rng = np.random.default_rng(10)

    def data(*shape):
        return (rng.standard_normal(shape) * 0.01).astype(np.float32)

    state.update(
        {
            "mtp.0.attn.wq_a.weight": data(64, 256),
            "mtp.0.main_norm.weight": np.ones(256, np.float32),
            "mtp.0.main_proj.weight": data(256, 256),
            "mtp.0.norm.weight": np.ones(256, np.float32),
            "mtp.0.markov_head.embed.weight": data(64, 32),
            "mtp.0.markov_head.head.weight": data(64, 32),
            "mtp.0.confidence_head.proj.weight": data(1, 288),
        }
    )
    raw, packed = state.copy(), state.copy()
    dense = {}
    for e in range(4):
        for n, (rows, cols, _, _) in enumerate(
            expert_layout(256, 128, "rtr2"), start=1
        ):
            name = f"mtp.0.ffn.experts.{e}.w{n}"
            raw[name + ".weight"] = np.full((rows, cols // 2), 17, np.uint8)
            raw[name + ".scale"] = np.full((rows, cols // 32), 120, np.uint8)
            packed[name + ".codes"] = np.zeros((rows, cols // 16), np.int32)
            packed[name + ".scales"] = np.ones(rows, np.float16)
            dense[name] = {"shape": [rows, cols], "rate": "rtr2"}
    packed["codebooks.rtr2"] = states.get("codebooks.rtr2", data(4096))
    for n in (128, 256):
        packed[f"codebooks.paley.{n}"] = np.ones((1, 1), np.float32)
        packed[f"codebooks.sign_scale.{n}.0"] = np.full(n, n**-0.5, np.float32)
    save_file(raw, draft / "dspark.safetensors")
    save_file(packed, draft / "dspark_rtr2.safetensors")
    (draft / "dspark_rtr2").mkdir()
    (draft / "manifest.json").write_text(
        json.dumps({"packed_manifest": "dspark_rtr2/manifest.json"})
    )
    (draft / "dspark_rtr2/manifest.json").write_text(json.dumps({"dense": dense}))
    state = {k: data(256) for k in ("image_start", "image_end", "image_newline")}
    for name, n, k in (
        ("aligner.w1", 256, 288),
        ("aligner.w2", 256, 256),
        ("vision.patch_embed.proj", 32, 12),
        ("vision.blocks.0.attn.wqkv", 96, 32),
        ("vision.blocks.0.attn.wo", 32, 32),
    ):
        state[name + ".weight"] = data(n, k)
        state[name + ".bias"] = data(n)
    for name in ("vision.norm", "vision.blocks.0.norm1", "vision.blocks.0.norm2"):
        state[name + ".weight"] = np.ones(32, np.float32)
    state["vision.blocks.0.mlp.w1.weight"] = data(128, 32)
    state["vision.blocks.0.mlp.w2.weight"] = data(32, 64)
    save_file(state, vision / "vision.safetensors")
    return draft, vision


def test_resolution_priority(tmp_path):
    root = _bundle(tmp_path)
    m = read_manifest(root)
    sibling = tmp_path / m["engram_repo"]
    nested = _engram(root / m["engram_repo"], "fp8")
    other = _engram(tmp_path / Path(m["engram_fp4_hf_repo"]).name, "fp4")
    assert companions(root, m, engram_dir=other).engram_format == "fp4"
    assert companions(root, m).engram_dir == nested
    assert companions(root, m, engram_format="fp4").engram_dir == other
    nested.rename(root / "aside")
    assert companions(root, m).engram_dir == sibling
    sibling.rename(tmp_path / "aside")
    assert companions(root, m).engram_format == "fp4"
    other.rename(tmp_path / "renamed")
    with pytest.raises(FileNotFoundError, match="lamq download " + m["engram_hf_repo"]):
        companions(root, m)
    with pytest.raises(FileNotFoundError):
        companions(root, m, engram_dir=tmp_path / "wrong")


def test_catalog_and_signed_out_downloads(tmp_path, monkeypatch):
    from runtime_cuda import downloads

    assert set(CATALOG.values()) == {PREFIX + k for k in TIERS + COMPANIONS}
    root = _bundle(tmp_path / "model")
    fp8 = root.parent / read_manifest(root)["engram_repo"]
    fp8.rename(tmp_path / "fp8")
    fp4 = _engram(tmp_path / "fp4", "fp4")
    draft, vision = _companions(root)
    draft = draft.rename(tmp_path / "draft")
    vision = vision.rename(tmp_path / "vision")
    snapshots = {
        "69-175GB": root,
        "engram-fp4": fp4,
        "engram-fp8": tmp_path / "fp8",
        "dspark": draft,
        "vision": vision,
    }
    calls = []

    def fetch(repo, **kwargs):
        assert kwargs["token"] is False
        calls.append(repo)
        return snapshots[repo.removeprefix(PREFIX)]

    monkeypatch.setattr(downloads, "resolve_path", fetch)
    paths = resolve_deepseek_bundle(
        "deepseek-v41-69gb", engram="fp4", drafter="auto", vision="auto"
    )
    assert (
        paths.engram_format == "fp4"
        and paths.dspark_variant == "rtr2"
        and paths.vision_dir == vision
    )
    assert calls == [PREFIX + k for k in ("69-175GB", "engram-fp4", "dspark", "vision")]
    assert resolve_deepseek_bundle(PREFIX + "69-175GB").engram_format == "fp8"
    for name in COMPANIONS:
        assert resolve_deepseek_bundle(PREFIX + name).directory == snapshots[name]


@pytest.mark.parametrize("fmt", ["fp8", "fp4"])
def test_split_rows(tmp_path, fmt):
    pytest.importorskip("torch")
    from runtime_cuda.deepseek_v41.disk_stores import DiskEngramStore

    directory = _engram(tmp_path / fmt, fmt)
    ids = np.array([[[60, 0, 20], [19, 21, 20], [39, 40, 59]]])
    with DiskEngramStore(directory, 1, fmt, 32, read_width=3) as reader:
        rows = reader.lookup(ids).float().numpy()
        assert rows.shape == (*ids.shape, 32)
        np.testing.assert_equal(rows[0, 0, 2], rows[0, 1, 2])
        assert reader.bytes_read == 8 * (33 if fmt == "fp8" else 17)
    if sys.platform == "darwin":
        from runtime_mlx.deepseek_v41.disk_stores import DiskEngramStore as MetalStore

        with MetalStore(directory, 1, fmt, 32, read_width=3) as reader:
            np.testing.assert_equal(rows, reader.lookup(ids))
    if fmt == "fp8":
        (directory / "layer_1_weight.part1.bin").unlink()
        with pytest.raises(ValueError, match="noncontiguous"):
            DiskEngramStore(directory, 1, fmt, 32)


@pytest.mark.parametrize("backend", ["mlx", "cuda"])
@pytest.mark.parametrize("variant", ["raw", "rtr2"])
@pytest.mark.parametrize("name", ["297GB", "69-175GB"])
def test_companion_inference(tmp_path, backend, variant, name):
    import io

    from PIL import Image

    if backend == "mlx":
        pytest.importorskip("mlx.core")
        from runtime_mlx.deepseek_v41 import MLXRuntime as Runtime

        options = {}
    else:
        torch = pytest.importorskip("torch")
        from runtime_cuda.deepseek_v41 import CUDARuntime as Runtime

        options = {"device_map": "cpu", "dtype": torch.float32}
    root = _bundle(tmp_path, name)
    draft, vision = _companions(root)
    m = read_manifest(root)
    paths = companions(root, m, dspark_variant=variant, vision_dir="auto")
    assert paths.dspark_dir == draft and paths.vision_dir == vision
    buf = io.BytesIO()
    Image.new("RGB", (6, 6), "orange").save(buf, format="PNG")
    content = [
        {"type": "image_url", "image_url": {"data": buf.getvalue()}},
        {"type": "text", "text": "1"},
    ]
    with Runtime(root, **paths.options(), **options) as model:
        assert model.has_drafter and model.vision is not None
        assert ("mtp.0.ffn.experts.0.w1" in model.dense) == (variant == "rtr2")
        ids = [1, 7, 2]
        out = list(model._stream_ids(ids, 6, 0.0, 1.0, 0, 3, {}))
        assert model.checks > 0
        with Runtime(root, **options) as serial:
            assert out == list(serial._stream_ids(ids, 6, 0.0, 1.0, 0, 3, {}))
        text = "".join(
            model.stream_generate([{"role": "user", "content": content}], max_tokens=2)
        )
        assert text.startswith("<think>")


@pytest.mark.parametrize("backend", ["cuda", "mlx"])
def test_cli_and_http(tmp_path, backend, monkeypatch, capsys):
    import threading
    from urllib.request import Request, urlopen

    from deepseek_v41 import server
    from runtime_cuda import cli as cuda_cli
    from runtime_mlx import cli as lamq

    if backend == "cuda":
        pytest.importorskip("torch")
        from runtime_cuda import deepseek_v41 as package

        cli = cuda_cli.main
        cls = package.CUDARuntime
    else:
        pytest.importorskip("mlx.core")
        from runtime_mlx import deepseek_v41 as package

        cli = lamq.main
        cls = package.MLXRuntime
    root = str(_bundle(tmp_path, "69-175GB"))
    # The host-only CUDA oracle executes the same reader, routing and token loop.
    if backend == "cuda":
        load = package.load_deepseek_v41
        monkeypatch.setattr(
            package,
            "load_deepseek_v41",
            lambda *a, **kw: load(*a, **kw, device_map="cpu"),
        )
    commands = [cli] if backend == "mlx" else [cli, lamq.main]
    for main in commands:
        assert main(["download", root]) == 0
        assert root in capsys.readouterr().out
        for command in ("run", "bench"):
            assert (
                main(
                    [
                        command,
                        root,
                        "--device",
                        backend,
                        "--preset",
                        "80gb_h100",
                        "--no-host-ram-cache",
                        "--engram",
                        "fp8",
                        "-p",
                        "2",
                        "--max-tokens",
                        "3",
                        "--reasoning-effort",
                        "0",
                        "--json",
                    ]
                )
                == 0
            )
            result = json.loads(capsys.readouterr().out)
            assert result["preset"] == "80gb_h100"
            assert 0 < result["generated_tokens"] <= 3
            assert result["decode_tokens_per_second"] >= 0

    # Only the generated IDs are fixed. Exercise the tokenizer and both real HTTP response paths.
    def tokens(self, *args):
        yield from self._chat.backend.encode("2</think>4", add_special_tokens=False).ids
        yield self._chat.eos

    monkeypatch.setattr(cls, "_stream_ids", tokens)
    monkeypatch.delenv("LAMQ_API_KEY", raising=False)
    original = server.BoundedHTTPServer.serve_forever

    def requests(http):
        thread = threading.Thread(target=original, args=(http, 0.01))
        thread.start()
        try:
            url = f"http://127.0.0.1:{http.server_port}/v1/"
            with urlopen(url + "models", timeout=10) as response:
                assert json.load(response)["data"][0]["id"] == "test-model"
            for stream in (False, True):
                req = {
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "1"}],
                    "stream": stream,
                    "reasoning_effort": 75,
                    "max_tokens": 5,
                }
                q = Request(
                    url + "chat/completions",
                    data=json.dumps(req).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(q, timeout=10) as response:
                    if stream:
                        lines = [
                            line[6:]
                            for line in response.read().decode().splitlines()
                            if line.startswith("data: ")
                        ]
                        assert lines.pop() == "[DONE]"
                        chunks = [
                            json.loads(line)["choices"][0]["delta"] for line in lines
                        ]
                        message = {
                            k: "".join(chunk.get(k, "") for chunk in chunks)
                            for k in ("content", "reasoning_content")
                        }
                    else:
                        result = json.load(response)
                        message = result["choices"][0]["message"]
                        assert result["usage"]["completion_tokens"] == 4
                    assert message["reasoning_content"].strip() == "2"
                    assert message["content"].strip() == "4"
        finally:
            http.shutdown()
            thread.join()

    monkeypatch.setattr(server.BoundedHTTPServer, "serve_forever", requests)
    assert (
        cli(
            [
                "serve",
                root,
                "--device",
                backend,
                "--port",
                "0",
                "--model-id",
                "test-model",
            ]
        )
        == 0
    )


def test_incremental_reasoning_split():
    from deepseek_v41.server import split_reasoning

    parts = list(split_reasoning(["<th", "ink>x < y</th", "ink>2 < 3"]))
    assert "".join(x for kind, x in parts if kind == "reasoning") == "x < y"
    assert "".join(x for kind, x in parts if kind == "content") == "2 < 3"


def test_verified_public_snapshot(tmp_path, monkeypatch):
    """Pin to the advertised commit and check ordinary Git blobs as well as weights."""
    from hashlib import sha1, sha256
    from types import SimpleNamespace

    import huggingface_hub as hub

    from runtime_cuda.downloads import resolve_path

    repo = PREFIX + "vision"
    card = b"test"
    weights = b"abcd"
    sha = "f" * 40
    ordinary = SimpleNamespace(
        rfilename="README.md",
        size=4,
        lfs=None,
        blob_id=sha1(b"blob 4\0" + card, usedforsecurity=False).hexdigest(),
    )
    large = SimpleNamespace(
        rfilename="vision.safetensors",
        size=4,
        lfs=SimpleNamespace(size=4, sha256=sha256(weights).hexdigest()),
    )

    def model_info(self, source, **kwargs):
        assert source == repo and kwargs["token"] is False and kwargs["files_metadata"]
        return SimpleNamespace(siblings=[ordinary, large], sha=sha)

    def download(**kwargs):
        assert (
            kwargs["repo_id"] == repo
            and kwargs["revision"] == sha
            and kwargs["token"] is False
        )
        return str(tmp_path)

    monkeypatch.setattr(hub.HfApi, "model_info", model_info)
    monkeypatch.setattr(hub, "snapshot_download", download)
    (tmp_path / ordinary.rfilename).write_bytes(card)
    (tmp_path / large.rfilename).write_bytes(weights)
    assert resolve_path("deepseek-v41-vision", token=False) == tmp_path
    for file in (large, ordinary):
        path = tmp_path / file.rfilename
        expected = path.read_bytes()
        path.write_bytes(b"oops")
        with pytest.raises(ValueError, match="verification failed"):
            resolve_path(repo, token=False)
        path.write_bytes(expected)


def test_half_bit_packed_kernel_on_cuda(tmp_path):
    torch = pytest.importorskip("torch")
    from runtime_cuda.deepseek_v41 import CUDARuntime, triton_kernels

    if not triton_kernels.available("cuda"):
        pytest.skip("Triton on Hopper or newer is required")
    root = _bundle(tmp_path, "69-175GB")
    with torch.inference_mode(), CUDARuntime(root, device_map="cuda:0") as model:
        # Both gate and down projections exercised the two-word gather that
        # Triton 3.8 could not lower for the half-bit expert.
        bank = model.expert_bank
        for length in (1, 4, 45):
            x = torch.ones((length, 256), device="cuda", dtype=torch.bfloat16)
            ids = torch.zeros((length, 1), device="cuda", dtype=torch.int32)
            weights = torch.ones_like(ids, dtype=torch.float32)
            out = bank.forward_routed(0, x, ids, weights, weights > 0)
            assert out.shape == x.shape and torch.isfinite(out).all()
