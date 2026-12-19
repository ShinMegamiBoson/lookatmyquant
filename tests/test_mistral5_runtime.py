"""Offline Nano integration tests. The small pack has real recurrent, sparse and MoE layers."""

import base64
import hashlib
import json
import os
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from runtime_cuda import cli as cuda_cli
from runtime_mlx import cli, server
from runtime_mlx.mistral5 import FORMAT, PRESETS, VARIANTS
from runtime_mlx.mistral5.bundle import MTP_REPO, REPO_PREFIX, resolve_mtp, resolve_nano
from runtime_mlx.mistral5.cache import GenerationStats, Prefix, PromptCache
from runtime_mlx.mistral5.tokenizer import OutputParser, Tekken
from runtime_mlx.runtime import detect_format

FIRST = [
    {"role": "system", "content": "Be concise."},
    {"role": "user", "content": "17 * 23?"},
]
SECOND = FIRST + [
    {"role": "assistant", "content": "391"},
    {"role": "user", "content": "Plus 10?"},
]


@pytest.fixture
def text_pack(tmp_path):
    symbols = {
        1: "<s>",
        2: "</s>",
        3: "[INST]",
        4: "[/INST]",
        10: "[IMG]",
        12: "[IMG_BREAK]",
        13: "[IMG_END]",
        17: "[SYSTEM_PROMPT]",
        18: "[/SYSTEM_PROMPT]",
        34: "[THINK]",
        35: "[/THINK]",
        36: "[MODEL_SETTINGS]",
        37: "[/MODEL_SETTINGS]",
    }
    pieces = [bytes([i]) for i in range(256)] + [b"ab", b"bc", b"abc"]
    data = {
        "config": {
            "default_num_special_tokens": 64,
            "default_vocab_size": 64 + len(pieces),
            "pattern": "(?s).+",
        },
        "special_tokens": [{"rank": k, "token_str": v} for k, v in symbols.items()],
        "vocab": [
            {"rank": i, "token_bytes": base64.b64encode(v).decode()}
            for i, v in enumerate(pieces)
        ],
    }
    (tmp_path / "tekken.json").write_text(json.dumps(data))
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "format": FORMAT,
                "tier": "tier2_rtr2p5",
                "presets": dict.fromkeys(PRESETS),
            }
        )
    )
    (tmp_path / "params.json").write_text(
        json.dumps({"max_position_embeddings": 32768})
    )
    return tmp_path


@pytest.mark.parametrize(
    ("effort", "expected"),
    [
        ("low", "low"),
        ("minimal", "low"),
        ("none", "low"),
        ("medium", "high"),
        ("high", "high"),
        ("xhigh", "max"),
        ("max", "max"),
    ],
)
def test_tekken_chat_and_boundaries(text_pack, effort, expected):
    from runtime_cuda.mistral5.tokenizer import M5Tokenizer

    tok = Tekken(text_pack)
    ids = tok.chat(SECOND, effort)
    assert M5Tokenizer(text_pack).chat(SECOND, reasoning_effort=expected) == ids
    assert tok.render(ids) == (
        "<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][MODEL_SETTINGS]"
        '{"reasoning_effort": "' + expected + '"}[/MODEL_SETTINGS]'
        "[INST]17 * 23?[/INST]391</s>[INST]Plus 10?[/INST]"
    )
    assert ids[: len(tok.chat(FIRST, effort))] == tok.chat(FIRST, effort)
    assert tok.encode("abcabc") == [322, 322]
    assert tok.decode(tok.encode("déjà 🎨 中文 [THINK]")) == "déjà 🎨 中文 [THINK]"
    stream = [34, *tok.encode("γ 🎨"), 35, *tok.encode("391[THINK]"), 2]
    parsed = tok.parse(stream)
    assert (
        parsed.finished and parsed.thinking == "γ 🎨" and parsed.final == "391[THINK]"
    )
    assert tok.parse(stream[1:], prompt=[34]) == parsed
    assert not tok.parse(stream[:3]).finished
    parser = OutputParser(tok)
    events = [event for item in stream for event in parser.feed(item)]
    assert events[:3] == [("reasoning", "γ"), ("reasoning", " "), ("reasoning", "🎨")]
    assert all(channel == "content" for channel, _ in events[3:])
    with pytest.raises(ValueError):
        tok.chat(SECOND, "invalid")


def test_longest_lru_and_budget():
    cache = PromptCache(2, 128)

    def snapshot():
        return Prefix(SimpleNamespace(cache={"k": np.zeros(4)}), np.zeros(1))

    first, second = snapshot(), snapshot()
    cache.store([1], first)
    cache.store([1, 2], second)
    assert cache.match([1, 2, 3]) == (2, second)
    assert cache.match([1, 3]) == (1, first)
    cache.store([3], snapshot())
    assert cache.match([1, 2]) == (1, first)
    assert cache.match([3])[0] == 1
    assert cache.match([1], "other model") == (0, None)
    cache = PromptCache(4, 64)
    cache.store([1], first)
    cache.store([2], second)
    assert cache.nbytes == 48 and cache.match([1]) == (0, None)
    cache.store(list(range(50)), first)
    assert cache.match([2])[0] == 1


@pytest.mark.parametrize("entry", [cli.main, cuda_cli.main])
def test_inspect_and_hub(entry, text_pack, monkeypatch, capsys):
    calls = []

    def download(repo_id, **kw):
        calls.append((repo_id, kw))
        return str(text_pack)

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    assert detect_format(text_pack) == FORMAT
    for source in (
        str(text_pack),
        REPO_PREFIX + "32GB",
        REPO_PREFIX + "38GB",
        "example/repacked",
    ):
        assert entry(["inspect", source]) == 0
        assert json.loads(capsys.readouterr().out)["format"] == FORMAT
        if source != str(text_pack):
            assert all(
                item.endswith(".json") for item in calls[-1][1]["allow_patterns"]
            )
        assert resolve_nano(source) == text_pack
    (text_pack / "mtp_rtr2").mkdir()
    (text_pack / "mtp_rtr2/dense.safetensors").touch()
    (text_pack / "mtp_rtr2/manifest.json").write_text('{"experts":{"rate":"rtr2"}}')
    assert resolve_mtp("auto", "mtp_rtr2") == text_pack / "mtp_rtr2"
    assert calls[-1][0] == MTP_REPO
    assert calls[-1][1]["allow_patterns"] == ["manifest.json", "mtp_rtr2/*"]
    for _, kw in calls:
        if "ignore_patterns" in kw:
            assert set(kw["ignore_patterns"]) == {"README.md", ".gitattributes"}
    with pytest.raises(ValueError, match="draft rate"):
        resolve_mtp(text_pack / "mtp_rtr2", "mtp_stock")


def _params():
    return {
        "dim": 32,
        "vocab_size": 323,
        "n_layers": 3,
        "hybrid_layer_pattern": "M*E",
        "vision_encoder": {"image_token_id": 10},
        "hidden_dim": 64,
        "n_heads": 2,
        "head_dim": 128,
        "n_kv_heads": 1,
        "norm_eps": 1e-5,
        "nope": "nope",
        "max_position_embeddings": 32768,
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16,
        "residual": {
            "wide_residual": {
                "wide_embedding": False,
                "num_residuals": 3,
                "retention": {"max_forget": 0.1},
            }
        },
        "gdp": {
            "n_qk_heads": 1,
            "n_v_heads": 1,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "num_householder": 3,
            "output_gate": "mamba2",
            "decay": {"lower_bound": None, "activation": "softplus"},
        },
        "dsa": {
            "n_heads": 2,
            "head_dim": 128,
            "topk": 5,
            "norm_eps": 1e-6,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "num_experts": 3,
            "num_experts_per_tok": 2,
            "expert_latent_dim": 32,
            "expert_hidden_dim": 64,
            "shortcut_moe_pos1": True,
            "routed_scale": 3.16,
            "expert_latent_rms_norm": True,
            "num_shared_experts": 1,
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "router_bias_space": "score",
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "dsa": {"fp8_kv_cache": False},
            "shortcut_moe": True,
            "norm_strategy": "megatron",
        },
    }


def _tiny_weights(torch):
    generator = torch.Generator().manual_seed(32)
    weights = {}

    def add(name, *shape):
        w = torch.randn(shape, generator=generator)
        if len(shape) > 1:
            w *= 0.6 / np.sqrt(shape[-1])
        elif "norm" in name and name.endswith("weight"):
            w = 1 + 0.1 * w
        else:
            w *= 0.15
        weights[name] = w if name.endswith("router_biases") else w.bfloat16()

    for branch in ("layers.0.attention", "layers.1.attention", "layers.1.ffn"):
        add(branch + "_norm.weight", 32)
        for name in (
            "reader.read_logit",
            "writer.write_logit",
            "writer.discount.retention_logit",
        ):
            add(branch + "_connection." + name, 3)
    p = "layers.0.attention."
    for k, n in (("q", 128), ("k", 384), ("v", 192)):
        add(p + "w" + k + ".weight", n, 32)
        add(p + k + "_conv1d.weight", n, 4)
    for k, n in (("wo_gate", 64), ("w_decay", 1), ("w_beta", 3)):
        add(p + k + ".weight", n, 32)
    add(p + "wo.weight", 32, 64)
    add(p + "decay.A_log", 1)
    add(p + "decay.dt_bias", 1)
    add(p + "o_norm.weight", 64)
    for prefix in ("layers.1.", "mtp_layers.0."):
        p = prefix + "attention."
        for k, n in (
            ("wq", 256),
            ("wk", 128),
            ("wv", 128),
            ("indexer.wq_b", 256),
            ("indexer.wk", 128),
            ("indexer.weights_proj", 2),
        ):
            add(p + k + ".weight", n, 32)
        add(p + "wo.weight", 32, 256)
        for k, n in (("k_norm", 128), ("q_input_norm", 32)):
            for suffix in ("weight", "bias"):
                add(p + "indexer." + k + "." + suffix, n)
        add(prefix + "gate.weight", 3, 32)
        add(prefix + "router_biases", 3)
        add(prefix + "shortcut_moe_pre_norm.weight", 32)
        add(prefix + "routed_expert_down_proj.weight", 32, 32)
        add(prefix + "routed_expert_up_proj.weight", 32, 32)
        add(prefix + "routed_expert_norm.weight", 32)
        add(prefix + "shared_experts.w1.weight", 64, 32)
        add(prefix + "shared_experts.w2.weight", 32, 64)
    add("layers.1.shortcut_moe_reader.read_logit", 3)
    add("wide_residual_readout.read_logit", 3)
    add("tok_embeddings.weight", 323, 32)
    add("output.weight", 323, 32)
    for k in (
        "norm",
        "mtp_norm",
        "mtp_norm_e",
        "mtp_norm_h",
        "mtp_layers.0.attention_norm",
        "mtp_layers.0.ffn_norm",
    ):
        add(k + ".weight", 32)
    add("mtp_linear.weight", 32, 64)
    return weights


def _fingerprint(path):
    return {
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


@pytest.fixture
def tiny(text_pack):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    from runtime_cuda.mistral5 import codecs

    root = text_pack
    (root / "params.json").write_text(json.dumps(_params()))
    (root / "LICENSE.md").touch()
    weights = _tiny_weights(torch)
    (root / "embed_bf16").mkdir()
    (root / "embed_bf16/embed.bin").write_bytes(
        weights.pop("tok_embeddings.weight").view(torch.uint8).numpy().tobytes()
    )
    draft = {k: weights.pop(k) for k in list(weights) if k.startswith("mtp")}
    save_file(weights, root / "spine.safetensors")
    tables = {"rtr2": torch.linspace(-1, 1, 4096).half()}
    torch.save(tables, root / "codebooks.pt")
    rng = torch.Generator().manual_seed(7)

    def bank(path, rate):
        records = torch.randint(
            0,
            256,
            (3, codecs.expert_bytes(32, 64, rate)),
            generator=rng,
            dtype=torch.uint8,
        )
        _, a, _, b = codecs.batch_parts(records, 32, 64, rate)
        for scales in (a, b):
            scales.fill_(121 if rate == "mxfp4" else 0.05)
        path.write_bytes(records.numpy().tobytes())

    bank(root / "experts_layer_01.bin", "rtr2")
    files = {
        p.relative_to(root).as_posix(): _fingerprint(p)
        for p in root.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    size = files["experts_layer_01.bin"]["bytes"]
    meta = {
        "format": FORMAT,
        "tier": "tier2_rtr2p5",
        "smoke": False,
        "layers": {"1": {"rate": "rtr2"}},
        "presets": {
            k: {"expert_cache_bytes": size if k == "all" else size // 3}
            for k in PRESETS
        },
        "files": files,
        "spine": {"matrices": {}},
        "expert_budget_bytes": size,
        "expert_bytes": size,
        "resident_bytes": size
        + files["spine.safetensors"]["bytes"]
        + files["codebooks.pt"]["bytes"],
        "disk_bytes": 0,
    }
    while True:
        data = json.dumps(meta).encode()
        total = sum(f["bytes"] for f in files.values()) + len(data)
        if meta["disk_bytes"] == total:
            break
        meta["disk_bytes"] = total
    (root / "manifest.json").write_bytes(data)
    for variant, rate in zip(VARIANTS, ("rtr2", "mxfp4"), strict=True):
        folder = root / variant
        folder.mkdir()
        save_file(draft, folder / "dense.safetensors")
        torch.save(tables, folder / "codebooks.pt")
        bank(folder / "experts.bin", rate)
        spec = {
            "dense": {**_fingerprint(folder / "dense.safetensors"), "matrices": {}},
            "experts": {**_fingerprint(folder / "experts.bin"), "rate": rate},
            "codebooks": _fingerprint(folder / "codebooks.pt"),
        }
        (folder / "manifest.json").write_text(json.dumps(spec))
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield root
    finally:
        torch.set_num_threads(old)


@pytest.mark.parametrize("backend", ["mlx", "cuda"])
@pytest.mark.parametrize("variant", [None, *VARIANTS])
def test_real_layers_exact_prompt_reuse(tiny, backend, variant, monkeypatch):
    tok = Tekken(tiny)
    first, second = tok.chat(FIRST), tok.chat(SECOND)
    cache = PromptCache(4)
    options = {
        "mtp": tiny / variant if variant else None,
        "preset": "16gb" if variant == "mtp_stock" else "all",
    }
    if backend == "mlx":
        mx = pytest.importorskip("mlx.core")
        from runtime_mlx.mistral5.model import load_tier

        model = load_tier(tiny, **options)

        def prefill(prompt, store):
            h, state, draft, n = model.prefill_prompt(
                prompt, prompt_cache=store, chunk_size=16
            )
            return np.array(model.logits(h)), n, state, draft

        target = model.target
        method = "run"
    else:
        from runtime_cuda.mistral5.cuda_graph import FastDecodeEngine
        from runtime_cuda.mistral5.model import load_tier
        from runtime_cuda.mistral5.mtp import DraftEngine

        model = load_tier(tiny, device="cpu", mtp_variant=variant, **options)

        def prefill(prompt, store):
            engine = FastDecodeEngine(model.model, 128)
            draft = DraftEngine(engine, model.mtp) if variant else None
            h, n = model.prefill_prompt(
                prompt, engine, draft=draft, prompt_cache=store, chunk_size=16
            )
            return (
                model.model.logits(h).float().numpy(),
                n,
                engine.state,
                draft.state if draft else None,
            )

        target = model.model
        method = "run_embeddings"
    with closing(model):
        lengths = []
        original = getattr(target, method)

        def counted(x, state):
            lengths.append(x.shape[1])
            return original(x, state)

        monkeypatch.setattr(target, method, counted)
        assert prefill(first, cache)[1] == 0
        cold, _, state, _ = prefill(second, None)
        if backend == "mlx":
            independent = np.array(
                model.prefill(second, last_only=True, chunk_size=16)[0]
            )
        else:
            independent = (
                FastDecodeEngine(model.model, 128)
                .start([second], chunk_size=16)[:, None]
                .float()
                .numpy()
            )
        np.testing.assert_array_equal(independent, cold)
        assert any(k.endswith("window") for k in state.cache)
        assert any(k.endswith("indexer.") for k in state.cache)
        lengths.clear()
        hit, n, restored, draft = prefill(second, cache)
        assert n == len(first)
        assert sum(lengths) == len(second) - len(first)
        assert restored.position == len(second)
        if variant:
            assert draft.position == len(second) - 1
        assert np.max(np.abs(hit - cold)) == 0.0
        lengths.clear()
        np.testing.assert_array_equal(prefill(second, cache)[0], cold)
        assert not lengths
        if backend == "mlx":
            # Compare every cursor against a fresh replay with the same
            # explicit boundary. A cold prompt now crosses prior turns.
            _, state, _, _ = model.prefill_prompt(
                second,
                prompt_cache=PromptCache(),
                checkpoint_prefix=len(first),
                chunk_size=16,
            )
        for key, x in state.cache.items():
            y = restored.cache[key]
            if backend == "mlx":
                assert mx.array_equal(x, y).item()
            else:
                assert x.equal(y)
        for temp in (0.0, 0.8):
            opts = {"temp": temp, "seed": 42, "min_p": 0.07, "chunk_size": 16}
            warm = list(model.generate(second, 8, prompt_cache=cache, **opts))
            assert model.stats.cached_tokens == len(second)
            assert warm == list(model.generate(second, 8, **opts))
            if variant:
                assert model.stats.proposed >= 3


@pytest.mark.parametrize("backend", ["mlx", "cuda"])
def test_no_implicit_imports_and_real_cli(backend, tiny):
    if backend == "mlx":
        pytest.importorskip("mlx.core")
    script = """
import sys
from pathlib import Path
root=Path(sys.argv[2])
def audit(event, args):
    if event == "import":
        banned = {"opgraph","mistral_common"}
        banned.add("torch" if sys.argv[1]=="mlx" else "mlx")
        if args[0].split(".")[0] in banned:
            raise AssertionError(args[0])
sys.addaudithook(audit)
if sys.argv[1]=="mlx":
    from runtime_mlx.cli import main
    assert main(["run", str(root), "abc", "--drafter", str(root), "--max-tokens", "6", "--json"]) == 0
    assert "torch" not in sys.modules
else:
    from runtime_cuda.mistral5.model import load_tier
    model=load_tier(root, device="cpu", mtp=root/"mtp_rtr2")
    assert len(list(model.generate([1,65,4],6)))==6
    model.close()
"""
    run = subprocess.run(
        [sys.executable, "-c", script, backend, str(tiny)],
        check=True,
        capture_output=True,
        text=True,
    )
    if backend == "mlx":
        result = json.loads(run.stdout)
        assert result["generation_tokens"] == 6
        assert result["tokens_per_check"] >= 1


@pytest.mark.parametrize(
    "rate", ["rtr2", "rtr2p25", "rtr2p5", "rtr2p75", "rtr3", "rtr3p5", "rtr4"]
)
def test_periodic_packed_bit_windows(rate):
    torch = pytest.importorskip("torch")
    from runtime_cuda.mistral5 import codecs
    from runtime_cuda.mistral5.packed_cuda import _offsets

    shifts = codecs.periodic_k_seq(rate)
    words = 0
    indices = []
    for i in range(128):
        shift = shifts[i % len(shifts)]
        words = (words << shift) | (i % (1 << shift))
        indices.append(words & 4095)
    n = int(128 * codecs.RATES[rate])
    packed = torch.frombuffer(
        bytearray(words.to_bytes(n // 8, "little")), dtype=torch.int32
    )[None]
    assert codecs._indices(packed, rate, 128).tolist() == [indices]
    assert [(words >> k) & 4095 for k in _offsets(rate, 128, "cpu").tolist()] == indices


@pytest.mark.parametrize("width", [128, 768, 3072, 4096])
def test_transform_inverse_and_metal_parity(width):
    torch = pytest.importorskip("torch")
    from runtime_cuda.mistral5 import codecs

    x = torch.randn(2, width, generator=torch.Generator().manual_seed(32))
    y = codecs.rotate(x, 731)
    torch.testing.assert_close(
        codecs.rotate(y, 731, inverse=True), x, rtol=1e-5, atol=2e-6
    )
    if sys.platform == "darwin":
        mx = pytest.importorskip("mlx.core")
        from runtime_mlx.mistral5 import metal_kernels

        actual = metal_kernels.rotate(mx.array(x.numpy()), 731)
        np.testing.assert_allclose(np.array(actual), y.numpy(), rtol=1e-5, atol=2e-6)


@pytest.fixture(params=["mlx", "cuda"])
def scripted(request, text_pack, monkeypatch):
    """Exercise real loaders, tokenizer, cache lookup, streaming and HTTP with scripted logits."""
    if request.param == "mlx":
        pytest.importorskip("mlx.core")
        from runtime_mlx.mistral5 import model as module
    else:
        pytest.importorskip("torch")
        from runtime_cuda.mistral5 import model as module
    for variant, rate in (("mtp_rtr2", "rtr2"), ("mtp_stock", "mxfp4")):
        path = text_pack / variant
        path.mkdir()
        (path / "dense.safetensors").touch()
        (path / "manifest.json").write_text(json.dumps({"experts": {"rate": rate}}))
    tok = Tekken(text_pack)
    calls = []

    class Decoder:
        def __init__(self, path, **kw):
            assert path == text_pack
            self.options = kw

        def generate(self, ids, max_tokens, *, eos_id, prompt_cache, **kwargs):
            calls.append((self.options, ids, max_tokens, kwargs))
            n = 0
            if prompt_cache:
                n, _ = prompt_cache.match(ids)
                prompt_cache.store(ids, Prefix(SimpleNamespace(cache={}), np.zeros(1)))
            answer = "391" if tok.eos not in ids else "401"
            tokens = [
                tok.begin,
                *tok.encode("🎨 γ"),
                tok.end,
                *tok.encode(answer),
                eos_id,
            ][:max_tokens]
            self.stats = GenerationStats(
                prompt_tokens=len(ids), cached_tokens=n, generated=len(tokens)
            )
            yield from tokens

        def close(self):
            pass

    monkeypatch.setattr(module, "load_tier", Decoder)
    return request.param, calls, tok


def test_run_chat_and_reset(text_pack, scripted, monkeypatch, capsys):
    backend, calls, tok = scripted
    main = cli.main if backend == "mlx" else cuda_cli.main
    common = [
        str(text_pack),
        "--preset",
        "24gb",
        "--drafter",
        str(text_pack),
        "--mtp-variant",
        "mtp_stock",
        "--min-p",
        "0.07",
        "--temp",
        "0.5",
        "--seed",
        "75",
        "--reasoning-effort",
        "max",
    ]
    assert main(["run", *common, "-p", "abc", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["text"] == "<think>🎨 γ</think>391"
    options, ids, _, sampling = calls[0]
    assert options["preset"] == "24gb" and options["mtp"] == text_pack / "mtp_stock"
    assert ids == tok.chat("abc", "max")
    assert (sampling["min_p"], sampling["seed"], sampling["temp"]) == (0.07, 75, 0.5)
    prompts = iter(["first", "next", "/reset", "first", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(prompts))
    assert main(["chat", *common, "--stats"]) == 0
    assert calls[1][1] == calls[3][1]
    history = tok.render(calls[2][1])
    assert "391</s>[INST]next" in history and "🎨" not in history
    assert f"cached={len(calls[1][1])}" in capsys.readouterr().err


def test_openai_http_and_streaming(text_pack, scripted):
    from runtime_cuda.server import Engine as CUDAEngine

    backend, calls, tok = scripted
    args = cli.build_parser().parse_args(
        [
            "serve",
            str(text_pack),
            "--device",
            backend,
            "--prompt-cache",
            "4",
            "--drafter",
            str(text_pack),
            "--ui",
        ]
    )
    engine_cls = server.Engine if backend == "mlx" else CUDAEngine
    with closing(engine_cls(args)) as engine:
        handler = server.make_handler(engine, "nano", ui=True)
        with server.BoundedHTTPServer(("127.0.0.1", 0), handler) as httpd:
            url = f"http://127.0.0.1:{httpd.server_port}"
            thread = threading.Thread(
                target=httpd.serve_forever, kwargs={"poll_interval": 0.01}
            )
            thread.start()

            def post(**kw):
                req = urllib.request.Request(
                    url + "/v1/chat/completions",
                    data=json.dumps(kw).encode(),
                    headers={"Content-Type": "application/json"},
                )
                return urllib.request.urlopen(req, timeout=10)

            try:
                for route in ("/", "/health", "/v1/models"):
                    with urllib.request.urlopen(url + route, timeout=10) as r:
                        if route == "/":
                            assert r.read() == server.UI_PAGE.read_bytes()
                        elif route == "/health":
                            assert json.load(r) == {"status": "ok"}
                        else:
                            assert json.load(r)["data"][0]["id"] == "nano"
                with post(
                    messages=FIRST,
                    stream=False,
                    reasoning_effort="medium",
                    min_p=0.1,
                    temperature=0.6,
                    seed=33,
                    max_completion_tokens=44,
                    max_tokens=2,
                ) as r:
                    one = json.load(r)
                assert one["choices"][0]["message"] == {
                    "role": "assistant",
                    "reasoning_content": "🎨 γ",
                    "content": "391",
                }
                assert one["choices"][0]["finish_reason"] == "stop"
                assert one["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
                options, ids, limit, sampling = calls[-1]
                assert options["mtp"] == text_pack / "mtp_rtr2"
                assert ids == tok.chat(FIRST, "high") and limit == 44
                assert (sampling["min_p"], sampling["seed"], sampling["temp"]) == (
                    0.1,
                    33,
                    0.6,
                )
                with post(
                    messages=SECOND,
                    stream=True,
                    reasoning_effort="high",
                    max_tokens=34,
                    stream_options={"include_usage": True},
                ) as r:
                    assert r.headers.get_content_type() == "text/event-stream"
                    lines = [
                        line[6:].strip() for line in r if line.startswith(b"data: ")
                    ]
                assert lines.pop() == b"[DONE]"
                events = [json.loads(line) for line in lines]
                assert events[-1]["usage"]["prompt_tokens_details"][
                    "cached_tokens"
                ] == len(ids)
                assert calls[-1][2] == 34
                deltas = [c["delta"] for e in events for c in e["choices"]]
                assert "".join(d.get("reasoning_content", "") for d in deltas) == "🎨 γ"
                assert "".join(d.get("content", "") for d in deltas) == "401"
                with post(messages=SECOND, cache_prompt=False, max_tokens=2) as r:
                    answer = json.load(r)
                assert answer["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
                assert answer["choices"][0]["finish_reason"] == "length"
                for invalid in (
                    {"max_tokens": 0},
                    {"min_p": 1.1},
                    {"seed": False},
                    {"temperature": -1},
                    {"reasoning_effort": "bad"},
                ):
                    with pytest.raises(urllib.error.HTTPError) as exc:
                        post(messages=FIRST, **invalid)
                    assert exc.value.code == 400
            finally:
                httpd.shutdown()
                thread.join()


def test_vision_grid_and_placeholder_order(text_pack):
    Image = pytest.importorskip("PIL.Image")

    from runtime_mlx.mistral5.vision import prepare_image
    from runtime_mlx.vision_common import IMAGE_PLACEHOLDER

    config = {
        "patch_size": 14,
        "spatial_merge_size": 2,
        "max_image_size": 1540,
        "image_token_id": 10,
        "image_break_token_id": 12,
        "image_end_token_id": 13,
    }
    ids, image = prepare_image(Image.new("RGB", (55, 34)), config)
    assert ids == [10, 10, 12, 10, 10, 13]
    assert image.shape == (1, 3, 56, 56)
    tok = Tekken(text_pack)
    tokens = tok.chat(IMAGE_PLACEHOLDER + "Describe", image_tokens=[ids])
    assert tokens[tokens.index(3) + 1 :][:6] == ids
    with pytest.raises(ValueError, match="Remote clients"):
        prepare_image("image.png", config, public_only=True)


@pytest.mark.skipif(
    not os.getenv("LAMQ_NANO_WEIGHTS"),
    reason="requires a local Nano tier and draft bundle",
)
def test_full_tier_metal_roundtrip():
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.mistral5.model import load_tier

    root = Path(os.environ["LAMQ_NANO_WEIGHTS"])
    tok = Tekken(root / "32GB")
    first = tok.chat("What is 17 * 23? Reply with just the integer.")
    assert first == [
        1,
        36,
        3745,
        69242,
        1322,
        7435,
        1719,
        1449,
        1557,
        1418,
        2358,
        23665,
        37,
        3,
        14603,
        1460,
        1032,
        2098,
        1549,
        1032,
        2362,
        1063,
        110870,
        1724,
        3827,
        1327,
        13956,
        1046,
        4,
    ]
    second = tok.chat(
        [
            {
                "role": "user",
                "content": "What is 17 * 23? Reply with just the integer.",
            },
            *SECOND[-2:],
        ]
    )
    cache = PromptCache()
    with load_tier(root / "32GB", mtp=root / "mtp/mtp_rtr2") as model:
        result = tok.parse(
            model.generate(first, 512, eos_id=tok.eos, prompt_cache=cache)
        )
        assert result.final == "391" and result.thinking
        logits, cold = model.prefill(second, last_only=True)
        h, warm, draft, n = model.prefill_prompt(second, prompt_cache=cache)
        assert n == len(first) and draft.position == len(second) - 1
        assert mx.max(mx.abs(model.logits(h) - logits)).item() == 0.0
        assert len([k for k in cold.cache if k.endswith("window")]) == 32
        assert len([k for k in cold.cache if k.endswith(".attention.k")]) == 8
        for k, v in cold.cache.items():
            assert mx.array_equal(v, warm.cache[k]).item()
        options = {"max_tokens": 64, "eos_id": tok.eos}
        assert list(model.generate(second, prompt_cache=cache, **options)) == list(
            model.generate(second, **options)
        )


def test_packed_cross_backend_and_drafter_parity(tiny):
    pytest.importorskip("mlx.core")
    from runtime_cuda.mistral5.cuda_graph import FastDecodeEngine
    from runtime_cuda.mistral5.model import load_tier as load_cuda
    from runtime_mlx.mistral5.model import load_tier as load_mlx

    prompt = Tekken(tiny).chat("17*23")
    with load_mlx(tiny) as target:
        logits = np.array(target.prefill(prompt, last_only=True)[0])
        expected = list(target.generate(prompt, 10))
    for variant in VARIANTS:
        with (
            load_mlx(tiny, mtp=tiny / variant) as mlx,
            closing(
                load_cuda(tiny, device="cpu", mtp=tiny / variant, mtp_variant=variant)
            ) as cuda,
        ):
            baseline = FastDecodeEngine(cuda.model, 100).start([prompt])
            np.testing.assert_allclose(logits[:, 0], baseline.numpy(), atol=1e-5)
            assert list(mlx.generate(prompt, 10)) == expected
            assert list(cuda.generate(prompt, 10)) == expected


def test_pixtral_companion_and_image_cache_bypass(tiny):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    from runtime_cuda.mistral5.model import load_tier as load_cuda

    c = {
        "patch_size": 2,
        "spatial_merge_size": 2,
        "max_image_size": 64,
        "num_attention_heads": 2,
        "num_hidden_layers": 1,
        "image_token_id": 10,
        "image_break_token_id": 12,
        "image_end_token_id": 13,
    }
    directory = tiny / "bf16"
    directory.mkdir()
    (directory / "manifest.json").write_text(
        json.dumps({"variant": "bf16", "config": c})
    )
    tensors = {}
    rng = torch.Generator().manual_seed(43)

    def weight(name, *shape):
        w = (
            torch.randn(*shape, generator=rng) * 0.1
            if len(shape) > 1
            else torch.ones(*shape)
        )
        tensors[name + ".weight"] = w.bfloat16()

    weight("vision_encoder.patch_conv", 16, 3, 2, 2)
    weight("vision_encoder.ln_pre", 16)
    p = "vision_encoder.transformer.layers.0."
    for norm in ("attention_norm", "ffn_norm"):
        weight(p + norm, 16)
    for proj in ("wq", "wk", "wv", "wo"):
        weight(p + "attention." + proj, 16, 16)
    for proj in ("w1", "w2", "w3"):
        weight(p + "feed_forward." + proj, 16, 16)
    weight("pre_mm_projector_norm", 16)
    weight("patch_merger.merging_layer", 16, 64)
    weight("vision_language_adapter.w_in", 32, 16)
    weight("vision_language_adapter.w_out", 32, 32)
    save_file(tensors, directory / "vision.safetensors")
    ids = [1, 3, 10, 10, 13, 66, 4]
    pixels = [torch.randn(1, 3, 4, 8, generator=rng).numpy()]
    cache = PromptCache()
    with closing(load_cuda(tiny, device="cpu", vision=directory)) as model:
        image = model.image_prompt(ids, pixels).float().numpy()
        assert image.shape == (1, 7, 32)
        assert len(list(model.generate(ids, 2, prompt_cache=cache, image=pixels))) == 2
        assert not cache.entries
    if sys.platform == "darwin":
        mx = pytest.importorskip("mlx.core")
        from runtime_mlx.mistral5.model import load_tier

        with load_tier(tiny, vision=directory, vision_mode="stream") as model:
            actual = np.array(model.image_prompt(ids, pixels).astype(mx.float32))
            np.testing.assert_allclose(actual, image, atol=0.01)
            assert (
                len(list(model.generate(ids, 2, prompt_cache=cache, image=pixels))) == 2
            )
            assert not cache.entries


def test_min_p_and_speculative_rejection():
    torch = pytest.importorskip("torch")
    from random import Random

    from runtime_cuda.mistral5.mtp import probabilities, reject_sample

    assert probabilities(torch.tensor([1.0, 0.0, -5.0]), min_p=0.5).tolist() == [
        1.0,
        0.0,
        0.0,
    ]
    q = torch.eye(3) * 10
    p = q[[0, 2, 2, 1]]
    for temperature in (0, 1):
        assert reject_sample(
            p, q, [0, 1, 2], Random(0), temperature=temperature, min_p=0.5
        ) == [0, 2]
    if sys.platform == "darwin":
        mx = pytest.importorskip("mlx.core")
        from runtime_mlx.mistral5.model import probabilities, verify_proposals

        assert probabilities(mx.array([1.0, 0.0, -5.0]), 1.0, 0.5).tolist() == [
            1.0,
            0.0,
            0.0,
        ]
        accepted, extra = verify_proposals(
            mx.array(p.numpy() / 10),
            mx.array(q.numpy() / 10),
            [0, 1, 2],
            mx.full((3,), 0.2),
        )
        assert (accepted.item(), extra.item()) == (1, 2)
