"""Offline v1 fixture with aligned mixed-rate records and an actual tokenizer."""

import hashlib
import json
import struct

import numpy as np
import pytest
from tokenizers import Tokenizer, decoders, models

from runtime_mlx.gemma4 import (
    DRAFTER_VARIANTS,
    FORMAT,
    FULL,
    PERIODS,
    PRESETS,
    SLIDING,
    VISION_VARIANTS,
)
from runtime_mlx.gemma4.layout import layout

CONFIG = {
    "hidden_size": 64,
    "head_dim": 16,
    "global_head_dim": 32,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_global_key_value_heads": 1,
    "intermediate_size": 64,
    "moe_intermediate_size": 64,
    "num_experts": 128,
    "top_k_experts": 8,
    "sliding_window": 5,
    "layer_types": [SLIDING, FULL],
    "vocab_size": 256,
    "max_position_embeddings": 32768,
    "rms_norm_eps": 1e-6,
    "final_logit_softcapping": 30.0,
}

TAGS = {
    0: "<pad>",
    1: "<eos>",
    2: "<bos>",
    48: "<|tool_call>",
    49: "<tool_call|>",
    50: "<|tool_response>",
    51: "<tool_response|>",
    52: '<|"|>',
    53: "<|tool>",
    54: "<tool|>",
    98: "<|think|>",
    100: "<|channel>",
    101: "<channel|>",
    105: "<|turn>",
    106: "<turn|>",
    107: "<|image|>",
    108: "<|image>",
    109: "<image|>",
}


def bf(x):
    bits = np.asarray(x, "<f4").view("<u4")
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")


def _tokenizer(dest):
    chars = iter("\n\t" + "".join(map(chr, range(32, 127))) + "🎵é")
    vocab = {
        TAGS[i] if i in TAGS else next(chars, f"<extra{i}>"): i for i in range(256)
    }
    tok = Tokenizer(models.BPE(vocab, [], unk_token="<pad>"))
    tok.decoder = decoders.Fuse()
    tok.add_special_tokens(list(TAGS.values()))
    tok.save(str(dest / "tokenizer.json"))


def _save(dest, tensors, packed, config, **extra):
    dest.mkdir(parents=True, exist_ok=True)
    raw = bytearray()
    header = {}
    for name, value in tensors.items():
        kind = {
            "<u2": "BF16",
            "|u1": "U8",
            "<f2": "F16",
            "<f4": "F32",
            "<u4": "U32",
            "<i4": "I32",
        }[value.dtype.str]
        start = len(raw)
        raw.extend(value.tobytes())
        header[name] = {
            "shape": value.shape,
            "dtype": kind,
            "data_offsets": [start, len(raw)],
        }
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    (dest / "weights.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + raw)
    files = {
        str(p.relative_to(dest)): {
            "bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        for p in dest.rglob("*")
        if p.suffix in (".bin", ".safetensors")
    }
    meta = {
        "format": FORMAT,
        "config": config,
        "packed": packed,
        "files": files,
        **extra,
    }
    (dest / "manifest.json").write_text(json.dumps(meta))


def make_pack(root, spine="lm6"):
    rng = np.random.default_rng(21)
    dest = root / "tiers" / spine
    dest.mkdir(parents=True)
    _tokenizer(dest)
    (dest / "embed_bf16").mkdir()
    (dest / "embed_bf16/embed.bin").write_bytes(
        bf(rng.normal(0, 0.1, (256, 64))).tobytes()
    )
    (dest / "experts").mkdir()
    experts = []
    tables = {
        "table." + r: rng.normal(size=4096).astype("f2").astype("f") for r in PERIODS
    }
    for i in range(2):
        layer = []
        with (dest / f"experts/{i}.bin").open("wb") as f:
            for e in range(128):
                rate = tuple(PERIODS)[e % len(PERIODS)]
                parts, n = layout(64, 64, rate)
                layer.append({"rate": rate, "offset": f.tell(), "bytes": n})
                rec = bytearray(n)
                for off, size, dt, shape in parts:
                    if dt == "F16":
                        rec[off : off + size] = (
                            rng.uniform(0.03, 0.1, shape).astype("f2").tobytes()
                        )
                    else:
                        rec[off : off + size] = rng.bytes(size)
                f.write(rec)
        experts.append(layer)

    def matrix(name, m, n, rate):
        if rate == "bf16":
            tensors[name] = bf(rng.normal(0, 0.11, (m, n)))
            return
        p = packed[name] = {"shape": [m, n], "rate": rate}
        if rate == "q4_g64":
            tensors[name + ".codes"] = np.frombuffer(
                rng.bytes(m * n // 2), "u4"
            ).reshape(m, n // 8)
            tensors[name + ".scales"] = bf(np.full((m, n // 64), 0.015625))
            tensors[name + ".biases"] = bf(np.full((m, n // 64), -0.125))
            return
        p["seed"] = 0
        tensors[name + ".scales"] = rng.uniform(0.04, 0.09, m).astype("f2")
        if rate in PERIODS:
            tensors["table." + rate] = tables["table." + rate]
            tensors[name + ".codes"] = np.frombuffer(
                rng.bytes(m * n // 4), "i4"
            ).reshape(m, n // 16)
        else:
            bits = int(rate[-1])
            tensors["table." + rate] = np.linspace(-2, 2, 1 << bits, dtype="f")
            tensors[name + ".codes"] = np.frombuffer(
                rng.bytes(m * n * bits // 8), "u1"
            ).reshape(m, -1)

    for variant in (None, *DRAFTER_VARIANTS):
        tensors, packed = {}, {}
        dense = (
            spine
            if not variant
            else "bf16"
            if variant == "assistant_bf16"
            else "q4_g64"
        )
        mlp = "q4_g64" if dense == "lm6" else dense
        config = CONFIG.copy()
        if variant:
            config.update(
                layer_types=[SLIDING] * 3 + [FULL], final_logit_softcapping=None
            )
            matrix("pre_projection.weight", 64, 128, dense)
            matrix("post_projection.weight", 64, 64, dense)
        for i, kind in enumerate(config["layer_types"]):
            p = f"layers.{i}."
            tensors[p + "layer_scalar"] = bf([0.875 + 0.03125 * i])
            for name in (
                "input",
                "post_attention",
                "pre_feedforward",
                "post_feedforward",
            ):
                tensors[p + name + "_layernorm.weight"] = bf(rng.uniform(0.5, 1.5, 64))
            dim = 16 if kind == SLIDING else 32
            tensors[p + "self_attn.q_norm.weight"] = bf(np.ones(dim))
            matrix(p + "self_attn.q_proj.weight", dim * 4, 64, dense)
            matrix(p + "self_attn.o_proj.weight", 64, dim * 4, dense)
            for proj in ("up", "gate", "down"):
                matrix(p + f"mlp.{proj}_proj.weight", 64, 64, mlp)
            if variant:
                continue
            for name in (
                "post_feedforward_layernorm_1",
                "pre_feedforward_layernorm_2",
                "post_feedforward_layernorm_2",
            ):
                tensors[p + name + ".weight"] = bf(np.ones(64))
            tensors[p + "self_attn.k_norm.weight"] = bf(np.ones(dim))
            matrix(p + "self_attn.k_proj.weight", 32, 64, dense)
            if kind == SLIDING:
                matrix(p + "self_attn.v_proj.weight", 32, 64, dense)
            matrix(p + "router.proj.weight", 128, 64, "bf16")
            tensors[p + "router.scale"] = bf(np.ones(64))
            tensors[p + "router.per_expert_scale"] = bf(rng.uniform(0.5, 1.5, 128))
        tensors["norm.weight"] = bf(np.ones(64))
        matrix("lm_head.weight", 256, 64, "lm6" if dense == "q4_g64" else dense)
        if variant:
            _save(root / "shared/assistant_packed" / variant, tensors, packed, config)
        else:
            total = sum(rec["bytes"] for layer in experts for rec in layer)
            _save(
                dest,
                {**tensors, **tables},
                packed,
                config,
                experts=experts,
                expert_bytes=total,
                tier="mini",
                spine=spine,
                presets={
                    key: {"expert_cache_bytes": total if key == "all" else 90000}
                    for key in PRESETS
                },
            )
    for variant, rate in zip(
        VISION_VARIANTS, ("bf16", "lm6", "lm4", "rtr2"), strict=True
    ):
        tensors, packed = {}, {}
        config = {
            "num_hidden_layers": 1,
            "hidden_size": 32,
            "patch_size": 4,
            "pooling_kernel_size": 2,
            "head_dim": 16,
            "rope_parameters": {"rope_theta": 100.0},
            "position_embedding_size": 12,
            "standardize": True,
        }
        p = "vision_tower.patch_embedder."
        matrix(p + "input_proj.weight", 32, 48, rate)
        tensors[p + "position_embedding_table"] = bf(rng.normal(size=(2, 12, 32)))
        tensors["vision_tower.std_bias"] = bf(np.zeros(32))
        tensors["vision_tower.std_scale"] = bf(np.ones(32))
        p = "vision_tower.encoder.layers.0."
        for name in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
            tensors[p + name + "_layernorm.weight"] = bf(np.ones(32))
        for key in ("q", "k"):
            tensors[p + "self_attn." + key + "_norm.weight"] = bf(np.ones(16))
        for key in ("q", "k", "v", "o"):
            matrix(p + "self_attn." + key + "_proj.linear.weight", 32, 32, rate)
        for key in ("up", "down", "gate"):
            matrix(p + "mlp." + key + "_proj.linear.weight", 32, 32, rate)
        matrix("embed_vision.embedding_projection.weight", 64, 32, rate)
        _save(
            root / "shared/vision_packed" / variant,
            tensors,
            packed,
            config,
            variant=variant,
        )
    return dest


@pytest.fixture(scope="module", name="pack")
def packed_fixture(tmp_path_factory):
    return make_pack(tmp_path_factory.mktemp("gemma"))


def image_probe():
    return np.random.default_rng(11).random((1, 16, 48), dtype=np.float32), np.stack(
        np.meshgrid(range(4), range(4)), -1
    ).reshape(1, -1, 2)
