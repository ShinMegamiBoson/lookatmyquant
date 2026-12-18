"""Read and validate an assembled tier and its companion tensors."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from runtime_mlx.mistral5.layout import validate_affine, validate_books, validate_layers

from . import codecs as codec
from .arch import Mistral5NanoConfig

TOKENIZER = ("tekken.json", "params.json", "LICENSE.md")


def read_json(path):
    return json.loads(Path(path).read_text())


def config(hf):
    return Mistral5NanoConfig.from_params_json(Path(hf) / "params.json")


def sha256(path):
    with Path(path).open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def check_file(path, expected):
    if path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
        raise ValueError(f"size or SHA-256 mismatch for {path}")


def load_pt(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def expert_path(i):
    return f"experts_layer_{i:02d}.bin"


def raw(tensor):
    return memoryview(
        tensor.detach().contiguous().cpu().view(torch.uint8).numpy()
    ).cast("B")


def packed_matrix(data, name, meta, device):
    fields = ("codes", "scales")
    if meta["rate"] == "q4_g64":
        fields += ("biases",)
        if any(name + "." + k not in data for k in fields):
            raise ValueError(f"incomplete q4_g64 matrix {name}")
        validate_affine(
            name,
            meta,
            *(data[name + "." + k] for k in fields),
            torch.int32,
            torch.bfloat16,
        )
    return dict(meta, **{k: data[name + "." + k].to(device) for k in fields})


def verify_tier(root, manifest=None, *, defer_expert_hashes=False):
    root = Path(root)
    if manifest is None:
        manifest = read_json(root / "manifest.json")
    c = config(root)
    layers = c.moe_indices
    sizes = validate_layers(manifest, c, layers, codec.expert_bytes)
    files = manifest["files"]
    required = {
        "codebooks.pt",
        "spine.safetensors",
        "embed_bf16/embed.bin",
        *TOKENIZER,
        *(expert_path(i) for i in layers),
    }
    if required != set(files):
        raise ValueError("incomplete file inventory")
    for name, stat in files.items():
        if not (defer_expert_hashes and name.startswith("experts_layer_")):
            check_file(root / name, stat)
    if sizes is not None:
        validate_books(load_pt(root / "codebooks.pt"))
        data = load_file(root / "spine.safetensors")
        for name, meta in manifest["spine"]["matrices"].items():
            packed_matrix(data, name, meta, "cpu")
    for i in layers:
        layer = manifest["layers"][str(i)]
        if sizes is not None:
            expected = sum(sizes[r] for r in layer["expert_rate_ids"])
        else:
            expected = c.experts * codec.expert_bytes(
                c.latent, c.expert_hidden, layer["rate"]
            )
        if files[expert_path(i)]["bytes"] != expected:
            raise ValueError("invalid layer rate or length")
    if files["embed_bf16/embed.bin"]["bytes"] != 2 * c.vocab_size * c.dim:
        raise ValueError("incorrect embedding length")
    expert_bytes = sum(files[expert_path(i)]["bytes"] for i in layers)
    resident = (
        expert_bytes
        + files["spine.safetensors"]["bytes"]
        + files["codebooks.pt"]["bytes"]
        + (manifest.get("expert_index_bytes", 0) if sizes is not None else 0)
    )
    disk = (
        sum(f["bytes"] for f in files.values())
        + (root / "manifest.json").stat().st_size
    )
    if (
        resident != manifest["resident_bytes"]
        or expert_bytes != manifest["expert_bytes"]
        or disk != manifest["disk_bytes"]
        or expert_bytes > manifest["expert_budget_bytes"]
    ):
        raise ValueError("tier totals or budget mismatch")
    return manifest
