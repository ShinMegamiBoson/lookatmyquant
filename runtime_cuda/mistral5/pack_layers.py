"""Read and validate an assembled tier and its companion tensors."""

import hashlib
import json
from pathlib import Path

import torch

from runtime_mlx.mistral5 import FORMAT, MENUS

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
    return dict(
        meta,
        codes=data[name + ".codes"].to(device),
        scales=data[name + ".scales"].to(device),
    )


def verify_tier(root, manifest=None, *, defer_expert_hashes=False):
    root = Path(root)
    if manifest is None:
        manifest = read_json(root / "manifest.json")
    files = manifest["files"]
    if manifest["format"] != FORMAT or manifest["tier"] not in MENUS:
        raise ValueError("unknown Nano tier")
    c = config(root)
    layers = c.moe_indices
    if set(manifest["layers"]) != {str(i) for i in layers}:
        raise ValueError("missing or unexpected layer")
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
    for i in layers:
        rate = manifest["layers"][str(i)]["rate"]
        if rate not in MENUS[manifest["tier"]] or files[expert_path(i)]["bytes"] != (
            c.experts * codec.expert_bytes(c.latent, c.expert_hidden, rate)
        ):
            raise ValueError("invalid layer rate or length")
    if files["embed_bf16/embed.bin"]["bytes"] != 2 * c.vocab_size * c.dim:
        raise ValueError("incorrect embedding length")
    expert_bytes = sum(files[expert_path(i)]["bytes"] for i in layers)
    resident = (
        expert_bytes
        + files["spine.safetensors"]["bytes"]
        + files["codebooks.pt"]["bytes"]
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
