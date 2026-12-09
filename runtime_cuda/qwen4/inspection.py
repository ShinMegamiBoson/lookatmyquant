"""Inspect a Qwen4 pack from its JSON, file sizes and steering tensor names."""

from __future__ import annotations

import json
from pathlib import Path

from .codec import SplitRouters, local_ple_table_meta


def _split_modes(directory, manifest, files, api, repo):
    if "steering.safetensors" not in files:
        return list(manifest.get("router_modes") or [])
    steering = directory / "steering.safetensors"
    if steering.is_file():
        with steering.open("rb") as source:
            header_bytes = int.from_bytes(source.read(8), "little")
            if not 2 <= header_bytes <= min(files[steering.name] - 8, 100_000_000):
                raise ValueError(f"Invalid safetensors header length in {steering}")
            tensors = json.loads(source.read(header_bytes))
    else:
        tensors = api.parse_safetensors_file_metadata(repo, steering.name, revision=directory.name).tensors
    return SplitRouters(tensors, manifest, num_layers=manifest.get("num_layers", 0)).modes


def _fact_table_info(directory, files, manifest, remote_listing):
    if remote_listing:
        meta_file = directory / "ple_ngram_meta.json"
        meta = json.loads(meta_file.read_text()) if meta_file.is_file() else None
        if meta is not None and "ple_ngram.bin" not in files and not any(s in files for s in meta.get("shards", ())):
            meta = None
    else:
        meta = local_ple_table_meta(directory)
    if meta is None:
        mode = "full 16-bit BF16 (external)" if manifest.get("ple_table_repo") else "none"
        # A compact size recorded in a repack's manifest does not describe the external table.
        return {"ple_table_mode": mode, "ple_gb": None}
    if meta.get("format") == "bf16_sharded":
        nbytes = meta.get("total_bytes")
        if nbytes is None:
            nbytes = sum(files.get(name, 0) for name in meta["shards"])
        return {"ple_table_mode": "full 16-bit BF16 (local)", "ple_gb": nbytes / 1e9}
    size = manifest.get("ple_gb")
    if size is None:
        size = sum(n for name, n in files.items() if name.startswith("ple_ngram")) / 1e9
    return {"ple_table_mode": "compact compressed (local)", "ple_gb": size}


def inspect_qwen4(path_or_repo: str | Path, *, revision: str | None = None) -> dict | None:
    """Return Qwen4 metadata, or None for a different model family.

    For Hub packs, fetch only small JSON files from the model's own repository.
    File sizes come from the repository listing and router names from a header.
    """
    directory = Path(path_or_repo).expanduser()
    repo = None
    if not directory.exists():
        repo = str(path_or_repo)
        if repo.count("/") != 1 or repo.startswith((".", "/", "~")):
            return None
        from huggingface_hub import snapshot_download

        directory = Path(snapshot_download(repo_id=repo, revision=revision, allow_patterns=[
            "manifest.json", "config.json", "ple_ngram_meta.json",
        ]))
    elif revision is not None:
        raise ValueError("A revision applies only to a Hugging Face repository")
    if not directory.is_dir():
        return None

    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    fmt = manifest.get("format")
    if fmt and not fmt.startswith("qwen4-packed"):
        return None
    if not fmt and (directory / "artifact.json").is_file():
        return None

    files = {f.name: f.stat().st_size for f in directory.iterdir() if f.is_file()}
    api = None
    if repo is not None:
        from huggingface_hub import HfApi, constants

        if not constants.HF_HUB_OFFLINE:
            api = HfApi()
            listing = api.model_info(repo, revision=directory.name, files_metadata=True)
            files = {f.rfilename: f.size for f in listing.siblings if "/" not in f.rfilename}

    if not fmt or fmt.endswith("-split"):
        modes = _split_modes(directory, manifest, files, api, repo)
        if not fmt:
            if not modes:
                return None
            fmt = "qwen4-packed-1-split"

    config_path = directory / "config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    text_cfg = config.get("text_config", config)
    info = {
        **manifest,
        "path": str(directory),
        "format": fmt,
        "manifest_format": fmt,
        "flash_tables_gb": manifest.get("flash_tables_gb"),
        "total_weights_gb": manifest.get("total_weights_gb"),
        "router_modes": manifest.get("router_modes"),
        "default_router_mode": manifest.get("default_router_mode"),
        "architectures": config.get("architectures"),
        "model_type": text_cfg.get("model_type") or config.get("model_type"),
        "hidden_size": text_cfg.get("hidden_size"),
        "num_hidden_layers": text_cfg.get("num_hidden_layers"),
        "vocab_size": text_cfg.get("vocab_size"),
        "packed_bytes": sum(n for name, n in files.items() if name != "README.md"),
        "separate_lm_head": True,
    }
    # Packed embeddings and PLE tables are disk lookups, outside the hot layers and head.
    if info.get("ram_weights_gb") is None:
        hot_bytes = manifest.get("gpu_weight_bytes")
        if hot_bytes is None:
            hot_bytes = sum(n for name, n in files.items()
                            if name in ("head_packed.safetensors", "steering.safetensors", "luts.safetensors")
                            or (name.startswith("layer_") and name.endswith("_packed.safetensors")))
        info["ram_weights_gb"] = hot_bytes / 1e9
    if fmt.endswith("-split"):
        info["router_modes"] = modes
        if info.get("cold_experts_gb") is None:
            info["cold_experts_gb"] = sum(n for name, n in files.items() if name.endswith("_cold.bin")) / 1e9

    info.update(_fact_table_info(directory, files, manifest, remote_listing=api is not None))
    return info
