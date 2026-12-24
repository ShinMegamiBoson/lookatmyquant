"""Inspect model files without pulling weights into the Hub cache."""
from __future__ import annotations

import json
from pathlib import Path

from runtime_mlx.gemma4 import DRAFTER_VARIANTS as G4_DRAFTER_VARIANTS
from runtime_mlx.gemma4 import FORMAT as G4_FORMAT
from runtime_mlx.mistral5 import FORMATS as NANO_FORMATS
from runtime_mlx.vision_common import DEFAULT_VISION_VARIANT, _normalize_vision_variant

from .downloads import hub_request, resolve_with_hub_cache
from .inkling.stacked.presets import stacked_metadata
from .qwen4.inspection import inspect_qwen4_files

INKLING_SPLITS = ("inkling2-split-v1", "inkling2-split-v2")


def inspect_pack(path_or_repo: str | Path, *, revision: str | None = None) -> dict | None:
    """Read small JSON files and use the same commit for file sizes and router names."""
    directory = Path(path_or_repo).expanduser()
    selected = None
    if ":" in str(path_or_repo) and not directory.exists():
        path_or_repo, token = str(path_or_repo).rsplit(":", 1)
        selected = token if token in G4_DRAFTER_VARIANTS else _normalize_vision_variant(token)
        if selected is None:
            raise ValueError(f"Unknown companion variant {token!r}")
        directory = Path(path_or_repo).expanduser() / selected
    weight_name = None
    if directory.is_file() and directory.suffix == ".safetensors":
        weight_name, directory = directory.name, directory.parent
    repo = None
    if not directory.exists():
        repo, revision = hub_request(path_or_repo, revision)
        if repo.count("/") != 1 or repo.startswith((".", "/", "~")):
            return None
        from huggingface_hub import snapshot_download

        def metadata(patterns):
            return Path(resolve_with_hub_cache(
                repo, lambda source: snapshot_download(repo_id=source, revision=revision, allow_patterns=patterns),
                revision=revision, allow_patterns=patterns,
            ))

        if selected:
            directory = metadata([f"{selected}/manifest.json"]) / selected
        else:
            patterns = ["manifest.json", "config.json", "split.json", "ple_ngram_meta.json"]
            directory = metadata(patterns)
            if not any((directory / filename).is_file() for filename in patterns):
                variant = DEFAULT_VISION_VARIANT
                candidate = metadata([f"{variant}/manifest.json"]) / variant
                if (candidate / "manifest.json").is_file():
                    directory = candidate
    elif revision is not None:
        raise ValueError("A revision applies only to a Hugging Face repository")
    if not directory.is_dir():
        return None
    if not (directory / "manifest.json").is_file() and (directory / "bf16" / "manifest.json").is_file():
        directory = directory / "bf16"

    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    fmt = manifest.get("format")
    if fmt == G4_FORMAT:
        if "variants" in manifest:
            return {"format": fmt, "variants": list(manifest["variants"])}
        config = manifest.get("config", {})
        return {
            "format": fmt, "tier": manifest.get("tier"), "spine": manifest.get("spine"),
            "variant": manifest.get("variant", selected), "hidden_size": config.get("hidden_size"),
            "num_hidden_layers": len(config.get("layer_types", [])) or config.get("num_hidden_layers"),
            "vocab_size": config.get("vocab_size"), "context_length": config.get("max_position_embeddings"),
            "num_experts": config.get("num_experts"), "expert_bytes": manifest.get("expert_bytes"),
            "packed_bytes": sum(f["bytes"] for f in manifest.get("files", {}).values()),
            "resident_bytes": manifest.get("resident_weight_bytes"), "presets": list(manifest.get("presets", {})),
        }
    if fmt in NANO_FORMATS:
        if "variants" in manifest:
            return {"format": fmt, "variants": list(manifest["variants"])}
        params_path = directory / "params.json"
        if repo is not None and not params_path.is_file():
            params_path = metadata(["params.json"]) / "params.json"
        params = json.loads(params_path.read_bytes()) if params_path.is_file() else {}
        return {
            "format": fmt, "tier": manifest.get("tier"), "hidden_size": params.get("dim"),
            "vocab_size": params.get("vocab_size"), "context_length": params.get("max_position_embeddings"),
            "packed_bytes": manifest.get("disk_bytes"), "resident_bytes": manifest.get("resident_bytes"),
            "presets": list(manifest.get("presets", {})), "companions": list(manifest.get("companions", {})),
        }
    split_path = directory / "split.json"
    split = json.loads(split_path.read_text()) if split_path.is_file() else {}
    is_split = split.get("format") in INKLING_SPLITS
    if fmt in ("inkling2-dspark-4bit-v1", "qwen4-drafter-nvfp4r-1"):
        return {**manifest, "path": str(directory)}
    if not fmt and not is_split and (directory / "ple_ngram_meta.json").is_file():
        meta = json.loads((directory / "ple_ngram_meta.json").read_text())
        if meta.get("format") == "bf16_sharded":
            return {**meta, "path": str(directory)}
    if fmt and not fmt.startswith(("inkling2-packed", "inkling-stacked", "qwen4-")):
        return None
    if not fmt and (directory / "artifact.json").is_file():
        return None

    files = {f.name: f.stat().st_size for f in directory.iterdir() if f.is_file()}
    api = None
    if repo is not None and fmt not in ("qwen4-vision-1", "qwen4-mtp-1"):
        from huggingface_hub import HfApi, constants

        if not constants.HF_HUB_OFFLINE:
            api = HfApi()
            listing = api.model_info(repo, revision=directory.name, files_metadata=True)
            files = {f.rfilename: f.size for f in listing.siblings if "/" not in f.rfilename}

    if (not fmt and is_split) or (fmt or "").startswith(("inkling2-packed", "inkling-stacked")):
        return _inspect_inkling(directory, manifest, split, files)
    return inspect_qwen4_files(directory, manifest, weight_name, files, api, repo)


def _inspect_inkling(directory, manifest, split, files):
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    raw = manifest.get("model_config", {})
    text = {**raw.get("text_config", raw), **config.get("text_config", config)}
    fmt = manifest.get("format") or split["format"]
    stacked = fmt.startswith("inkling-stacked")
    info = {
        "path": str(directory),
        "format": "inkling-stacked-mac-v1" if stacked else "inkling2-packed",
        "manifest_format": fmt,
        "architectures": config.get("architectures"),
        "model_type": text.get("model_type") or config.get("model_type"),
        "hidden_size": text.get("hidden_size"),
        "num_hidden_layers": text.get("num_hidden_layers"),
        "vocab_size": text.get("vocab_size"),
        "n_routed_experts": text.get("n_routed_experts", text.get("num_experts")),
        "loop_passes": text.get("loop_config", {}).get("num_passes", text.get("loop_passes")),
        "separate_lm_head": True,
    }
    if stacked:
        info.update(stacked_metadata(directory, manifest, files=files))
    else:
        info["packed_bytes"] = sum(size for name, size in files.items() if name != "README.md")
        for key in ("packed_text_gb", "steering_tensors", "luts"):
            info[key] = manifest.get(key)
    if split:
        info["split_format"] = split.get("format")
        for key in ("kept_experts", "cold_experts", "kept_bytes", "cold_bytes"):
            info[key] = split.get(key)
        info["has_l18_memory"] = split.get("l18") is not None
        info["has_dual_routers"] = split.get("dual_routers") is not None
    return info
