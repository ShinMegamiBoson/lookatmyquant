"""Resolve local and Hub packs without importing either tensor runtime."""

import argparse
import json
import math
import sys
from pathlib import Path

from ..mistral5 import bundle as nano
from . import DRAFTER_VARIANTS, FORMAT, PRESETS, VERIFY_K, VISION_VARIANTS
from .layout import resident_sizes

REPO_PREFIX = "shinmegamiboson/Gemma-4-26B-A4B-LookAtMyQuant-"
ASSISTANT_REPO = REPO_PREFIX + "assistant"
VISION_REPO = REPO_PREFIX + "vision"


class TrackExplicit(argparse.Action):
    """Keep shared CLI defaults while remembering an explicit choice."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, f"_{self.dest}_explicit", True)


def add_args(parser):
    nano.add_args(parser, preset_action=TrackExplicit)
    parser.set_defaults(_preset_explicit=False)
    # Preserve the existing Nano option defaults for every shared command.
    actions = parser._option_string_actions
    preset = actions["--preset"]
    preset.choices = tuple(dict.fromkeys((*preset.choices, "auto", *PRESETS)))
    preset.help = "Expert residency and streaming budget (Gemma 4 defaults to auto)"
    actions["--cache-gb"].help = "Expert cache in decimal GB, overriding --preset"
    actions["--min-p"].help = "Sampling cutoff relative to the most likely token"


def resolve_preset(meta, preset, *, explicit=True, device="mlx", cache_gb=None):
    auto = preset == "auto" or (preset == "all" and not explicit)
    if cache_gb is not None or not auto:
        if preset not in PRESETS:
            raise ValueError(f"invalid Gemma 4 preset {preset!r}")
        return preset

    if device == "mlx":
        import mlx.core as mx

        budget = mx.device_info().get("max_recommended_working_set_size", 0)
        if not budget:
            return "all"
        resident_margin, streaming_margin = 2 << 30, 1536 << 20
    elif str(device).split(":")[0] == "cuda":
        import torch

        if not torch.cuda.is_available():
            return "all"
        budget, _ = torch.cuda.mem_get_info(device)
        resident_margin, streaming_margin = 1536 << 20, 1 << 30
    else:
        return "all"
    weights, resident = resident_sizes(meta)
    if resident + resident_margin <= budget:
        return "all"
    for choice in PRESETS[1:]:
        if (
            weights + meta["presets"][choice]["expert_cache_bytes"] + streaming_margin
            <= budget
        ):
            break
    print(
        f"Gemma 4 selected --preset {choice} to fit memory. Use --preset all to override.",
        file=sys.stderr,
    )
    return choice


def is_gemma4(path):
    file = Path(path) / "manifest.json"
    if not file.is_file():
        return False
    meta = json.loads(file.read_bytes())
    return meta.get("format") == FORMAT and "experts" in meta and "variants" not in meta


def resolve_gemma4(source, revision=None):
    path = Path(source).expanduser()
    if path.exists():
        if not is_gemma4(path):
            return None
        if revision:
            raise ValueError("a revision applies only to a Hub repository")
        return path
    name = str(source)
    if name.count("/") != 1 or name.startswith((".", "/", "~")):
        return None
    probe = nano._download(name, revision=revision, allow_patterns=["manifest.json"])
    if not is_gemma4(probe):
        if name.lower().startswith(REPO_PREFIX.lower()):
            raise ValueError(
                "expected a Gemma 4 text tier, pass companions with --drafter or --vision"
            )
        return None
    path = nano._download(name, revision=revision)
    if not is_gemma4(path):
        raise ValueError("inconsistent Gemma 4 manifest")
    return path


def resolve_session(source, revision=None):
    """Return the session class and resolved path for dedicated runtimes."""
    name = str(source)
    if not name.lower().startswith(nano.REPO_PREFIX.lower()):
        path = resolve_gemma4(source, revision)
        if path is not None:
            from .session import G4Session

            return G4Session, path
    path = nano.resolve_nano(source, revision)
    if path is not None:
        from ..mistral5.session import NanoSession

        return NanoSession, path
    return None, None


def _companion(source, variant, repo, variants):
    name = str(source)
    if name in variants:
        variant, name = name, repo
    elif name in ("auto", "mtp", "assistant"):
        name = repo
    elif ":" in name:
        name, variant = name.rsplit(":", 1)
    if variant not in variants:
        raise ValueError(f"unknown Gemma 4 variant {variant}")
    path = Path(name).expanduser()
    if not path.exists():
        if name.count("/") != 1 or name.startswith((".", "/", "~")):
            raise FileNotFoundError(path)
        path = nano._download(
            name,
            allow_patterns=[
                f"{variant}/manifest.json",
                f"{variant}/weights.safetensors",
            ],
        )
    if (path / variant / "manifest.json").is_file():
        path = path / variant
    meta = json.loads((path / "manifest.json").read_bytes())
    if (
        meta.get("format") != FORMAT
        or "experts" in meta
        or "variants" in meta
        or ("layer_types" in meta["config"]) != (repo == ASSISTANT_REPO)
    ):
        raise ValueError(f"wrong companion type at {path}")
    return path


def resolve_assistant(source, variant=DRAFTER_VARIANTS[0]):
    return _companion(source, variant, ASSISTANT_REPO, DRAFTER_VARIANTS)


def resolve_vision(source, variant=VISION_VARIANTS[0]):
    return _companion(source, variant, VISION_REPO, VISION_VARIANTS)


def load_model(path, args, meta=None):
    preset = getattr(args, "preset", "all")
    gb = getattr(args, "cache_gb", None)
    if gb is not None and (not math.isfinite(gb) or gb < 0):
        raise ValueError("invalid Gemma 4 cache budget")
    preset = resolve_preset(
        meta or json.loads((Path(path) / "manifest.json").read_bytes()),
        preset,
        explicit=getattr(args, "_preset_explicit", hasattr(args, "preset")),
        device=args.device,
        cache_gb=gb,
    )
    if (
        getattr(args, "adapter", None)
        or getattr(args, "global_kv", None)
        or getattr(args, "engine", None) == "native"
    ):
        raise ValueError(
            "Gemma 4 uses its own KV cache, MLX or Triton and does not load adapters"
        )

    def companion(key, folder, variants, resolver):
        source = getattr(args, key, None)
        if source in (None, False, "none"):
            return None
        variant = source if source in variants else variants[0]
        if source in ("auto", "mtp", "assistant", *variants):
            for parent in (path, path.parent, path.parent.parent / "shared"):
                local = parent / folder / variant
                if (local / "manifest.json").is_file():
                    source = local
                    break
        return resolver(source, variant)

    drafter = companion(
        "drafter", "assistant_packed", DRAFTER_VARIANTS, resolve_assistant
    )
    steps = getattr(args, "draft_block_size", None)
    if steps is not None and (not drafter or not 1 <= steps <= VERIFY_K):
        raise ValueError("Gemma 4 requires --drafter and one to four draft steps")
    vision = companion("vision", "vision_packed", VISION_VARIANTS, resolve_vision)
    options = {
        "preset": preset,
        "cache_gb": gb,
        "drafter": drafter,
        "vision": vision,
        "vision_mode": getattr(args, "vision_mode", "auto"),
    }
    if args.device == "mlx":
        from .model import G4RuntimeMLX

        return G4RuntimeMLX(path, **options)
    from runtime_cuda.gemma4 import G4RuntimeCUDA

    return G4RuntimeCUDA(path, device=args.device, **options)
