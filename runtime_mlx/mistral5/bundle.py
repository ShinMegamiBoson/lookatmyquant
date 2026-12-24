"""Resolve Nano manifests, weight snapshots, and optional companions."""

import json
from pathlib import Path

from . import FORMATS, MAC_PRESET, PRESETS, VARIANTS

REPO_PREFIX = "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-"
MTP_REPO = REPO_PREFIX + "mtp"
VISION_REPO = REPO_PREFIX + "vision"


def add_args(parser, *, preset_action="store"):
    parser.add_argument(
        "--preset",
        action=preset_action,
        choices=PRESETS,
        default="all",
        help="Nano expert residency or least-recently-used cache budget",
    )
    parser.add_argument(
        "--cache-gb",
        type=float,
        help="Nano MLX expert cache in decimal GB, overriding --preset (including all)",
    )
    parser.add_argument(
        "--mtp-variant",
        choices=VARIANTS,
        default=VARIANTS[0],
        help="Nano three-step draft companion (default mtp_rtr2)",
    )
    parser.add_argument(
        "--min-p",
        type=float,
        default=0.005,
        help="Nano sampling cutoff relative to the most likely token",
    )


def _download(repo, *, revision=None, allow_patterns=None):
    from huggingface_hub import snapshot_download

    from runtime_cuda.downloads import resolve_with_hub_cache

    return resolve_with_hub_cache(
        repo,
        lambda source: Path(
            snapshot_download(
                repo_id=source,
                revision=revision,
                allow_patterns=allow_patterns,
                ignore_patterns=["README.md", ".gitattributes"],
            )
        ),
        revision=revision,
        allow_patterns=allow_patterns,
    )


def is_nano(path):
    manifest = Path(path) / "manifest.json"
    if not manifest.is_file():
        return False
    data = json.loads(manifest.read_bytes())
    return data.get("format") in FORMATS and "variants" not in data


def resolve_nano(source, revision=None):
    """Probe arbitrary Hub IDs by manifest, without pulling another family's weights."""
    path = Path(source).expanduser()
    if path.exists():
        if not is_nano(path):
            return None
        if revision:
            raise ValueError("a revision applies only to a Hub repository")
        return path
    name = str(source)
    if name.count("/") != 1 or name.startswith((".", "/", "~")):
        return None
    if not name.lower().startswith(REPO_PREFIX.lower()):
        probe = _download(name, revision=revision, allow_patterns=["manifest.json"])
        if not is_nano(probe):
            return None
    path = _download(name, revision=revision)
    if not is_nano(path):
        raise ValueError(
            "expected a Nano text model, pass companions with --drafter or --vision"
        )
    return path


def _variant_path(source, variant, filename):
    path = Path(source).expanduser()
    if not path.exists():
        if str(source).count("/") != 1 or str(source).startswith((".", "/", "~")):
            raise FileNotFoundError(f"missing companion {source}")
        path = _download(str(source), allow_patterns=["manifest.json", f"{variant}/*"])
        manifest = path / "manifest.json"
        if (
            not (path / variant / filename).is_file()
            and manifest.is_file()
            and "variants" not in json.loads(manifest.read_bytes())
        ):
            # Hub snapshot directories are named by commit. Fetch a standalone
            # companion's payload at the exact revision of its root manifest.
            files = ["manifest.json", filename]
            if filename == "dense.safetensors":
                files.extend(["experts.bin", "codebooks.pt"])
            path = _download(str(source), revision=path.name, allow_patterns=files)
    for candidate in (path / variant, path):
        if (candidate / filename).is_file() and (candidate / "manifest.json").is_file():
            return candidate
    raise FileNotFoundError(f"cannot find {variant} under {path}")


def resolve_mtp(source, variant):
    if source in (None, False, "none"):
        return None
    if variant not in VARIANTS:
        raise ValueError(f"unknown draft variant {variant}")
    path = _variant_path(
        MTP_REPO if source in ("auto", "mtp") else source, variant, "dense.safetensors"
    )
    rate = json.loads((path / "manifest.json").read_bytes())["experts"]["rate"]
    if rate != ("rtr2" if variant == "mtp_rtr2" else "mxfp4"):
        raise ValueError(f"draft rate {rate} does not match {variant}")
    return path


def resolve_vision(source):
    from ..vision_common import DEFAULT_VISION_VARIANT, VISION_VARIANTS

    name = str(source)
    variant = DEFAULT_VISION_VARIANT
    if name == "auto" or name in VISION_VARIANTS:
        variant = variant if name == "auto" else name
        name = VISION_REPO
    elif ":" in name:
        name, variant = name.rsplit(":", 1)
        if variant not in VISION_VARIANTS:
            raise ValueError("unknown Pixtral variant")
    return _variant_path(name, variant, "vision.safetensors")


def load_model(path, args):
    cache_gb = getattr(args, "cache_gb", None)
    if args.device != "mlx" and (args.preset == MAC_PRESET or cache_gb is not None):
        raise ValueError("24gb_mac and --cache-gb require MLX")
    if args.draft_block_size is not None and args.drafter in (None, False, "none"):
        raise ValueError("--draft-steps requires --drafter or --mtp for Nano")
    if args.draft_block_size not in (None, 3):
        raise ValueError("Nano verifies three draft tokens")
    if getattr(args, "engine", None) == "native":
        raise ValueError("Nano requires the Triton CUDA engine")
    if (
        args.adapter
        or args.global_kv
        or args.codec != "full"
        or args.automaton_profile not in (None, "stock", "off")
    ):
        raise ValueError(
            "Nano does not support adapters, custom KV, codecs or automaton profiles"
        )
    if not 0 < args.top_p <= 1 or args.top_k < 0:
        raise ValueError("--top-p must be in (0, 1] and --top-k must be nonnegative")
    if not 0 <= args.min_p <= 1 or not 0 <= args.temp <= 2 or args.max_tokens <= 0:
        raise ValueError("invalid sampling defaults or completion length")
    if args.prefill_chunk is not None and args.prefill_chunk < -1:
        raise ValueError("invalid prefill chunk size")
    variant = args.mtp_variant
    if args.drafter in VARIANTS:
        variant = args.drafter
    draft = resolve_mtp("auto" if args.drafter in VARIANTS else args.drafter, variant)
    vision = getattr(args, "vision", None)
    if not vision and getattr(args, "image", None):
        vision = "auto"
    mode = getattr(args, "vision_mode", "auto")
    if vision and (
        (args.device == "mlx" and mode == "cpu")
        or (args.device != "mlx" and mode == "stream")
    ):
        raise ValueError(f"vision mode {mode} is unavailable on {args.device}")
    options = {
        "preset": args.preset,
        "mtp": draft,
        "vision": resolve_vision(vision) if vision else None,
        "vision_mode": "offload" if mode == "auto" else mode,
    }
    if args.device == "mlx":
        from .model import load_tier

        if cache_gb is not None:
            options["cache_gb"] = cache_gb
    else:
        from runtime_cuda.mistral5.model import load_tier

        options.update(device=args.device, mtp_variant=variant)
    return load_tier(path, **options)
