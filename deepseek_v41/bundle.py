"""Resolve a tier and its optional companions without importing a compute backend."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .codecs import FORMAT, read_manifest

PREFIX = "shinmegamiboson/DeepSeek-V4.1-Flash-1214-LookAtMyQuant-"
TIERS = ("297GB", "215GB", "181GB", "99-209GB", "69-175GB", "27-177GB")
COMPANIONS = ("engram-fp8", "engram-fp4", "dspark", "vision")
CATALOG = {
    "deepseek-v41-" + name.split("-")[0].lower().removesuffix("gb") + "gb": PREFIX
    + name
    for name in TIERS
}
CATALOG.update({"deepseek-v41-" + name: PREFIX + name for name in COMPANIONS})


def is_deepseek(source):
    if str(source) in CATALOG or str(source) in CATALOG.values():
        return True
    try:
        manifest = Path(source).expanduser() / "manifest.json"
        return (
            manifest.is_file()
            and json.loads(manifest.read_text()).get("format") == FORMAT
        )
    except (OSError, RuntimeError, ValueError):
        return False


def default_preset(m, backend):
    choices = m["presets"]
    if m["tier"] == "pure_lru":
        name = "32gb_mac" if backend == "mlx" else "32gb_5090"
    elif m["tier"] == "stacked_cond":
        name = "80gb_h100" if "80gb_h100" in choices else "128gb"
    else:
        name = "all"
    return name if name in choices else next(iter(choices))


def _repo(m, kind):
    key = "engram" if kind == "engram-fp8" else kind.replace("-", "_")
    return m.get(key + "_hf_repo") or PREFIX + kind


def _locations(root, m, kind):
    name = Path(_repo(m, kind)).name
    if kind == "engram-fp8" and m.get("engram_repo"):
        name = m["engram_repo"]
    for parent in (root, root.parent):
        yield parent / name


def _format(directory, layer):
    metadata = directory / "manifest.json"
    if metadata.is_file():
        fmt = json.loads(metadata.read_text()).get("engram_format")
        if fmt in ("fp4", "fp8"):
            return fmt
    scales = directory / f"layer_{layer}_scale.bin"
    if scales.is_file():
        size = sum(
            p.stat().st_size for p in directory.glob(f"layer_{layer}_weight*.bin")
        )
        for fmt, ratio in (("fp8", 32), ("fp4", 16)):
            if size and size == ratio * scales.stat().st_size:
                return fmt
    raise ValueError(f"Cannot identify Engram precision from the files in {directory}")


@dataclass(frozen=True)
class Bundle:
    directory: Path
    engram_dir: Path | None = None
    engram_format: str | None = None
    dspark_dir: Path | None = None
    dspark_variant: str | None = None
    vision_dir: Path | None = None

    def options(self):
        return {
            k: v for k, v in vars(self).items() if k != "directory" and v is not None
        }


def companions(
    root,
    m,
    *,
    engram_dir=None,
    engram_format=None,
    dspark_dir=None,
    dspark_variant=None,
    vision_dir=None,
    download=None,
):
    """Explicit paths are authoritative. Search nested and sibling directories before the Hub."""
    root = Path(root)
    if engram_format not in (None, "fp4", "fp8"):
        raise ValueError("engram_format must be fp4 or fp8")
    if dspark_variant not in (None, "none", "auto", "raw", "rtr2"):
        raise ValueError("dspark_variant must be raw, rtr2 or auto")

    def locate(explicit, *kinds):
        if explicit is not None and str(explicit) != "auto":
            path = Path(explicit).expanduser()
            if not path.is_dir():
                raise FileNotFoundError(f"Missing {kinds[0]} directory: {path}")
            return path
        for kind in kinds:
            for path in _locations(root, m, kind):
                if path.is_dir():
                    return path
        repo = _repo(m, kinds[0])
        if download:
            return download(repo)
        raise FileNotFoundError(
            f"Missing {kinds[0]}. Run lamq download {repo} --directory {root.parent / Path(repo).name}"
        )

    layers = m.get("config", {}).get("engram_layer_ids", ())
    if layers:
        kinds = (
            ("engram-" + engram_format,)
            if engram_format
            else ("engram-fp8", "engram-fp4")
        )
        engram_dir = locate(engram_dir, *kinds)
        actual = _format(engram_dir, layers[0])
        if engram_format and actual != engram_format:
            raise ValueError(
                f"Expected {engram_format} Engram tables, found {actual} in {engram_dir}"
            )
        engram_format = actual
    if dspark_variant == "none":
        dspark_dir = dspark_variant = None
    if dspark_dir is not None or dspark_variant is not None:
        dspark_dir = locate(dspark_dir, "dspark")
        if dspark_variant in (None, "auto"):
            dspark_variant = (
                "rtr2" if (dspark_dir / "dspark_rtr2.safetensors").is_file() else "raw"
            )
        filename = (
            "dspark_rtr2.safetensors"
            if dspark_variant == "rtr2"
            else "dspark.safetensors"
        )
        if not (dspark_dir / filename).is_file():
            raise FileNotFoundError(dspark_dir / filename)
    if vision_dir is not None:
        vision_dir = locate(vision_dir, "vision")
        if not (vision_dir / "vision.safetensors").is_file():
            raise FileNotFoundError(vision_dir / "vision.safetensors")
    return Bundle(
        root, engram_dir, engram_format, dspark_dir, dspark_variant, vision_dir
    )


def prepare(root, m, backend, preset, host_ram_cache, **kwargs):
    paths = companions(root, m, **kwargs)
    if paths.dspark_dir:
        packed = paths.dspark_variant == "rtr2"
        folder = paths.dspark_dir.resolve()
        file = folder / ("dspark_rtr2.safetensors" if packed else "dspark.safetensors")
        meta = folder / "manifest.json"
        if packed and meta.is_file():
            meta = folder / json.loads(meta.read_text()).get(
                "packed_manifest", "manifest.json"
            )
        m.update(dspark_path=str(file), dspark_packed=packed, dspark_manifest=str(meta))
    if paths.vision_dir:
        m["vision_path"] = str(paths.vision_dir.resolve() / "vision.safetensors")
    preset = preset or default_preset(m, backend)
    if preset not in m["presets"]:
        raise ValueError(
            f"Unknown preset {preset}. Choose from {', '.join(m['presets'])}"
        )
    if host_ram_cache is None:
        host_ram_cache = m["tier"] in ("stacked_cond", "pure_lru")
    return paths, preset, host_ram_cache


def open_stores(paths, m, config, stores):
    from contextlib import ExitStack

    with ExitStack() as stack:
        embed = None
        if m.get("embed_path"):
            embed = stores.DiskEmbedStore(paths.directory / m["embed_path"], config.dim)
            stack.callback(embed.close)
        tables = {}
        for i in config.engram_layer_ids:
            tables[i] = stores.DiskEngramStore(
                paths.engram_dir,
                i,
                paths.engram_format,
                config.engram_head_dim,
                read_width=config.dspark_block_size + 1,
            )
            stack.callback(tables[i].close)
        stack.pop_all()
    return embed, tables


def resolve_deepseek_bundle(
    source,
    *,
    engram=None,
    drafter=None,
    vision=None,
    revision=None,
    local_dir=None,
    token=False,
    **options,
):
    """Resolve a local tier or a pinned snapshot and fetch just its requested companions."""
    from runtime_cuda.downloads import resolve_path

    def fetch(repo, destination=None, revision=None):
        return resolve_path(repo, revision=revision, local_dir=destination, token=token)

    repo = CATALOG.get(str(source), source)
    root = fetch(repo, local_dir, revision)
    if str(repo) in {PREFIX + name for name in COMPANIONS}:
        return Bundle(root)
    m = read_manifest(root)
    if engram is not None:
        options["engram_format" if engram in ("fp4", "fp8") else "engram_dir"] = engram
    if drafter not in (None, "none"):
        options[
            "dspark_variant" if drafter in ("auto", "raw", "rtr2") else "dspark_dir"
        ] = drafter
    if vision is not None:
        options["vision_dir"] = vision

    def download(repo):
        return fetch(repo, root.parent / Path(repo).name if local_dir else None)

    return companions(root, m, download=download, **options)


def open_runtime(
    cls, source, *, engram=None, drafter=None, vision=None, revision=None, **options
):
    selection = {
        key: options.pop(key)
        for key in (
            "engram_dir",
            "engram_format",
            "dspark_dir",
            "dspark_variant",
            "vision_dir",
            "token",
        )
        if key in options
    }
    if CATALOG.get(str(source), source) in {PREFIX + x for x in COMPANIONS}:
        raise ValueError(
            "Select a DeepSeek tier as the model and pass companion weights as options"
        )
    paths = resolve_deepseek_bundle(
        source,
        engram=engram,
        drafter=drafter,
        vision=vision,
        revision=revision,
        **selection,
    )
    return cls(paths.directory, **paths.options(), **options)
