"""Qwen4 vision bundles, image patch layout and rotary positions shared by both runtimes."""

from __future__ import annotations

import base64
import binascii
import http.client
import io
import ipaddress
import json
import math
import os
import socket
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit

import numpy as np
from runtime_cuda.format_metadata import PERIODIC_RTR_KSEQ, normalized_hadamard as vision_hadamard, rtr_bit_offsets

QWEN4_VISION_REPO = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-vision"
VISION_FORMAT = "qwen4-vision-1"
DEFAULT_VISION_VARIANT = "4.0bpw"
VISION_VARIANTS = ("2.5bpw", DEFAULT_VISION_VARIANT, "5.5bpw", "bf16")
VISION_MODES = ("auto", "offload", "stream", "resident", "cpu")
MROPE_SECTION = (11, 11, 10)
IMAGE_TOKEN_ID = 248056
VIDEO_TOKEN_ID = 248057
VISION_START = 248053
VISION_END = 248054
_START_MARKER, _PAD_MARKER, _END_MARKER = "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"
IMAGE_PLACEHOLDER = _START_MARKER + _PAD_MARKER + _END_MARKER
MAX_IMAGE_BYTES = 32 * 1024**2


class VisionContextError(ValueError):
    """The expanded image prompt exceeds the decoder's context."""


def _normalize_vision_variant(value):
    if not isinstance(value, str):
        return None
    value = value.strip().lower()
    for variant in VISION_VARIANTS:
        number = variant.removesuffix("bpw")
        if value in (variant, number, number.removesuffix(".0")):
            return variant
    return None


def _bundle_filename(name):
    if (not isinstance(name, str) or not name or Path(name).name != name or name in (".", "..")
            or any(c in name for c in "*?[]")):
        raise ValueError(f"Invalid vision bundle filename: {name!r}")
    return name


def _bundle_file(directory, name):
    path = directory / _bundle_filename(name)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name} in vision bundle {directory}")
    return path


@lru_cache(maxsize=64)
def vision_code_offsets(fmt, k):
    if fmt == "lm6":
        return np.arange(k, dtype=np.int32) * 6
    return rtr_bit_offsets(k, PERIODIC_RTR_KSEQ[fmt])


def vision_code_bits(fmt, k):
    """Return payload bits per row and lookup-index bits per column."""
    if fmt in ("lm6", "lm8"):
        width = int(fmt[2:])
        return k * width, width
    steps = PERIODIC_RTR_KSEQ[fmt]
    return k // len(steps) * sum(steps), 12


def read_vision_linears(directory, manifest):
    """Return packed linear descriptors in their original model.visual namespace."""
    if not manifest.get("quantized"):
        return {}
    meta = json.loads(_bundle_file(Path(directory), manifest.get("meta_file")).read_bytes())
    if meta.get("format") != "qwen4-vision-packed-1" or not isinstance(meta.get("linears"), dict):
        raise ValueError("Invalid qwen4-vision-packed-1 metadata")
    for name, desc in meta["linears"].items():
        if not name.startswith("model.visual.") or not isinstance(desc, dict):
            raise ValueError(f"Invalid packed vision linear {name!r}")
        shape = desc.get("shape")
        if not (isinstance(shape, list) and len(shape) == 2 and all(type(n) is int and n > 0 for n in shape)):
            raise ValueError(f"Invalid packed vision shape for {name}")
        k = shape[1]
        if k % 16 or desc.get("block_size") != min(128, k & -k):
            raise ValueError(f"Invalid rotation block_size or input width for {name}")
        fmt = desc.get("fmt")
        if fmt not in PERIODIC_RTR_KSEQ and fmt not in ("lm6", "lm8"):
            raise ValueError(f"Unknown packed vision format {fmt!r} for {name}")
        if not isinstance(desc.get("lut_key"), str) or not desc["lut_key"]:
            raise ValueError(f"Missing lookup table name for {name}")
    return meta["linears"]


def _check_packed_tensors(weights, luts, linears):
    """Validate headers without materializing any stage's weights."""
    from safetensors import safe_open

    def check(file, keys, key, shape, dtypes):
        if key in keys:
            field = file.get_slice(key)
            if field.get_shape() == shape and field.get_dtype() in dtypes:
                return
        raise ValueError(f"Invalid packed vision tensor {key!r}, expected shape {shape} and dtype {dtypes}")

    with safe_open(weights, framework="np") as tensors, safe_open(luts, framework="np") as tables:
        tensor_keys, table_keys = set(tensors.keys()), set(tables.keys())
        if table_keys != {desc["lut_key"] for desc in linears.values()}:
            raise ValueError("Packed vision lookup-table inventory mismatch")
        packed_names = set()
        for name, desc in linears.items():
            m, k = desc["shape"]
            fmt = desc["fmt"]
            nbits, index_bits = vision_code_bits(fmt, k)
            columns = k if fmt == "lm8" else (nbits + 31) // 32
            fields = ((name + ".codes", [m, columns], ("U8",) if fmt == "lm8" else ("I32", "U32")),
                      (name + ".scales", [m], ("F16",)), (name + ".in_sign_bits", [(k + 7) // 8], ("U8",)))
            for key, shape, dtypes in fields:
                check(tensors, tensor_keys, key, shape, dtypes)
                packed_names.add(key)
            check(tables, table_keys, desc["lut_key"], [1 << index_bits], ("F16", "F32"))
        for key in tensor_keys - packed_names:
            if (not key.startswith("model.visual.") or tensors.get_slice(key).get_dtype() != "BF16"
                    or key.removesuffix(".weight") in linears):
                raise ValueError(f"Unexpected tensor in packed vision weights: {key}")


def read_vision_bundle(bundle_dir):
    """Read bundle metadata and verify any supplied SHA-256 digests before loading weights."""
    from runtime_cuda.downloads import _sha256

    directory = Path(bundle_dir)
    manifest = json.loads(_bundle_file(directory, "manifest.json").read_text())
    packed = manifest.get("quantized") is True
    if manifest.get("format") != VISION_FORMAT or (not packed and manifest.get("dtype", "bfloat16") != "bfloat16"):
        raise ValueError(f"Expected a {VISION_FORMAT} bundle in {directory}")
    weights = _bundle_file(directory, manifest.get("weight_file"))
    declared = manifest.get("sha256") or {}
    hashes = {weights.name: declared} if isinstance(declared, str) else dict(declared)
    files = manifest.get("files", {})
    if packed:
        luts = _bundle_file(directory, manifest.get("luts_file"))
        payload = (weights.name, luts.name, manifest.get("meta_file"))
        if not isinstance(declared, str) or any(not files.get(name, {}).get("sha256") for name in payload):
            raise ValueError("Packed vision weights, lookup tables and metadata require SHA-256 digests")
    for name, info in files.items():
        path = _bundle_file(directory, name)
        if "bytes" in info and path.stat().st_size != info["bytes"]:
            raise ValueError(f"Vision bundle size mismatch for {name}")
        if "sha256" in info:
            if name in hashes and hashes[name] != info["sha256"]:
                raise ValueError(f"Conflicting vision bundle SHA-256 digests for {name}")
            hashes[name] = info["sha256"]
    for name, expected in hashes.items():
        path = _bundle_file(directory, name)
        stat = path.stat()
        if _sha256(path.resolve(), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) != expected:
            raise ValueError(f"Vision bundle SHA-256 mismatch for {name}")
    if packed:
        _check_packed_tensors(weights, luts, read_vision_linears(directory, manifest))
    cfg = json.loads(_bundle_file(directory, "vision_config.json").read_text())
    if "vision_config" in cfg:
        # Combined exports put the language model's rope_theta at the top level.
        # The tower uses the original nested vision configuration and its own default theta.
        shared = ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id", "mrope_section")
        cfg = {**cfg["vision_config"], **{key: cfg[key] for key in shared if key in cfg}}
    processor = json.loads(_bundle_file(directory, "preprocessor_config.json").read_text())
    return manifest, cfg, processor, weights.absolute()


def _hub_vision_dir(repo, variant):
    from huggingface_hub import snapshot_download
    from runtime_cuda.downloads import resolve_with_hub_cache

    def snapshot(patterns):
        try:
            return Path(resolve_with_hub_cache(
                repo, lambda source: snapshot_download(repo_id=source, allow_patterns=patterns),
                allow_patterns=patterns,
            ))
        except Exception as exc:
            raise ValueError(f"Could not load vision bundle {repo}. Download the selected bundle and pass its "
                             "directory with --vision (Python: vision=...).") from exc

    if variant is None:
        root = snapshot(["manifest.json"])
        if (root / "manifest.json").is_file():
            # A legacy bundle can live at the root of a repository that also has
            # variant subdirectories. Request exact root filenames, never a recursive glob.
            manifest = json.loads((root / "manifest.json").read_bytes())
            required = {"manifest.json", "vision_config.json", "preprocessor_config.json",
                        _bundle_filename(manifest.get("weight_file"))}
            required.update(_bundle_filename(name) for name in manifest.get("files", {}))
            if isinstance(manifest.get("sha256"), dict):
                required.update(_bundle_filename(name) for name in manifest["sha256"])
            if manifest.get("quantized"):
                required.update(_bundle_filename(manifest.get(key)) for key in ("meta_file", "luts_file"))
            if all((root / name).is_file() for name in required):
                return root
            return snapshot(sorted(required | {"processor_config.json", "video_preprocessor_config.json"}))
        variant = DEFAULT_VISION_VARIANT
    return snapshot([f"{variant}/*.json", f"{variant}/*.safetensors"]) / variant


def resolve_vision_dir(vision, packed_dir=None, manifest=None):
    """Resolve and verify one vision tier, from a local bundle or a Hub snapshot."""
    if manifest is None and packed_dir is not None:
        meta = Path(packed_dir) / "manifest.json"
        if meta.is_file():
            manifest = json.loads(meta.read_bytes())
    manifest = manifest or {}
    default_repo = manifest.get("vision_repo") or QWEN4_VISION_REPO
    default_variant = _normalize_vision_variant(manifest.get("vision_variant"))
    variant = None
    if vision is None or vision == "auto":
        vision, variant = default_repo, default_variant
    elif not Path(vision).expanduser().exists():
        variant = _normalize_vision_variant(vision)
        if variant:
            vision = default_repo
    path = Path(vision).expanduser()
    if (vision == default_repo and packed_dir is not None and not path.is_absolute()
            and not path.exists() and (Path(packed_dir) / path).exists()):
        path = Path(packed_dir) / path
    direct = None
    if path.is_file():
        if path.suffix != ".safetensors":
            raise ValueError("Pass a vision bundle directory or its .safetensors file")
        direct, path = path, path.parent
    elif path.is_dir():
        if not (path / "manifest.json").is_file():
            path = path / (variant or default_variant or "bf16")
    else:
        repo = str(vision)
        if isinstance(vision, Path) or repo.startswith((".", "/", "~")) or repo.count("/") != 1:
            raise FileNotFoundError(f"Vision bundle not found: {vision}. Pass --vision with a local bundle or Hub repo ID.")
        if ":" in repo:
            repo, token = repo.rsplit(":", 1)
            variant = _normalize_vision_variant(token)
            if variant is None:
                raise ValueError(f"Unknown vision variant {token!r}. Choose from {', '.join(VISION_VARIANTS)}")
        elif variant is None and repo == default_repo:
            variant = default_variant
        path = _hub_vision_dir(repo, variant)
    *_, weights = read_vision_bundle(path)
    if direct is not None and not direct.samefile(weights):
        raise ValueError(f"{direct.name} is not the weight_file declared in the vision manifest")
    return path.absolute()


def smart_resize(height, width, factor=32, min_pixels=65536, max_pixels=16777216):
    if min(height, width, factor, min_pixels) <= 0 or max_pixels < min_pixels:
        raise ValueError("Image dimensions, patch factor and pixel budget must be positive and ordered")
    if max(height, width) / min(height, width) > 200:
        raise ValueError("Image aspect ratio exceeds 200")
    h, w = round(height / factor) * factor, round(width / factor) * factor
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return h, w


def _public_connection(address, timeout, source_address):
    """Pin the connection to a checked address while TLS still verifies the original hostname."""
    host, port = address
    last_error = None
    for _, _, _, _, addr in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM):
        ip = ipaddress.ip_address(addr[0])
        if ip.is_global and not ip.is_multicast:
            try:
                return socket.create_connection((str(ip), port), timeout, source_address)
            except OSError as exc:
                last_error = exc
    if last_error is not None:
        raise last_error
    raise ValueError("Remote clients must supply a public image URL or base64 image data")


def _download_image(url, public_only):
    deadline = time.monotonic() + 15
    for _ in range(6):
        parsed = urlsplit(url)
        if parsed.scheme not in ("https", "http") or not parsed.hostname or parsed.username is not None:
            raise ValueError("Expected an HTTP or HTTPS image URL without credentials")
        connection = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        conn = connection(parsed.hostname, parsed.port, timeout=max(0.1, deadline - time.monotonic()))
        if public_only:
            conn._create_connection = _public_connection
        response = None
        try:
            conn.request("GET", urlunsplit(("", "", parsed.path or "/", parsed.query, "")))
            response = conn.getresponse()
            if response.status in (301, 302, 303, 307, 308) and response.getheader("Location"):
                url = urljoin(url, response.getheader("Location"))
                continue
            if response.status != 200:
                raise ValueError(f"Image URL returned HTTP {response.status}")
            if int(response.getheader("Content-Length", 0)) > MAX_IMAGE_BYTES:
                raise ValueError("Remote image exceeds the byte limit")
            data = io.BytesIO()
            while time.monotonic() < deadline:
                block = response.read1(min(65536, MAX_IMAGE_BYTES + 1 - data.tell()))
                if not block:
                    data.seek(0)
                    return data
                data.write(block)
                if data.tell() > MAX_IMAGE_BYTES:
                    raise ValueError("Remote image exceeds the byte limit")
            raise ValueError("Image download timed out")
        finally:
            if response is not None:
                response.close()
            conn.close()
    raise ValueError("Image URL redirected too many times")


def load_image(source, *, public_only=False):
    """Decode an RGB image from a path, PIL image, base64 data URI or bounded HTTP response."""
    from PIL import Image

    if isinstance(source, Image.Image):
        return source if source.mode == "RGB" else source.convert("RGB")
    if not isinstance(source, (str, os.PathLike)):
        raise ValueError("Expected an image path, PIL image, HTTP URL or base64 image data URI")
    value = os.fspath(source)
    if value.startswith("data:"):
        header, sep, payload = value.partition(",")
        if not (sep and header.startswith("data:image/") and header.endswith(";base64")):
            raise ValueError("Expected a base64 image data URI")
        if len(payload) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
            raise ValueError("Encoded image exceeds the byte limit")
        try:
            data = base64.b64decode(payload, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("Invalid base64 image data") from exc
        if len(data) > MAX_IMAGE_BYTES:
            raise ValueError("Encoded image exceeds the byte limit")
        file = io.BytesIO(data)
    elif value.startswith(("https://", "http://")):
        try:
            file = _download_image(value, public_only)
        except (OSError, http.client.HTTPException) as exc:
            raise ValueError(f"Could not download the image: {exc}") from exc
    else:
        if public_only:
            raise ValueError("Remote clients must upload local images as base64 image data")
        path = Path(value).expanduser()
        if not path.is_file() or path.stat().st_size > MAX_IMAGE_BYTES:
            raise ValueError("Expected a regular image file within the byte limit")
        file = path
    try:
        with Image.open(file) as img:
            if Image.MAX_IMAGE_PIXELS is not None and img.width * img.height > Image.MAX_IMAGE_PIXELS:
                raise ValueError("Image exceeds the decoded pixel limit")
            return img.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise ValueError("Image exceeds the decoded pixel limit") from exc
    except OSError as exc:
        raise ValueError("Could not decode the supplied image") from exc


def _resize_images(sources, cfg, *, visual_budget=None, public_only=False):
    from PIL import Image

    patch, merge = cfg.get("patch_size", 16), cfg.get("merge_size", 2)
    size = cfg.get("size", {})
    images, grids = [], []
    visual_tokens = 0
    for source in sources:
        image = load_image(source, public_only=public_only)
        h, w = smart_resize(image.height, image.width, patch * merge,
                            size.get("shortest_edge", 65536), size.get("longest_edge", 16777216))
        grids.append((1, h // patch, w // patch))
        visual_tokens += (h // (patch * merge)) * (w // (patch * merge))
        if visual_budget is not None and visual_tokens > visual_budget:
            raise VisionContextError(f"Images exceed the available context of {visual_budget} visual tokens")
        images.append(image if image.size == (w, h) else image.resize((w, h), Image.Resampling.BICUBIC))
    return images, np.array(grids, dtype=np.int64).reshape(-1, 3)


def _patches(images, grids, cfg):
    patch, temporal = cfg.get("patch_size", 16), cfg.get("temporal_patch_size", 2)
    merge = cfg.get("merge_size", 2)
    mean = np.array(cfg.get("image_mean", [0.5] * 3), np.float32)
    std = np.array(cfg.get("image_std", [0.5] * 3), np.float32)
    pixels = np.empty((int(grids.prod(axis=1).sum()), 3 * temporal * patch**2), np.float32)
    offset = 0
    for image, (_, h, w) in zip(images, grids):
        frame = np.array(image, dtype=np.float32)
        frame /= 255.0
        frame -= mean
        frame /= std
        frames = np.broadcast_to(frame, (1, temporal, *frame.shape))
        blocks = frames.reshape(1, temporal, h // merge, merge, patch, w // merge, merge, patch, 3)
        dest = pixels[offset:offset + h * w]
        ordered = blocks.transpose(0, 2, 5, 3, 6, 8, 1, 4, 7)
        dest.reshape(ordered.shape)[:] = ordered
        offset += h * w
    return pixels


def preprocess_images(images, cfg):
    images, grids = _resize_images(images, cfg)
    return _patches(images, grids, cfg), grids


def _grids(values, merge):
    if values is None:
        return np.empty((0, 3), dtype=np.int64)
    grids = np.asarray(values, dtype=np.int64)
    if not grids.size:
        return grids.reshape(0, 3)
    if (grids.ndim != 2 or grids.shape[1] != 3 or merge < 1 or
            np.any(grids <= 0) or np.any(grids[:, 1:] % merge)):
        raise ValueError("Expected positive (time, height, width) grids divisible spatially by the merge size")
    return grids


def image_prompt(text, count):
    """Insert image markers inside the user turn, before applying a chat template."""
    found = text.count(_PAD_MARKER)
    if found == 0:
        return (IMAGE_PLACEHOLDER + "\n") * count + text
    if found != count:
        raise ValueError(f"Prompt has {found} image placeholders for {count} images")
    if text.count(IMAGE_PLACEHOLDER) != count:
        parts = text.split(_PAD_MARKER)
        for i in range(count):
            if not parts[i].endswith(_START_MARKER):
                parts[i] += _START_MARKER
            if not parts[i + 1].startswith(_END_MARKER):
                parts[i + 1] = _END_MARKER + parts[i + 1]
        return _PAD_MARKER.join(parts)
    return text


def expand_image_tokens(input_ids, image_grid_thw, *, image_token_id=IMAGE_TOKEN_ID,
                        vision_start_token_id=VISION_START, vision_end_token_id=VISION_END, merge_size=2):
    ids = list(map(int, input_ids))
    grids = _grids(image_grid_thw, merge_size)
    if len(grids) and image_token_id not in ids:
        ids = [vision_start_token_id, image_token_id, vision_end_token_id] * len(grids) + ids
    if ids.count(image_token_id) != len(grids):
        raise ValueError("Expected one image placeholder per supplied image")
    lengths = iter(grids.prod(axis=1) // merge_size**2)
    out = []
    for token in ids:
        if token == image_token_id:
            out.extend([token] * int(next(lengths)))
        else:
            out.append(token)
    return out


def compute_mrope_position_ids(input_ids, image_grid_thw=None, video_grid_thw=None, *, image_token_id=IMAGE_TOKEN_ID,
                               video_token_id=VIDEO_TOKEN_ID, spatial_merge_size=2):
    ids = np.asarray(input_ids, dtype=np.int64)
    if ids.ndim != 1:
        raise ValueError("Expected one sequence of token IDs")
    images = _grids(image_grid_thw, spatial_merge_size)
    videos = _grids(video_grid_thw, spatial_merge_size)
    # Qwen timestamps separate video frames into individual runs of video tokens.
    video_frames = ((1, h, w) for t, h, w in videos for _ in range(t))
    grid_iters = {image_token_id: iter(images), video_token_id: video_frames}
    pos = np.empty((3, len(ids)), dtype=np.int64)
    cursor = start = 0
    for kind, group in groupby(ids, key=lambda tok: tok if tok in grid_iters else None):
        length = sum(1 for _ in group)
        if kind is None:
            pos[:, start:start + length] = np.arange(cursor, cursor + length)
            cursor += length
        else:
            grid = next(grid_iters[kind], None)
            if grid is None:
                raise ValueError("Visual tokens have no matching image or video grid")
            t, h, w = grid
            h, w = h // spatial_merge_size, w // spatial_merge_size
            if length != t * h * w:
                raise ValueError("Visual token run length does not match the grid")
            pos[:, start:start + length] = np.indices((t, h, w)).reshape(3, -1) + cursor
            cursor += max(h, w)
        start += length
    if any(next(it, None) is not None for it in grid_iters.values()):
        raise ValueError("Image or video grid has no matching visual tokens")
    return pos, int(pos.max() + 1 - len(ids)) if len(ids) else 0


def compute_vision_interp_and_pos(grid_thw, num_grid_per_side=48, spatial_merge_size=2):
    grids = _grids(grid_thw, spatial_merge_size)
    side, merge = num_grid_per_side, spatial_merge_size
    if not len(grids):
        return (np.empty((0, 4), np.int64), np.empty((0, 4), np.float32),
                np.empty((0, 2), np.int64), np.zeros(1, np.int32))
    positions, indices, weights = [], [], []
    for t, h, w in grids:
        xy = np.indices((h, w)).transpose(1, 2, 0)
        xy = xy.reshape(h // merge, merge, w // merge, merge, 2).transpose(0, 2, 1, 3, 4).reshape(-1, 2)
        src = xy.astype(np.float32) * (side - 1) / np.maximum([h - 1, w - 1], 1).astype(np.float32)
        floor = np.floor(src)
        offsets = np.array([0, 1], dtype=np.float32)
        taps = np.minimum(floor.astype(np.int64)[:, :, None] + [0, 1], side - 1)
        coeff = 1 - np.abs((src - floor)[:, :, None] - offsets)
        idx = taps[:, 0, :, None] * side + taps[:, 1, None, :]
        mix = coeff[:, 0, :, None] * coeff[:, 1, None, :]
        positions.append(np.tile(xy, (t, 1)))
        indices.append(np.tile(idx.reshape(-1, 4), (t, 1)))
        weights.append(np.tile(mix.reshape(-1, 4), (t, 1)))
    lengths = np.repeat(grids[:, 1] * grids[:, 2], grids[:, 0])
    cu_seqlens = np.cumsum(np.r_[0, lengths], dtype=np.int32)
    return np.concatenate(indices), np.concatenate(weights), np.concatenate(positions), cu_seqlens


def compute_interleaved_mrope_cos_sin(position_ids_3d, inv_freq, mrope_section=MROPE_SECTION):
    pos = np.asarray(position_ids_3d, dtype=np.float32)
    if pos.ndim != 2 or pos.shape[0] != 3:
        raise ValueError("Expected rotary positions with shape (3, tokens)")
    inv_freq = np.asarray(inv_freq, dtype=np.float32)
    angles = pos[0, :, None] * inv_freq
    for dim in (1, 2):
        section = slice(dim, 3 * mrope_section[dim], 3)
        angles[:, section] = pos[dim, :, None] * inv_freq[section]
    angles = np.concatenate((angles, angles), axis=-1)[None]
    return np.cos(angles), np.sin(angles)


@dataclass
class VisionPrompt:
    ids: list[int]
    pixels: np.ndarray
    grid: np.ndarray
    positions: np.ndarray
    delta: int
    image_token_id: int


class VisionProjector:
    """Resolve one companion per text model. Only the inference thread executes the tower."""

    def __init__(self, model, source, mode, backend):
        if mode not in VISION_MODES:
            raise ValueError(f"Unknown vision mode {mode!r}")
        self.model, self.source, self.mode, self.backend = model, source, mode, backend
        self.directory = self.tower = self.manifest = None
        self.lock = threading.RLock()
        if source not in (None, "auto") or mode == "resident":
            self._resolve()
        if mode == "resident":
            self._encoder()

    def _resolve(self):
        with self.lock:
            if self.directory is None:
                directory = resolve_vision_dir(self.source, self.model.packed_dir, self.model.manifest)
                self.manifest, cfg, self.processor, _ = read_vision_bundle(directory)
                if cfg["out_hidden_size"] != self.model.config.hidden_size:
                    raise ValueError("Vision projector output width does not match the Qwen4 text model")
                self.config = cfg
                self.directory = directory

    def _encoder(self):
        with self.lock:
            if self.tower is None:
                self._resolve()
                if self.backend == "cuda":
                    from runtime_cuda.qwen4.vision import Qwen4VisionCUDA
                    self.tower = Qwen4VisionCUDA(self.directory, mode=self.mode, device=self.model.device,
                                                 is_split=self.model.is_split)
                else:
                    from .qwen4.vision import Qwen4VisionMLX
                    self.tower = Qwen4VisionMLX(self.directory, mode=self.mode, is_split=self.model.is_split)
            return self.tower

    @property
    def vision_stats(self):
        if self.tower is not None:
            return self.tower.vision_stats.copy()
        resolved = self.mode if self.mode != "auto" else None
        if self.backend == "mlx" and resolved == "cpu" and self.manifest and not self.manifest.get("quantized"):
            resolved = "stream"
        return {"resolved_mode": resolved, "encode_ms": 0.0, "visual_tokens": 0, "resident_bytes": 0,
                "variant": self.manifest.get("variant", "bf16") if self.manifest else None,
                "avg_bpw": self.manifest.get("avg_bpw", 16.0) if self.manifest else None,
                "peak_weight_bytes": 0, "peak_transient_bytes": 0, "peak_workspace_bytes": None,
                "output_bytes": 0, "host_staged": False}

    def prepare(self, ids, images, *, max_length=None, public_only=False):
        self._resolve()
        cfg, processor = self.config, self.processor
        image_id = cfg.get("image_token_id", IMAGE_TOKEN_ID)
        merge = cfg["spatial_merge_size"]
        for key, vision_key, default in (("merge_size", "spatial_merge_size", 2), ("patch_size", "patch_size", 16),
                                         ("temporal_patch_size", "temporal_patch_size", 2)):
            if processor.get(key, default) != cfg[vision_key]:
                raise ValueError(f"Vision and processor configs disagree on {key}")
        ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        if ids and isinstance(ids[0], list):
            if len(ids) != 1:
                raise ValueError("Vision prefill accepts one token sequence per request")
            ids = ids[0]
        n = ids.count(image_id)
        if n and n != len(images):
            raise ValueError("Expected one image placeholder per supplied image")
        text_tokens = len(ids) - n if n else len(ids) + 2 * len(images)
        budget = None if max_length is None else max_length - text_tokens
        if budget is not None and budget < 0:
            raise VisionContextError(f"Prompt exceeds the available context of {max_length} tokens before adding images")
        images, grid = _resize_images(images, processor, visual_budget=budget, public_only=public_only)
        ids = expand_image_tokens(ids, grid, image_token_id=image_id, merge_size=merge,
                                  vision_start_token_id=cfg.get("vision_start_token_id", VISION_START),
                                  vision_end_token_id=cfg.get("vision_end_token_id", VISION_END))
        pos, delta = compute_mrope_position_ids(ids, grid, image_token_id=image_id, spatial_merge_size=merge,
                                                video_token_id=cfg.get("video_token_id", VIDEO_TOKEN_ID))
        return VisionPrompt(ids, _patches(images, grid, processor), grid, pos, delta, image_id)

    def encode(self, prompt):
        tower = self._encoder()
        return {"image_embeds": tower.encode(prompt.pixels, prompt.grid), "image_token_id": prompt.image_token_id,
                "position_ids_3d": prompt.positions, "rope_delta": prompt.delta}
