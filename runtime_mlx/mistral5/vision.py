"""Pixtral image patch layout and RGB preprocessing for either decoder."""

import numpy as np

from ..vision_common import VisionContextError, load_image


def validate_image(image, config):
    stride = config["patch_size"] * config["spatial_merge_size"]
    if len(image.shape) != 4 or any(n <= 0 or n % stride for n in image.shape[-2:]):
        raise ValueError(
            f"image height and width must contain whole {stride}-pixel patch groups"
        )


def prepare_image(
    source, config, *, public_only=False, visual_budget=None, pixel_budget=None
):
    from PIL import Image

    image = load_image(source, public_only=public_only)
    stride = config["patch_size"] * config["spatial_merge_size"]
    scale = max(1, max(image.size) / config["max_image_size"])
    width, height = (
        (max(1, round(n / scale)) + stride - 1) // stride for n in image.size
    )
    if visual_budget is not None and (width + 1) * height > visual_budget:
        raise VisionContextError("images exceed the available context")
    if pixel_budget is not None and width * height * stride**2 > pixel_budget:
        raise ValueError("images exceed the aggregate decoded pixel limit")
    ids = (
        [config["image_token_id"]] * width + [config["image_break_token_id"]]
    ) * height
    ids[-1] = config["image_end_token_id"]
    resized = image.resize((width * stride, height * stride), Image.Resampling.BICUBIC)
    pixels = np.asarray(resized, dtype=np.float32) / 255
    pixels -= np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
    pixels /= np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
    return ids, pixels.transpose(2, 0, 1)[None]
