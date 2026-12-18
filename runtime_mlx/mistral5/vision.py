"""Pixtral image patch layout and RGB preprocessing for either decoder."""

import numpy as np
from PIL import Image

from ..vision_common import load_image


def prepare_image(source, config, *, public_only=False):
    image = load_image(source, public_only=public_only)
    stride = config["patch_size"] * config["spatial_merge_size"]
    scale = max(1, max(image.size) / config["max_image_size"])
    width, height = (
        (max(1, round(n / scale)) + stride - 1) // stride for n in image.size
    )
    ids = (
        [config["image_token_id"]] * width + [config["image_break_token_id"]]
    ) * height
    ids[-1] = config["image_end_token_id"]
    resized = image.resize((width * stride, height * stride), Image.Resampling.BICUBIC)
    pixels = np.asarray(resized, dtype=np.float32) / 255
    pixels -= np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
    pixels /= np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
    return ids, pixels.transpose(2, 0, 1)[None]
