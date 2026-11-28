"""Anti-grid 32x32 data augmentations for Holo-3.1-0.8B GUI grounding training.

1. Random 0..31 px top/left padding shift: breaks ViT 32x32 patch-boundary aliasing on micro-icons.
2. Random context-preserving crop: teaches multi-scale spatial invariance while keeping target intact.
"""

from __future__ import annotations

import random

from PIL import Image, ImageOps


def random_grid_shift(
    image: Image.Image,
    bbox: list[int],
    rng: random.Random,
    max_shift: int = 31,
) -> tuple[Image.Image, list[int]]:
    """Pad top/left by 0..31 px so micro-icons cross 32x32 ViT patch boundaries differently."""
    dx = rng.randint(0, max_shift)
    dy = rng.randint(0, max_shift)
    if dx == 0 and dy == 0:
        return image, list(bbox)
    shifted = ImageOps.expand(image, border=(dx, dy, 0, 0), fill=(24, 24, 28))
    x1, y1, x2, y2 = bbox
    return shifted, [x1 + dx, y1 + dy, x2 + dx, y2 + dy]


def random_context_crop(
    image: Image.Image,
    bbox: list[int],
    rng: random.Random,
    min_scale: float = 0.60,
) -> tuple[Image.Image, list[int]]:
    """Crop a random sub-window that strictly contains bbox with safety margin."""
    w, h = image.size
    x1, y1, x2, y2 = bbox
    scale = rng.uniform(min_scale, 1.0)
    cw = max(x2 - x1 + 64, int(round(w * scale)))
    ch = max(y2 - y1 + 64, int(round(h * scale)))
    cw = min(cw, w)
    ch = min(ch, h)

    min_cx1 = max(0, x2 - cw + 16)
    max_cx1 = min(w - cw, max(0, x1 - 16))
    min_cy1 = max(0, y2 - ch + 16)
    max_cy1 = min(h - ch, max(0, y1 - 16))
    if min_cx1 > max_cx1 or min_cy1 > max_cy1:
        return image, list(bbox)

    cx1 = rng.randint(min_cx1, max_cx1)
    cy1 = rng.randint(min_cy1, max_cy1)
    cropped = image.crop((cx1, cy1, cx1 + cw, cy1 + ch))
    return cropped, [x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1]


def augment_sample(
    image: Image.Image,
    bbox: list[int],
    rng: random.Random,
    p_crop: float = 0.5,
    p_shift: float = 0.8,
) -> tuple[Image.Image, list[int]]:
    im, bb = image, list(bbox)
    if rng.random() < p_crop:
        im, bb = random_context_crop(im, bb, rng)
    if rng.random() < p_shift:
        im, bb = random_grid_shift(im, bb, rng)
    return im, bb
