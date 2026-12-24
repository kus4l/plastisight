"""Load images the same way everywhere: upright (EXIF rotation applied), RGB, uint8."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def load_rgb(path: str | Path) -> np.ndarray:
    """Read an image file as an (H, W, 3) uint8 RGB array, rotated upright using its EXIF tag.

    Phone photos often store "rotate 90°" in EXIF instead of rotating the pixels; without this
    step a portrait photo would reach the detector lying on its side.
    """
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def to_rgb_array(image: np.ndarray | Image.Image) -> np.ndarray:
    """Accept a PIL image or a numpy array (gray, RGB or RGBA) and return (H, W, 3) uint8 RGB."""
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        raise ValueError(f"expected a uint8 image, got {arr.dtype}")
    if arr.ndim == 2:
        return np.stack([arr] * 3, axis=-1)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return arr[:, :, :3].copy()
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr
    raise ValueError(f"unsupported image shape {arr.shape}")
