"""Image preparation before OCR: resizing and optional glare reduction.

Glare reduction is OFF by default (``text.preprocess.glare_reduction``). Whether it helps is an
empirical question for Step 7: it can recover text under a shiny highlight, but inpainting can
also smear thin letters. Keeping it behind a flag lets us measure both ways.
OpenCV is imported only when glare reduction is used, so the rest runs without it.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def resize_for_ocr(
    image: np.ndarray, min_side: int = 0, max_side: int = 0
) -> tuple[np.ndarray, float]:
    """Scale so the shorter side is at least ``min_side`` and the longer side at most ``max_side``
    (0 = no limit). Returns the image and the scale factor applied (new / old).

    Detector crops of small items can be under 100 px; OCR models read text far better when it
    is a few dozen pixels tall. The cap stops very large crops from being slow and running out of
    GPU memory.
    """
    h, w = image.shape[:2]
    scale = 1.0
    if min_side and min(h, w) < min_side:
        scale = min_side / min(h, w)
    if max_side and max(h, w) * scale > max_side:
        scale = max_side / max(h, w)
    if abs(scale - 1.0) < 1e-3:
        return image, 1.0
    new = (max(1, round(w * scale)), max(1, round(h * scale)))
    resized = Image.fromarray(image).resize(new, Image.Resampling.LANCZOS)
    return np.asarray(resized, dtype=np.uint8).copy(), scale


def bright_mask(
    image: np.ndarray, value_threshold: int = 235, saturation_max: int = 40
) -> np.ndarray:
    """Boolean mask of very bright, nearly colourless pixels. This includes glare, but also white
    print, so it must not be inpainted as it is (see ``glare_mask``)."""
    import cv2

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    return (hsv[:, :, 2] >= value_threshold) & (hsv[:, :, 1] <= saturation_max)


def glare_mask(
    image: np.ndarray,
    value_threshold: int = 235,
    saturation_max: int = 40,
    min_blob_fraction: float = 0.08,
) -> np.ndarray:
    """Boolean mask of specular highlights.

    Colour alone cannot tell glare from white lettering: on a Coca-Cola label the white script is
    exactly as bright and colourless as a highlight. The difference is shape. Letters are thin
    strokes; a highlight is a solid blob. A morphological opening with a disc ``min_blob_fraction``
    of the shorter image side wide removes everything thinner than that disc, so letter strokes
    drop out of the mask and only thick blobs remain (D035).
    """
    import cv2

    mask = bright_mask(image, value_threshold, saturation_max).astype(np.uint8)
    size = max(3, int(round(min_blob_fraction * min(image.shape[:2]))) | 1)  # odd, at least 3
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, disc).astype(bool)


def glare_fraction(
    image: np.ndarray,
    value_threshold: int = 235,
    saturation_max: int = 40,
    min_blob_fraction: float = 0.08,
) -> float:
    """Share of the image covered by glare blobs (0-1)."""
    return float(glare_mask(image, value_threshold, saturation_max, min_blob_fraction).mean())


def reduce_glare(
    image: np.ndarray,
    value_threshold: int = 235,
    saturation_max: int = 40,
    min_blob_fraction: float = 0.08,
    dilate_px: int = 3,
    inpaint_radius: int = 5,
    clahe_clip: float = 2.0,
) -> np.ndarray:
    """Fill specular highlights (thick bright blobs, not white letters) from their surroundings
    (Telea inpainting), then boost local contrast with CLAHE on the lightness channel. Returns a
    new uint8 RGB image."""
    import cv2

    mask = glare_mask(image, value_threshold, saturation_max, min_blob_fraction)
    mask = mask.astype(np.uint8) * 255
    out = image
    if mask.any():
        if dilate_px > 0:
            k = np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8)
            mask = cv2.dilate(mask, k)
        out = cv2.inpaint(image, mask, inpaint_radius, cv2.INPAINT_TELEA)
    if clahe_clip > 0:
        lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return np.ascontiguousarray(out, dtype=np.uint8)
