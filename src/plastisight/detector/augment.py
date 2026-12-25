"""Training-only degradation augmentation for the detector (albumentations).

Field photos of waste are blurry, dirty, crumpled, shiny and partly hidden. These transforms
imitate that during TRAINING ONLY; validation and inference see the real image.

Geometric changes (rotation, perspective, shear) are done by Ultralytics' own RandomPerspective,
set by ``degrees``/``perspective``/``shear`` in configs/detector.yaml, because it already moves the
boxes correctly together with the image. The transforms here are:

- brightness/contrast change (over- and under-exposed photos)
- motion blur and defocus blur (shaky hands, missed focus)
- sensor noise (low light)
- JPEG compression (messaging apps, cheap phones)
- synthetic glare highlights (light reflected by shiny plastic): ``GlareHighlight`` below
- partial occlusion (dirt, other litter, fingers): random rectangles filled with grey
"""

from __future__ import annotations

import albumentations as A
import numpy as np


class GlareHighlight(A.ImageOnlyTransform):
    """Add 1-N bright, soft-edged elliptical highlights, like light reflected off shiny plastic.

    Each highlight is a 2-D Gaussian blob; inside it the image is blended towards white by up to
    ``intensity``. Sizes are fractions of the shorter image side.
    """

    def __init__(
        self,
        num_highlights: tuple[int, int] = (1, 2),
        size_range: tuple[float, float] = (0.1, 0.35),
        intensity_range: tuple[float, float] = (0.5, 0.9),
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.num_highlights = tuple(num_highlights)
        self.size_range = tuple(size_range)
        self.intensity_range = tuple(intensity_range)

    def get_params_dependent_on_data(self, params, data):
        h, w = params["shape"][:2]
        rng = self.random_generator
        n = int(rng.integers(self.num_highlights[0], self.num_highlights[1] + 1))
        side = min(h, w)
        blobs = []
        for _ in range(n):
            blobs.append(
                {
                    "cx": float(rng.uniform(0, w)),
                    "cy": float(rng.uniform(0, h)),
                    "ax": float(rng.uniform(*self.size_range) * side / 2),
                    "ay": float(rng.uniform(*self.size_range) * side / 4),
                    "angle": float(rng.uniform(0, np.pi)),
                    "intensity": float(rng.uniform(*self.intensity_range)),
                }
            )
        return {"blobs": blobs}

    def apply(self, img, blobs=(), **params):
        if not blobs:
            return img
        h, w = img.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        alpha = np.zeros((h, w), dtype=np.float32)
        for b in blobs:
            c, s = np.cos(b["angle"]), np.sin(b["angle"])
            dx, dy = xx - b["cx"], yy - b["cy"]
            u = (c * dx + s * dy) / max(b["ax"], 1.0)
            v = (-s * dx + c * dy) / max(b["ay"], 1.0)
            alpha = np.maximum(alpha, b["intensity"] * np.exp(-(u * u + v * v)))
        alpha = alpha[..., None]
        out = img.astype(np.float32) * (1.0 - alpha) + 255.0 * alpha
        return np.clip(out, 0, 255).astype(np.uint8)

    def get_transform_init_args_names(self):
        return ("num_highlights", "size_range", "intensity_range")


def build_augmentations(cfg: dict | None) -> list:
    """Build the list of albumentations transforms from ``detector.augment`` in the config.
    Returns an empty list when augmentation is disabled. Each entry has its own probability."""
    if not cfg or not cfg.get("enabled", False):
        return []
    t: list = []
    if (c := cfg.get("brightness_contrast")) and c["p"] > 0:
        t.append(
            A.RandomBrightnessContrast(
                brightness_limit=c["brightness"], contrast_limit=c["contrast"], p=c["p"]
            )
        )
    if (c := cfg.get("motion_blur")) and c["p"] > 0:
        t.append(A.MotionBlur(blur_limit=tuple(c["blur_limit"]), p=c["p"]))
    if (c := cfg.get("defocus")) and c["p"] > 0:
        t.append(A.Defocus(radius=tuple(c["radius"]), p=c["p"]))
    if (c := cfg.get("noise")) and c["p"] > 0:
        t.append(A.GaussNoise(std_range=tuple(c["std"]), p=c["p"]))
    if (c := cfg.get("jpeg")) and c["p"] > 0:
        t.append(A.ImageCompression(quality_range=tuple(c["quality"]), p=c["p"]))
    if (c := cfg.get("glare")) and c["p"] > 0:
        t.append(GlareHighlight(tuple(c["num"]), tuple(c["size"]), tuple(c["intensity"]), p=c["p"]))
    if (c := cfg.get("occlusion")) and c["p"] > 0:
        t.append(
            A.CoarseDropout(
                num_holes_range=tuple(c["holes"]),
                hole_height_range=tuple(c["size"]),
                hole_width_range=tuple(c["size"]),
                fill=128,
                p=c["p"],
            )
        )
    return t
