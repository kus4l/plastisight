"""Save examples of the training-only degradation augmentation, to check by eye.

    python scripts/preview_augment.py --n 8

Writes runs/augment_preview/<image>_<k>.jpg: each TACO training image with 4 random versions of
the albumentations transforms from configs/detector.yaml. (Ultralytics' own rotation, mosaic etc.
are not shown here; they are applied on top during training.)
"""

from __future__ import annotations

import argparse
import sys

import albumentations as A
import numpy as np
from PIL import Image

from plastisight.config import REPO_ROOT, load_config, resolve_path
from plastisight.detector.augment import build_augmentations
from plastisight.imageio import load_rgb


def main() -> int:
    parser = argparse.ArgumentParser(description="Preview detector augmentation")
    parser.add_argument("--n", type=int, default=8, help="number of source images")
    parser.add_argument("--versions", type=int, default=4)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config("detector.yaml", overrides=args.overrides)
    transforms = build_augmentations(cfg["detector"]["augment"])
    if not transforms:
        print("Augmentation is disabled in the config.")
        return 1
    compose = A.Compose(transforms, seed=cfg["seed"])
    src = REPO_ROOT / "data" / "taco_yolo" / "images" / "train"
    paths = sorted(src.glob("*.jpg"))[: args.n]
    if not paths:
        print(f"No images in {src}. Run scripts/prepare_taco.py first.")
        return 1
    out = resolve_path(cfg, "runs_dir") / "augment_preview"
    out.mkdir(parents=True, exist_ok=True)
    for p in paths:
        img = load_rgb(p)
        scale = 640 / max(img.shape[:2])
        small = np.asarray(
            Image.fromarray(img).resize((int(img.shape[1] * scale), int(img.shape[0] * scale)))
        )
        row = [small] + [compose(image=small)["image"] for _ in range(args.versions)]
        Image.fromarray(np.concatenate(row, axis=1)).save(out / f"{p.stem}.jpg", quality=85)
    print(f"Saved {len(paths)} previews (original on the left) to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
