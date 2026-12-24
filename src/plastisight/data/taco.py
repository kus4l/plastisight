"""Convert TACO (COCO-format litter annotations) to YOLO format with one class, ``item``.

TACO has 60 litter categories, but our detector only needs to find "a waste item", so every box
becomes class 0. The brand is decided later by the text and logo streams.

Image orientation: phone photos often store rotation in EXIF metadata instead of rotating the
pixels. TACO's own loader applies the EXIF rotation before using the boxes, so the boxes refer to
the rotated image. We therefore save a clean copy of every image with the rotation applied and the
EXIF removed, and check that its size matches the size in the annotation file. If the raw
(unrotated) size matches instead, we keep the raw pixels. If neither matches, the image is skipped
and counted, so nothing is trained on mis-aligned boxes.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

CLASS_NAMES = {0: "item"}


def load_coco(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        coco = json.load(f)
    for key in ("images", "annotations"):
        if key not in coco:
            raise ValueError(f"{path} is not a COCO annotation file (no '{key}')")
    return coco


def coco_box_to_yolo(
    box: list[float], width: int, height: int
) -> tuple[float, float, float, float] | None:
    """COCO [x, y, w, h] in pixels -> YOLO (cx, cy, w, h) in 0-1. Boxes are clipped to the image;
    boxes smaller than 1 pixel after clipping return None."""
    x, y, w, h = box
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + w), min(float(height), y + h)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return (
        (x1 + x2) / 2 / width,
        (y1 + y2) / 2 / height,
        (x2 - x1) / width,
        (y2 - y1) / height,
    )


def load_aligned_image(path: Path, width: int, height: int) -> tuple[Image.Image | None, str]:
    """Open an image so that its pixel size matches the annotation's (width, height).

    Returns (image, how) where how is "exif" (rotation applied), "raw" (kept as stored) or
    "mismatch" (image is None).
    """
    with Image.open(path) as im:
        im.load()
        raw = im.convert("RGB")
        rotated = ImageOps.exif_transpose(im).convert("RGB")
    if rotated.size == (width, height):
        return rotated, "exif"
    if raw.size == (width, height):
        return raw, "raw"
    return None, "mismatch"


def split_ids(ids: list[int], val_fraction: float, seed: int) -> dict[int, str]:
    """Random image-level train/val split (same seed -> same split)."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    ids = sorted(ids)
    order = np.random.default_rng(seed).permutation(len(ids))
    n_val = max(1, round(len(ids) * val_fraction)) if len(ids) > 1 else 0
    val = {ids[i] for i in order[:n_val]}
    return {i: ("val" if i in val else "train") for i in ids}


def convert_taco(
    annotations_path: str | Path,
    images_root: str | Path,
    out_dir: str | Path,
    val_fraction: float = 0.15,
    seed: int = 42,
    max_side: int = 2048,
) -> dict:
    """Write ``out_dir/images/{train,val}``, ``out_dir/labels/{train,val}`` and
    ``out_dir/taco.yaml``. Returns statistics."""
    coco = load_coco(annotations_path)
    images_root, out_dir = Path(images_root), Path(out_dir)

    boxes_by_image: dict[int, list[list[float]]] = {}
    for ann in coco["annotations"]:
        boxes_by_image.setdefault(ann["image_id"], []).append(ann["bbox"])

    assignment = split_ids([im["id"] for im in coco["images"]], val_fraction, seed)
    stats: Counter = Counter()
    boxes_per_split: Counter = Counter()

    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    for im in coco["images"]:
        src = images_root / im["file_name"]
        if not src.is_file():
            stats["missing_image"] += 1
            continue
        image, how = load_aligned_image(src, im["width"], im["height"])
        stats[f"orientation_{how}"] += 1
        if image is None:
            continue

        lines = []
        for box in boxes_by_image.get(im["id"], []):
            yolo = coco_box_to_yolo(box, im["width"], im["height"])
            if yolo is None:
                stats["box_too_small"] += 1
                continue
            lines.append("0 " + " ".join(f"{v:.6f}" for v in yolo))

        # YOLO labels are relative (0-1), so downscaling the image does not change them.
        if max(image.size) > max_side:
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            stats["downscaled"] += 1

        split = assignment[im["id"]]
        stem = im["file_name"].replace("\\", "/").rsplit(".", 1)[0].replace("/", "_")
        image.save(out_dir / "images" / split / f"{stem}.jpg", quality=95)
        (out_dir / "labels" / split / f"{stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        stats[f"images_{split}"] += 1
        boxes_per_split[split] += len(lines)

    write_dataset_yaml(out_dir)
    return {
        **dict(stats),
        "boxes_train": boxes_per_split["train"],
        "boxes_val": boxes_per_split["val"],
        "annotation_images": len(coco["images"]),
        "annotation_boxes": len(coco["annotations"]),
    }


def write_dataset_yaml(out_dir: Path) -> Path:
    """Ultralytics dataset file. ``path`` is absolute so training works from any folder."""
    path = out_dir / "taco.yaml"
    text = (
        f"path: {out_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n  0: item\n"
    )
    path.write_text(text, encoding="utf-8")
    return path


def draw_previews(out_dir: str | Path, n: int = 10, split: str = "val") -> list[Path]:
    """Draw the converted boxes on the first ``n`` images, for checking by eye."""
    out_dir = Path(out_dir)
    preview_dir = out_dir / "preview"
    preview_dir.mkdir(exist_ok=True)
    written = []
    for img_path in sorted((out_dir / "images" / split).glob("*.jpg"))[:n]:
        label = out_dir / "labels" / split / (img_path.stem + ".txt")
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            draw = ImageDraw.Draw(im)
            w, h = im.size
            for line in label.read_text(encoding="utf-8").splitlines():
                _, cx, cy, bw, bh = map(float, line.split())
                draw.rectangle(
                    [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h],
                    outline=(255, 0, 0),
                    width=max(2, w // 300),
                )
            dest = preview_dir / img_path.name
            im.save(dest, quality=85)
            written.append(dest)
    return written


def yolo_dataset_version(dataset_yaml: str | Path) -> str:
    """Fingerprint of a YOLO dataset (image names + label contents of both splits), used as
    ``dataset_version`` in the experiment log. Line endings are normalized, so Windows and Mac
    give the same value."""
    import hashlib

    import yaml

    dataset_yaml = Path(dataset_yaml)
    cfg = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    root = Path(cfg.get("path") or dataset_yaml.parent)
    h = hashlib.sha256()
    for split in ("train", "val"):
        img_dir = root / cfg[split]
        label_dir = root / str(cfg[split]).replace("images", "labels", 1)
        for img in sorted(p.name for p in img_dir.glob("*.jpg")):
            h.update(f"{split}/{img}\n".encode())
            label = label_dir / (Path(img).stem + ".txt")
            if label.is_file():
                h.update(label.read_bytes().replace(b"\r\n", b"\n"))
    return f"{dataset_yaml.stem}-{h.hexdigest()[:12]}"
