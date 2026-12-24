"""Tiny synthetic datasets so data scripts can be tested without downloading anything."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

# (category, brand folder name). Coca-Cola, pepsi jazz, pepsi lime and Nestle match
# logodet_names in configs/brands.yaml; plain "Pepsi" does not (as in the real LogoDet-3K).
LOGODET_BRANDS = [
    ("Drinks", "Coca-Cola"),
    ("Drinks", "Pepsi"),
    ("Food", "pepsi jazz"),
    ("Food", "pepsi lime"),
    ("Drinks", "Sprite"),
    ("Food", "Nestle"),
    ("Food", "Lay's"),
    ("Food", "Pringles"),
    *[("Drinks", f"OtherDrink{i}") for i in range(6)],
    *[("Food", f"OtherFood{i}") for i in range(6)],
    ("Clothes", "Acme"),
    ("Clothes", "Zeta"),
]


def noise_image(path: Path, size: tuple[int, int], seed: int) -> None:
    """Save a random-noise RGB image (different seed -> different file content)."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path, quality=90)


def voc_xml(path: Path, name: str, size: tuple[int, int], boxes: list[tuple[int, int, int, int]]):
    objs = "".join(
        f"<object><name>{name}</name><bndbox><xmin>{b[0]}</xmin><ymin>{b[1]}</ymin>"
        f"<xmax>{b[2]}</xmax><ymax>{b[3]}</ymax></bndbox></object>"
        for b in boxes
    )
    path.write_text(
        f"<annotation><size><width>{size[0]}</width><height>{size[1]}</height></size>{objs}"
        "</annotation>",
        encoding="utf-8",
    )


def make_logodet(root: Path, images_per_brand: int = 20) -> Path:
    """LogoDet-3K-like folder: root/<Category>/<Brand>/<n>.jpg + <n>.xml."""
    seed = 0
    for cat, brand in LOGODET_BRANDS:
        for n in range(1, images_per_brand + 1):
            seed += 1
            folder = root / cat / brand
            noise_image(folder / f"{n}.jpg", (96, 64), seed)
            boxes = [(10, 10, 60, 50)]
            if n % 5 == 0:
                boxes.append((70, 5, 80, 12))  # tiny box, should be skipped
            voc_xml(folder / f"{n}.xml", brand, (96, 64), boxes)
    return root


def make_taco(root: Path) -> tuple[Path, Path]:
    """TACO-like COCO file + images. Returns (annotations.json, images_root)."""
    images_root = root / "data"
    images = []
    anns = []
    # 0: normal landscape image
    noise_image(images_root / "batch_1/000000.jpg", (80, 40), 1)
    images.append({"id": 0, "file_name": "batch_1/000000.jpg", "width": 80, "height": 40})
    anns.append({"id": 0, "image_id": 0, "bbox": [10, 5, 20, 10], "category_id": 1})
    anns.append({"id": 1, "image_id": 0, "bbox": [70, 30, 30, 30], "category_id": 1})  # clipped
    anns.append({"id": 2, "image_id": 0, "bbox": [0, 0, 0.5, 0.5], "category_id": 1})  # tiny
    # 1: stored landscape with EXIF "rotate 90", annotated in the rotated (portrait) frame
    p = images_root / "batch_1/000001.jpg"
    noise_image(p, (80, 40), 2)
    with Image.open(p) as im:
        exif = Image.Exif()
        exif[0x0112] = 6
        im.save(p, exif=exif)
    images.append({"id": 1, "file_name": "batch_1/000001.jpg", "width": 40, "height": 80})
    anns.append({"id": 3, "image_id": 1, "bbox": [5, 10, 20, 40], "category_id": 2})
    # 2: size in annotation matches nothing -> skipped
    noise_image(images_root / "batch_2/000002.jpg", (50, 50), 3)
    images.append({"id": 2, "file_name": "batch_2/000002.jpg", "width": 99, "height": 77})
    anns.append({"id": 4, "image_id": 2, "bbox": [1, 1, 10, 10], "category_id": 1})
    # 3: listed but not downloaded
    images.append({"id": 3, "file_name": "batch_2/000003.jpg", "width": 50, "height": 50})
    # 4-9: more normal images so both splits get some
    for i in range(4, 10):
        noise_image(images_root / f"batch_3/{i:06d}.jpg", (64, 64), 10 + i)
        images.append({"id": i, "file_name": f"batch_3/{i:06d}.jpg", "width": 64, "height": 64})
        anns.append({"id": 10 + i, "image_id": i, "bbox": [8, 8, 30, 30], "category_id": 3})
    ann_path = images_root / "annotations.json"
    ann_path.write_text(json.dumps({"images": images, "annotations": anns, "categories": []}))
    return ann_path, images_root


def make_yolo_dataset(root: Path, n_train: int = 8, n_val: int = 4) -> Path:
    """Tiny single-class YOLO dataset: a red rectangle ("item") on a dark noisy background.
    Returns the dataset YAML path."""
    rng = np.random.default_rng(0)
    for split, n in (("train", n_train), ("val", n_val)):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img = rng.integers(0, 60, (96, 128, 3), dtype=np.uint8)
            x1, y1 = int(rng.integers(5, 50)), int(rng.integers(5, 40))
            w, h = int(rng.integers(30, 60)), int(rng.integers(25, 45))
            img[y1 : y1 + h, x1 : x1 + w] = [220, 40, 40]
            Image.fromarray(img).save(root / "images" / split / f"{i}.jpg")
            (root / "labels" / split / f"{i}.txt").write_text(
                f"0 {(x1 + w / 2) / 128:.4f} {(y1 + h / 2) / 96:.4f} {w / 128:.4f} {h / 96:.4f}\n"
            )
    yaml_path = root / "taco.yaml"
    yaml_path.write_text(
        f"path: {root.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: item\n"
    )
    return yaml_path
