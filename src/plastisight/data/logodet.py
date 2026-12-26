"""LogoDet-3K: check the folder, crop every logo into per-brand folders, and split by brand.

Expected layout (official download, unzipped):

    LogoDet-3K/<Category>/<Brand>/<n>.jpg
    LogoDet-3K/<Category>/<Brand>/<n>.xml     (Pascal VOC boxes)

Brand-level split: whole brands go to train, val or test. The test brands are never seen while
training the logo model, so Recall@K on them measures how well the model handles NEW brands
(open-set retrieval), which is what happens with Sri Lankan brands later. Brands listed in
``brands.yaml`` (``logodet_names``) are always put in test for the same reason.
"""

from __future__ import annotations

import csv
import difflib
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
BRAND_SPLITS = ("train", "val", "test")


def slugify(name: str) -> str:
    """Folder-safe brand ID: ``"Coca-Cola"`` -> ``"coca-cola"``, ``"Lay's"`` -> ``"lays"``."""
    s = name.strip().lower().replace("'", "")
    s = re.sub(r"[^a-z0-9\-]+", "_", s).strip("_")
    return s or "brand"


@dataclass
class LogoSample:
    """One annotated LogoDet-3K image."""

    category: str
    brand: str  # folder name as in the dataset
    image_path: Path
    xml_path: Path


@dataclass
class LogoCrop:
    """One cropped logo (a row of crops.csv)."""

    crop_id: str
    brand: str  # brand ID (slug)
    brand_name: str  # original folder name
    category: str
    source_image: str  # relative to the LogoDet-3K root
    x1: int
    y1: int
    x2: int
    y2: int
    crop_path: str  # relative to the crops folder
    brand_split: str = ""


class Progress:
    """Prints a one-line progress counter (overwritten in place) so long scans never look stuck."""

    def __init__(self, label: str, enabled: bool = True, every: int = 2000):
        self.label, self.enabled, self.every, self.n = label, enabled, every, 0

    def step(self, k: int = 1) -> None:
        before, self.n = self.n, self.n + k
        if self.enabled and before // self.every != self.n // self.every:
            sys.stdout.write(f"\r  {self.label}: {self.n:,}")
            sys.stdout.flush()

    def done(self) -> None:
        if self.enabled:
            sys.stdout.write(f"\r  {self.label}: {self.n:,} (done)\n")
            sys.stdout.flush()


def resolve_root(root: str | Path) -> Path:
    """Accept a common unzip mistake: ``data/LogoDet-3K/LogoDet-3K/<Category>/...``.

    If ``root`` contains exactly one folder and no files, and that folder's name starts with
    "logodet", use that folder instead.
    """
    root = Path(root)
    if not root.is_dir():
        return root
    entries = [e for e in os.scandir(root) if not e.name.startswith(".")]
    if len(entries) == 1 and entries[0].is_dir() and entries[0].name.lower().startswith("logodet"):
        return Path(entries[0].path)
    return root


def find_samples(root: str | Path, verbose: bool = False) -> tuple[list[LogoSample], Counter]:
    """List every image+xml pair. Problems (xml without image, unexpected depth) are counted.

    Speed: the folder tree is listed once with ``os.walk`` (one directory listing per brand
    folder). We do not check each file separately, which is very slow on Windows with ~158,000
    images.
    """
    root = resolve_root(root)
    problems: Counter = Counter()
    samples = []
    progress = Progress("scanning annotation files", verbose)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()  # same order on every machine
        xmls = sorted(f for f in filenames if f.lower().endswith(".xml"))
        if not xmls:
            continue
        rel_dir = Path(dirpath).relative_to(root)
        images: dict[str, str] = {}
        for f in sorted(filenames):
            stem, ext = os.path.splitext(f)
            if ext.lower() in IMAGE_SUFFIXES:
                images.setdefault(stem, f)
        for x in xmls:
            progress.step()
            if len(rel_dir.parts) != 2:
                problems["unexpected_folder_depth"] += 1
                continue
            image = images.get(os.path.splitext(x)[0])
            if image is None:
                problems["xml_without_image"] += 1
                continue
            folder = Path(dirpath)
            samples.append(
                LogoSample(rel_dir.parts[0], rel_dir.parts[1], folder / image, folder / x)
            )
    progress.done()
    return samples, problems


def parse_voc(xml_path: str | Path) -> list[tuple[str, float, float, float, float]]:
    """Return [(object name, xmin, ymin, xmax, ymax), ...] from a Pascal VOC file."""
    tree = ET.parse(xml_path)
    boxes = []
    for obj in tree.getroot().iter("object"):
        bb = obj.find("bndbox")
        if bb is None:
            continue
        name = (obj.findtext("name") or "").strip()
        coords = [float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        boxes.append((name, *coords))
    return boxes


def check_folder(root: str | Path, verbose: bool = False) -> dict:
    """Summary of a LogoDet-3K folder without cropping anything."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(
            f"LogoDet-3K folder not found: {root}. Download it from the official repository "
            "and unzip it there (see docs/data_card.md)."
        )
    used_root = resolve_root(root)
    samples, problems = find_samples(used_root, verbose=verbose)
    n_boxes, bad_xml = 0, 0
    progress = Progress("reading boxes", verbose)
    for s in samples:
        progress.step()
        try:
            n_boxes += len(parse_voc(s.xml_path))
        except (ET.ParseError, TypeError, ValueError):
            bad_xml += 1
    progress.done()
    summary = {
        "root": str(used_root),
        "categories": len({s.category for s in samples}),
        "brands": len({(s.category, s.brand) for s in samples}),
        "images": len(samples),
        "boxes": n_boxes,
        "bad_xml": bad_xml,
        **dict(problems),
    }
    if not samples:
        summary["hint"] = (
            "No Category/Brand/<n>.xml files found. Check that the folder you pass contains "
            "the category folders (e.g. Food, Clothes) directly."
        )
    return summary


def brand_ids(samples: list[LogoSample]) -> dict[tuple[str, str], str]:
    """Map (category, folder name) -> unique brand ID. If two categories use the same brand
    name, the category is added to keep them apart."""
    by_slug: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for s in samples:
        by_slug[slugify(s.brand)].add((s.category, s.brand))
    ids = {}
    for slug, keys in by_slug.items():
        for cat, brand in keys:
            ids[(cat, brand)] = slug if len(keys) == 1 else f"{slugify(cat)}__{slug}"
    return ids


def crop_logos(
    root: str | Path,
    crops_dir: str | Path,
    min_side: int = 16,
    pad_fraction: float = 0.05,
    verbose: bool = False,
) -> tuple[list[LogoCrop], Counter]:
    """Crop every logo box into ``crops_dir/crops/<brand_id>/``. Existing crops are reused, so an
    interrupted run can be restarted."""
    root, crops_dir = resolve_root(root), Path(crops_dir)
    samples, problems = find_samples(root, verbose=verbose)
    ids = brand_ids(samples)
    crops: list[LogoCrop] = []
    progress = Progress("cropping images", verbose, every=1000)
    for s in samples:
        progress.step()
        try:
            boxes = parse_voc(s.xml_path)
        except (ET.ParseError, TypeError, ValueError):
            problems["bad_xml"] += 1
            continue
        if not boxes:
            continue
        brand_id = ids[(s.category, s.brand)]
        img = None
        for k, (_name, x1, y1, x2, y2) in enumerate(boxes):
            if img is None:
                with Image.open(s.image_path) as im:
                    img = im.convert("RGB")
            w, h = img.size
            pad_x, pad_y = (x2 - x1) * pad_fraction, (y2 - y1) * pad_fraction
            bx1, by1 = int(max(0, x1 - pad_x)), int(max(0, y1 - pad_y))
            bx2, by2 = int(min(w, x2 + pad_x)), int(min(h, y2 + pad_y))
            if bx2 - bx1 < min_side or by2 - by1 < min_side:
                problems["box_too_small"] += 1
                continue
            rel_src = s.image_path.relative_to(root).as_posix()
            crop_id = f"{brand_id}/{s.image_path.stem}_{k}"
            rel_crop = f"crops/{crop_id}.jpg"
            dest = crops_dir / rel_crop
            if not dest.is_file():
                dest.parent.mkdir(parents=True, exist_ok=True)
                img.crop((bx1, by1, bx2, by2)).save(dest, quality=95)
            crops.append(
                LogoCrop(
                    crop_id, brand_id, s.brand, s.category, rel_src, bx1, by1, bx2, by2, rel_crop
                )
            )
    return crops, problems


def split_brands(
    brand_category: dict[str, str],
    val_fraction: float,
    test_fraction: float,
    seed: int,
    reserved_test: set[str] | None = None,
) -> dict[str, str]:
    """Assign each brand to train / val / test, stratified by category.

    Within each category the brands are shuffled (seeded) and the first ones go to test and val,
    so every category is represented in the held-out brands. ``reserved_test`` brands always go to
    test and count towards the test share.
    """
    if val_fraction < 0 or test_fraction < 0 or val_fraction + test_fraction >= 1:
        raise ValueError("val and test fractions must be >= 0 and sum to less than 1")
    reserved_test = set(reserved_test or ())
    rng = np.random.default_rng(seed)
    by_cat: dict[str, list[str]] = defaultdict(list)
    for brand, cat in sorted(brand_category.items()):
        by_cat[cat].append(brand)

    result = {}
    for cat in sorted(by_cat):
        brands = by_cat[cat]
        n = len(brands)
        n_test = round(n * test_fraction)
        n_val = round(n * val_fraction)
        reserved = [b for b in brands if b in reserved_test]
        others = [brands[i] for i in rng.permutation(n) if brands[i] not in reserved_test]
        for b in reserved:
            result[b] = "test"
        n_test = max(0, n_test - len(reserved))
        for i, b in enumerate(others):
            if i < n_test:
                result[b] = "test"
            elif i < n_test + n_val:
                result[b] = "val"
            else:
                result[b] = "train"
    return result


def write_crops_csv(crops: list[LogoCrop], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(LogoCrop.__dataclass_fields__)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for c in crops:
            w.writerow(asdict(c))


def read_crops_csv(path: str | Path) -> list[LogoCrop]:
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("x1", "y1", "x2", "y2"):
            r[k] = int(r[k])
    return [LogoCrop(**r) for r in rows]


def crop_statistics(crops: list[LogoCrop]) -> dict:
    brands_per_split = defaultdict(set)
    crops_per_split: Counter = Counter()
    for c in crops:
        brands_per_split[c.brand_split].add(c.brand)
        crops_per_split[c.brand_split] += 1
    per_brand = Counter(c.brand for c in crops)
    counts = sorted(per_brand.values())
    return {
        "crops": len(crops),
        "brands": len(per_brand),
        "categories": len({c.category for c in crops}),
        "crops_per_brand_min": counts[0] if counts else 0,
        "crops_per_brand_median": counts[len(counts) // 2] if counts else 0,
        "crops_per_brand_max": counts[-1] if counts else 0,
        **{f"brands_{s}": len(brands_per_split[s]) for s in BRAND_SPLITS},
        **{f"crops_{s}": crops_per_split[s] for s in BRAND_SPLITS},
    }


def list_brand_folders(root: str | Path) -> dict[str, str]:
    """Brand folder name -> category, read from the top two folder levels only (fast)."""
    root = resolve_root(root)
    result = {}
    for cat in sorted(os.scandir(root), key=lambda e: e.name):
        if not cat.is_dir():
            continue
        for brand in sorted(os.scandir(cat.path), key=lambda e: e.name):
            if brand.is_dir():
                result[brand.name] = cat.name
    return result


def suggest_brand_folders(wanted: str, folders: list[str], n: int = 6) -> list[str]:
    """Folder names that look like ``wanted``: first those containing it (ignoring case and
    punctuation), then close spellings. Used to fix ``logodet_names`` in brands.yaml."""
    key = re.sub(r"[^a-z0-9]", "", wanted.lower())
    if not key:
        return []
    squashed = {f: re.sub(r"[^a-z0-9]", "", f.lower()) for f in folders}
    contains = sorted(f for f, sq in squashed.items() if key in sq or (sq and sq in key))
    close = difflib.get_close_matches(key, list(squashed.values()), n=n, cutoff=0.75)
    by_squash = {}
    for f, sq in squashed.items():
        by_squash.setdefault(sq, f)
    out = contains + [by_squash[c] for c in close if by_squash[c] not in contains]
    return out[:n]


def reserved_name_report(root: str | Path, catalog_names: dict[str, list[str]]) -> dict:
    """For each brands.yaml brand: which of its ``logodet_names`` exist as LogoDet-3K folders,
    and suggestions when none do. ``catalog_names`` maps brand -> logodet_names."""
    folders = list_brand_folders(root)
    slugs = {slugify(f): f for f in folders}
    report = {}
    for brand, names in catalog_names.items():
        found = sorted({slugs[slugify(n)] for n in names if slugify(n) in slugs})
        entry = {"found": found}
        if not found:
            sugg: list[str] = []
            for n in [brand, *names]:
                for f in suggest_brand_folders(n, list(folders)):
                    if f not in sugg:
                        sugg.append(f)
            entry["suggestions"] = sugg[:8]
        report[brand] = entry
    return report


def reserved_brand_ids(crops: list[LogoCrop], catalog_names: list[str]) -> set[str]:
    """Brand IDs whose ORIGINAL LogoDet-3K folder name matches one of ``catalog_names``.

    Matching on the folder name, not the brand ID, matters: when two categories have a folder with
    the same name (for example "Nestle" under Food and under Drinks), their IDs get a category
    prefix ("food__nestle"), which no longer equals the brands.yaml name.
    """
    wanted = {slugify(n) for n in catalog_names}
    return {c.brand for c in crops if slugify(c.brand_name) in wanted}


def check_reserved_held_out(crops: list[LogoCrop], catalog_names: dict[str, list[str]]) -> dict:
    """Check that every LogoDet-3K folder of every brands.yaml brand is in the test split only.

    ``catalog_names`` maps brand -> logodet_names. Returns ``{"folders": [...], "problems": [...]}``
    where each folder entry has the brand, the folder, its brand ID, the number of crops and the
    splits they are in. Any crop of a reserved folder outside ``test`` is a problem: the logo model
    would be trained or tuned on a brand the pipeline is later evaluated on.
    """
    folders, problems = [], []
    for brand, names in sorted(catalog_names.items()):
        wanted = {slugify(n) for n in names}
        matched = [c for c in crops if slugify(c.brand_name) in wanted]
        if names and not matched:
            problems.append(f"{brand}: none of {names} found among the crops")
        by_id: dict[str, list[LogoCrop]] = defaultdict(list)
        for c in matched:
            by_id[c.brand].append(c)
        for bid, cs in sorted(by_id.items()):
            splits = sorted({c.brand_split for c in cs})
            folders.append(
                {"brand": brand, "folder": cs[0].brand_name, "category": cs[0].category,
                 "brand_id": bid, "crops": len(cs), "splits": splits}
            )  # fmt: skip
            if splits != ["test"]:
                problems.append(
                    f"{brand}: folder {cs[0].brand_name!r} ({bid}) is in {splits}, "
                    "must be test only"
                )
    return {"folders": folders, "problems": problems}
