"""Build the temporary development set from LogoDet-3K.

FOR TESTING THE CODE ONLY. These are clean product photos, not damaged waste, so no result on
this set may be reported as an evaluation result (source = ``dev`` in the manifest).

For each brand in brands.yaml that has ``logodet_names``:
- ``gallery_per_brand`` LogoDet-3K images are used to crop reference logos into the gallery
  (``gallery_dir/<brand>/``);
- ``images_per_brand`` OTHER images of that brand become dev query images.
So no image is both a reference logo and a query. A few images of brands not in brands.yaml
are added with the label ``unknown`` so the "no known brand" and defer paths can be tested.
Every dev image is its own item.
"""

from __future__ import annotations

import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from plastisight.contracts import UNKNOWN, ManifestRow, Source
from plastisight.data.brands import BrandCatalog
from plastisight.data.logodet import LogoSample, find_samples, parse_voc, resolve_root, slugify
from plastisight.data.manifest import write_manifest


def _crop_reference_logos(sample: LogoSample, dest_dir: Path, min_side: int = 16) -> int:
    boxes = parse_voc(sample.xml_path)
    written = 0
    with Image.open(sample.image_path) as im:
        im = im.convert("RGB")
        for k, (_n, x1, y1, x2, y2) in enumerate(boxes):
            if x2 - x1 < min_side or y2 - y1 < min_side:
                continue
            dest_dir.mkdir(parents=True, exist_ok=True)
            im.crop((int(x1), int(y1), int(x2), int(y2))).save(
                dest_dir / f"{slugify(sample.brand)}_{sample.image_path.stem}_{k}.jpg", quality=95
            )
            written += 1
    return written


def build_devset(
    logodet_root: str | Path,
    catalog: BrandCatalog,
    out_dir: str | Path,
    gallery_dir: str | Path,
    images_per_brand: int = 12,
    gallery_per_brand: int = 5,
    unknown_images: int = 24,
    seed: int = 42,
    verbose: bool = False,
) -> dict:
    """Copy images into ``out_dir/images``, write ``out_dir/manifest.csv`` and fill the gallery.
    Returns statistics, including brands whose LogoDet-3K names were not found."""
    out_dir, gallery_dir = Path(out_dir), Path(gallery_dir)
    samples, _ = find_samples(resolve_root(logodet_root), verbose=verbose)
    by_name: dict[str, list[LogoSample]] = defaultdict(list)
    for s in samples:
        by_name[slugify(s.brand)].append(s)

    rng = np.random.default_rng(seed)
    rows: list[ManifestRow] = []
    stats: dict = {"brands": {}, "not_found": [], "gallery_logos": 0}
    used_names: set[str] = set()

    def add_image(sample: LogoSample, brand: str, parent: str | None, item_id: str) -> None:
        rel = f"images/{brand}/{slugify(sample.brand)}_{sample.image_path.stem}"
        rel += sample.image_path.suffix.lower()
        dest = out_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sample.image_path, dest)
        rows.append(
            ManifestRow(
                item_id=item_id,
                image_id=item_id,
                image_path=rel,
                brand=brand,
                parent_company=parent,
                source=Source.DEV,
            )
        )

    for brand in catalog.brands:
        names = {slugify(n) for n in brand.logodet_names}
        used_names |= names
        pool = sorted(
            (s for n in names for s in by_name.get(n, [])), key=lambda s: str(s.image_path)
        )
        if not pool:
            if brand.logodet_names:
                stats["not_found"].append(brand.name)
            continue
        order = [pool[i] for i in rng.permutation(len(pool))]
        gallery_part = order[:gallery_per_brand]
        query_part = order[gallery_per_brand : gallery_per_brand + images_per_brand]
        for s in gallery_part:
            stats["gallery_logos"] += _crop_reference_logos(s, gallery_dir / brand.name)
        for i, s in enumerate(query_part):
            add_image(s, brand.name, brand.parent_company, f"dev-{brand.name}-{i:03d}")
        stats["brands"][brand.name] = {
            "queries": len(query_part),
            "gallery_images": len(gallery_part),
        }

    others = sorted(
        (s for n, ss in by_name.items() if n not in used_names for s in ss),
        key=lambda s: str(s.image_path),
    )
    picked = [others[i] for i in rng.permutation(len(others))[:unknown_images]]
    for i, s in enumerate(picked):
        add_image(s, UNKNOWN, None, f"dev-unknown-{i:03d}")
    stats["unknown"] = len(picked)
    stats["images"] = len(rows)

    write_manifest(rows, out_dir / "manifest.csv")
    (out_dir / "README.txt").write_text(
        "TEMPORARY DEV SET built from LogoDet-3K. For testing code only.\n"
        "Never report results on this set as evaluation results.\n",
        encoding="utf-8",
    )
    return stats
