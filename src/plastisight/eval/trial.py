"""A quick trial on a handful of new photos: does each stream read them, with each crop mode?

No settings are chosen and no scores are reported. With a few photos there is nothing to split or
tune on. The trial looks for problems before the real collection is evaluated:
- wrong labels or file names;
- brands missing from brands.yaml or from the reference gallery;
- crops that lose the logo or the text;
- streams that find nothing.

Three crop modes are compared (D055): ``crop`` (detector's top box), ``whole`` (whole photo) and
``both`` (crop and whole photo, higher score per brand).
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from plastisight.contracts import UNKNOWN
from plastisight.data.brands import normalize_text

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
TEMPLATE_COLUMNS = ["item_id", "image_id", "image_path", "brand", "damage_level",
                    "packaging_type", "source"]  # fmt: skip

MODES = {
    "crop": {"eval.use_detector": True, "eval.also_whole_image": False},
    "whole": {"eval.use_detector": False, "eval.also_whole_image": False},
    "both": {"eval.use_detector": True, "eval.also_whole_image": True},
}


def write_template(folder: Path, out: Path) -> int:
    """A manifest template listing every photo under ``folder``. Brand and damage level are left
    empty to fill in. item_id starts as the file name: give photos of the same item the same
    item_id. Refuses to overwrite an existing manifest. Returns the number of photos."""
    if out.exists():
        raise FileExistsError(f"{out} already exists; edit it, or delete it to start again")
    photos = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(TEMPLATE_COLUMNS)
        for p in photos:
            rel = p.relative_to(out.parent).as_posix()
            w.writerow([p.stem, p.stem, rel, "", "", "", "field"])
    return len(photos)


def top(scores: dict) -> tuple[str, float]:
    if not scores:
        return "-", 0.0
    b = max(scores, key=scores.get)
    return b, scores[b]


def summarize_mode(records: list[dict], gallery_brands: set[str]) -> dict[str, float]:
    """Counts for one crop mode: photos whose top text / top logo brand is the labelled one,
    among photos of brands the stream can name. Plain counts, not metrics."""
    known = [r for r in records if r["label"] != UNKNOWN]
    with_logo = [r for r in known if r["label"] in gallery_brands]
    return {
        "photos": float(len(records)),
        "brand_photos": float(len(known)),
        "text_found_any": float(sum(bool(r["text_scores"]) for r in known)),
        "text_right": float(sum(top(r["text_scores"])[0] == r["label"] for r in known)),
        "logo_photos": float(len(with_logo)),
        "logo_right": float(sum(top(r["logo_scores"])[0] == r["label"] for r in with_logo)),
    }


def name_key(name: str) -> str:
    """Spelling-insensitive key: "Coca-Cola", "coca cola" and "COCA_COLA" all give "cocacola";
    accents are removed ("Nestlé" -> "nestle")."""
    return re.sub(r"[^a-z0-9]", "", normalize_text(name))


def training_overlap(catalog, crops) -> list[str]:
    """Warnings for brands.yaml brands that also appear in the logo model's training or val
    brands. The model has then seen that brand's logo, so its logo results are optimistic.
    Matches LogoDet-3K folder names against each brand's name, display name, aliases and
    logodet_names (spelling-insensitive)."""
    by_slug: dict[str, set[str]] = {}
    for c in crops:
        by_slug.setdefault(name_key(c.brand_name), set()).add(c.brand_split)
    out = []
    for b in catalog.brands:
        names = {b.name, b.display_name, *b.aliases, *b.logodet_names}
        slugs = {name_key(n) for n in names} - {""}
        seen = sorted({s for slug in slugs for s in by_slug.get(slug, set())} - {"test"})
        if seen:
            out.append(f"{b.name}: a LogoDet-3K brand of the same name is in the logo model's "
                       f"{' and '.join(seen)} brands")  # fmt: skip
    return out
