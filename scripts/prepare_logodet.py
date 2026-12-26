"""Check LogoDet-3K, crop every logo into per-brand folders and make a brand-level split.

Download LogoDet-3K yourself from the official repository
(https://github.com/Wangjing1551/LogoDet-3K-Dataset) and unzip it to data/LogoDet-3K, then:

    python scripts/prepare_logodet.py --check-only   # just count categories, brands, images
    python scripts/prepare_logodet.py                # crop + split (takes a while; resumable)

Writes data/logodet_crops/crops/<brand>/*.jpg, crops.csv and brand_split.csv. Brands listed in
configs/brands.yaml (logodet_names) are always held out of training.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys

from plastisight.config import CONFIG_DIR, REPO_ROOT, load_config
from plastisight.data.brands import load_brands
from plastisight.data.logodet import (
    check_folder,
    check_reserved_held_out,
    crop_logos,
    crop_statistics,
    reserved_brand_ids,
    reserved_name_report,
    split_brands,
    write_crops_csv,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare LogoDet-3K logo crops")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("overrides", nargs="*", help="config overrides, e.g. seed=7")
    args = parser.parse_args()

    cfg = load_config("data.yaml", overrides=args.overrides)
    ld = cfg["data"]["logodet"]
    root = REPO_ROOT / ld["root"]
    out = REPO_ROOT / ld["crops_dir"]

    try:
        summary = check_folder(root, verbose=True)
    except FileNotFoundError as e:
        print(e)
        return 1
    print("LogoDet-3K folder check:")
    print(json.dumps(summary, indent=2))

    # Brands in brands.yaml must be found so they can be held out of logo-model training.
    catalog = load_brands(CONFIG_DIR / "brands.yaml")
    names = {b.name: b.logodet_names for b in catalog.brands if b.logodet_names}
    report = reserved_name_report(root, names)
    missing = {b: r for b, r in report.items() if not r["found"]}
    print("\nbrands.yaml brands found in LogoDet-3K (held out of training):")
    for b, r in report.items():
        print(f"  {b:<15} {', '.join(r['found']) if r['found'] else 'NOT FOUND'}")
    if missing:
        print("\nNot found. If one of these folders is the same brand, add its exact name to")
        print("logodet_names in configs/brands.yaml and run this script again:")
        for b, r in missing.items():
            print(f"  {b:<15} similar folders: {r['suggestions'] or 'none'}")
    if args.check_only:
        return 0

    print("\nCropping logos (existing crops are reused) ...")
    crops, problems = crop_logos(root, out, ld["min_crop_side"], ld["pad_fraction"], verbose=True)

    brand_category = {c.brand: c.category for c in crops}
    # Match on the original folder name, so category-prefixed IDs are held out too.
    reserved = reserved_brand_ids(crops, [n for b in catalog.brands for n in b.logodet_names])
    split = split_brands(
        brand_category,
        ld["val_brand_fraction"],
        ld["test_brand_fraction"],
        seed=cfg["seed"],
        reserved_test=reserved,
    )
    for c in crops:
        c.brand_split = split[c.brand]

    write_crops_csv(crops, out / "crops.csv")
    with (out / "brand_split.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["brand", "category", "brand_split", "reserved_by_brands_yaml"])
        for b in sorted(split):
            w.writerow([b, brand_category[b], split[b], b in reserved])

    stats = {**crop_statistics(crops), "reserved_brands_found": len(reserved), **dict(problems)}
    held_out = check_reserved_held_out(crops, names)
    print("\nReserved brand folders (must all be in test):")
    for f in held_out["folders"]:
        print(
            f"  {f['brand']:<12} {f['folder']!r:<16} {f['category']:<12} "
            f"{f['crops']:>5} crops  {f['splits']}"
        )
    for p in held_out["problems"]:
        print(f"  PROBLEM: {p}")
    print("\nLogo crop statistics:")
    print(json.dumps(stats, indent=2))
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
