"""Build the temporary dev set and reference gallery from LogoDet-3K, then split it.

    python scripts/build_devset.py

Writes data/dev/images/, data/dev/manifest.csv (no splits), data/dev/manifest_split.csv
(item-level splits) and data/gallery/<brand>/ reference logos. FOR TESTING CODE ONLY.
"""

from __future__ import annotations

import argparse
import json
import sys

from plastisight.config import CONFIG_DIR, REPO_ROOT, load_config
from plastisight.data.brands import load_brands
from plastisight.data.devset import build_devset
from plastisight.data.leakage import check_leakage
from plastisight.data.manifest import dataset_version, validate_manifest, write_manifest
from plastisight.data.splits import assign_splits, split_summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the temporary dev set")
    parser.add_argument("overrides", nargs="*", help="config overrides, e.g. seed=7")
    args = parser.parse_args()

    cfg = load_config("data.yaml", overrides=args.overrides)
    d = cfg["data"]
    root = REPO_ROOT / d["logodet"]["root"]
    if not root.is_dir():
        print(f"LogoDet-3K not found at {root}. Download and unzip it first.")
        return 1
    catalog = load_brands(CONFIG_DIR / "brands.yaml")
    out = REPO_ROOT / d["devset"]["out_dir"]

    stats = build_devset(
        root,
        catalog,
        out,
        REPO_ROOT / d["gallery_dir"],
        images_per_brand=d["devset"]["images_per_brand"],
        gallery_per_brand=d["devset"]["gallery_per_brand"],
        unknown_images=d["devset"]["unknown_images"],
        seed=cfg["seed"],
        verbose=True,
    )
    print("Dev set (TESTING ONLY):")
    print(json.dumps(stats, indent=2))
    if stats["not_found"]:
        print(
            f"\nNot found in LogoDet-3K: {stats['not_found']}. "
            "Fix their logodet_names in configs/brands.yaml."
        )

    report = validate_manifest(
        out / "manifest.csv", known_brands=set(catalog.names), image_root=out
    )
    print("\nValidator:", report.summary())
    if not report.ok:
        return 1

    rows = assign_splits(report.rows, d["splits"]["fractions"], seed=cfg["seed"])
    split_path = out / "manifest_split.csv"
    write_manifest(rows, split_path)
    print("\nSplits:")
    print(json.dumps(split_summary(rows), indent=2))
    issues = check_leakage(rows, image_root=out)
    print("\nLeakage check:", "passed" if not issues else "FAILED\n  - " + "\n  - ".join(issues))
    print(f"dataset_version: {dataset_version(split_path)}")
    return 0 if not issues else 1


if __name__ == "__main__":
    sys.exit(main())
