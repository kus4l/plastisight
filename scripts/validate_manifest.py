"""Check a manifest CSV and print dataset statistics.

    python scripts/validate_manifest.py path/to/manifest.csv
    python scripts/validate_manifest.py manifest.csv --image-root data/field \
        --brands configs/brands.yaml

Exit code 0 = valid, 1 = problems found (they are all listed).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter

import yaml

from plastisight.data.manifest import dataset_version, validate_manifest


def load_brand_names(path: str) -> set[str]:
    """Brand names from a brands YAML file (a list of entries with a ``name`` key under
    ``brands:``). The full brands.yaml format is defined in Step 3."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return {str(b["name"]) for b in data.get("brands", [])}


def print_stats(rows) -> None:
    def show(title: str, counter: Counter) -> None:
        print(f"\n{title}:")
        for key, n in sorted(counter.items(), key=lambda kv: (-kv[1], str(kv[0]))):
            print(f"  {key!s:<20} {n}")

    print(f"\nImages: {len(rows)}   Items: {len({r.item_id for r in rows})}")
    show("By source", Counter(r.source.value for r in rows))
    show("By split (images)", Counter(r.split.value for r in rows))
    show("By brand (images)", Counter(r.brand for r in rows))
    show(
        "By damage level (images)",
        Counter(r.damage_level.name.lower() if r.damage_level is not None else "-" for r in rows),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifest")
    parser.add_argument("--image-root", help="Folder that image_path values are relative to")
    parser.add_argument("--brands", help="brands YAML file; brands must be listed there")
    args = parser.parse_args()

    known = load_brand_names(args.brands) if args.brands else None
    report = validate_manifest(args.manifest, known_brands=known, image_root=args.image_root)
    print(report.summary())
    if report.rows:
        print_stats(report.rows)
    if report.ok:
        print(f"\ndataset_version: {dataset_version(args.manifest)}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
