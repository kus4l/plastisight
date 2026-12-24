"""Check one or more manifests for leakage between partitions.

    python scripts/check_leakage.py data/dev/manifest_split.csv --image-root data/dev

Exit code 0 = no leakage, 1 = problems found.
"""

from __future__ import annotations

import argparse
import sys

from plastisight.data.leakage import check_leakage
from plastisight.data.manifest import load_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Check manifests for leakage")
    parser.add_argument("manifests", nargs="+")
    parser.add_argument("--image-root", help="also compare image file contents")
    args = parser.parse_args()

    failed = False
    for path in args.manifests:
        issues = check_leakage(load_manifest(path), image_root=args.image_root)
        if issues:
            failed = True
            print(f"{path}: LEAKAGE FOUND")
            for i in issues:
                print(f"  - {i}")
        else:
            print(f"{path}: no leakage")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
