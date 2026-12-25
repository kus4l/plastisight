"""Check that the LogoDet-3K brand split is safe to train the logo model on.

    python scripts\\check_logo_split.py

Prints every LogoDet-3K folder of every brands.yaml brand (for example "pepsi jazz" and
"pepsi lime" for pepsi) with its split, and exits with code 1 if any of them is not in test only,
if a brand sits in two splits, or if a crop has no split. train_logo.py runs the same check before
it trains.
"""

from __future__ import annotations

import sys
from collections import Counter

from plastisight.config import CONFIG_DIR, REPO_ROOT, load_config
from plastisight.data.brands import load_brands
from plastisight.data.logodet import read_crops_csv
from plastisight.logo.data import LogoSplitError, check_split_for_training


def print_report(report: dict) -> None:
    print("Reserved brands.yaml folders in LogoDet-3K (must be test only):")
    for f in report["folders"]:
        print(
            f"  {f['brand']:<12} {f['folder']!r:<18} {f['category']:<14} "
            f"{f['crops']:>5} crops  {', '.join(f['splits'])}"
        )


def main() -> int:
    cfg = load_config("logo.yaml", overrides=sys.argv[1:])
    t = cfg["logo"]["train"]
    path = REPO_ROOT / t["crops_csv"]
    if not path.is_file():
        print(f"{path} not found; run scripts/prepare_logodet.py first")
        return 1
    crops = read_crops_csv(path)
    counts = Counter(c.brand_split for c in crops)
    brands = {s: len({c.brand for c in crops if c.brand_split == s}) for s in counts}
    print(f"{len(crops)} crops: " + ", ".join(f"{s} {counts[s]} crops / {brands[s]} brands"
                                             for s in sorted(counts)))  # fmt: skip
    try:
        report = check_split_for_training(crops, load_brands(CONFIG_DIR / "brands.yaml"))
    except LogoSplitError as e:
        print(f"NOT SAFE: {e}")
        return 1
    print_report(report)
    print(f"OK: {len(report['folders'])} reserved folders, all held out in test.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
