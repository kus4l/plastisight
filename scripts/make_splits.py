"""Assign item-level train / val / calib / test splits to a manifest.

    python scripts/make_splits.py data/dev/manifest.csv data/dev/manifest_split.csv
    python scripts/make_splits.py in.csv out.csv seed=7

Refuses to re-split a manifest that already has splits unless --resplit is given, because
changing the test partition after looking at results would be a form of leakage.
Fractions come from configs/data.yaml (data.splits.fractions).
"""

from __future__ import annotations

import argparse
import json
import sys

from plastisight.config import load_config
from plastisight.contracts import Split
from plastisight.data.leakage import check_leakage
from plastisight.data.manifest import dataset_version, load_manifest, write_manifest
from plastisight.data.splits import assign_splits, split_summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Make item-level splits")
    parser.add_argument("manifest")
    parser.add_argument("output")
    parser.add_argument("--resplit", action="store_true", help="overwrite existing splits")
    parser.add_argument("overrides", nargs="*", help="config overrides, e.g. seed=7")
    args = parser.parse_args()

    cfg = load_config("data.yaml", overrides=args.overrides)
    rows = load_manifest(args.manifest)
    if any(r.split != Split.UNASSIGNED for r in rows) and not args.resplit:
        print(
            "This manifest already has splits. Use --resplit only if you are sure "
            "(never after looking at test results)."
        )
        return 1

    fractions = cfg["data"]["splits"]["fractions"]
    out_rows = assign_splits(rows, fractions, seed=cfg["seed"])
    issues = check_leakage(out_rows)
    if issues:
        print("Leakage check FAILED:\n  - " + "\n  - ".join(issues))
        return 1
    write_manifest(out_rows, args.output)

    print(f"Seed {cfg['seed']}, fractions {fractions}")
    print(json.dumps(split_summary(out_rows), indent=2))
    print("\nLeakage check: passed")
    print(f"dataset_version: {dataset_version(args.output)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
