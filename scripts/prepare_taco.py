"""Download TACO and convert it to YOLO format with a single class, ``item``.

    python scripts/prepare_taco.py                 # clone + download + convert
    python scripts/prepare_taco.py --skip-download # only convert (images already downloaded)
    python scripts/prepare_taco.py --preview 10    # also draw boxes on 10 val images to check

Steps:
1. git clone https://github.com/pedropro/TACO into data/taco/repo (skipped if it exists)
2. run TACO's own download.py (about 1500 images, roughly 2.5 GB; safe to re-run, it resumes)
3. convert to data/taco_yolo/ with a seeded train/val split and print statistics
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

from plastisight.config import REPO_ROOT, load_config
from plastisight.data.taco import convert_taco, draw_previews


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and convert TACO")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--preview", type=int, default=0, help="draw boxes on N val images")
    parser.add_argument("overrides", nargs="*", help="config overrides, e.g. seed=7")
    args = parser.parse_args()

    cfg = load_config("data.yaml", overrides=args.overrides)
    t = cfg["data"]["taco"]
    repo = REPO_ROOT / t["repo_dir"]
    out = REPO_ROOT / t["out_dir"]

    if not args.skip_download:
        if not (repo / "download.py").is_file():
            repo.parent.mkdir(parents=True, exist_ok=True)
            print(f"Cloning {t['repo_url']} -> {repo}")
            subprocess.run(["git", "clone", "--depth", "1", t["repo_url"], str(repo)], check=True)
        print("Downloading TACO images (resumes if interrupted) ...")
        subprocess.run(
            [sys.executable, "download.py", "--dataset_path", "./data/annotations.json"],
            cwd=repo,
            check=True,
        )

    annotations = repo / "data" / "annotations.json"
    if not annotations.is_file():
        print(f"Not found: {annotations}. Run without --skip-download first.")
        return 1

    print(f"Converting to YOLO format in {out} ...")
    stats = convert_taco(
        annotations,
        images_root=repo / "data",
        out_dir=out,
        val_fraction=t["val_fraction"],
        seed=cfg["seed"],
        max_side=t["max_side"],
    )
    print("\nTACO statistics:")
    print(json.dumps(stats, indent=2, sort_keys=True))
    (out / "stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True), encoding="utf-8")
    if stats.get("orientation_mismatch"):
        print(f"\nWarning: {stats['orientation_mismatch']} images skipped (size mismatch).")
    if args.preview:
        paths = draw_previews(out, n=args.preview)
        print(f"\nPreviews written to {paths[0].parent if paths else out / 'preview'}")
    print(f"\nDataset file for training: {out / 'taco.yaml'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
