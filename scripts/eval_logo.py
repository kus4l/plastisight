"""Measure the logo stream on the dev set (or val rows of a manifest) and print a table.

    python scripts\\eval_logo.py                                   # fine-tuned model, windows
    python scripts\\eval_logo.py logo.proposals.mode=whole         # whole crop only
    python scripts\\eval_logo.py logo.model.weights=null --label pretrained   # baseline
    python scripts\\eval_logo.py --summary

The gallery must have been built with the same weights (scripts/build_gallery.py with the same
overrides). Each run is logged (stage "logo_dev_eval") and saved to runs/logo_eval/<label>.json.
Dev-set numbers are for engineering choices only, never reported results.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from plastisight.config import REPO_ROOT, load_config, resolve_path
from plastisight.data.manifest import dataset_version
from plastisight.imageio import load_rgb
from plastisight.logo.evaluate import evaluate_logo, summarize_logo, summary_table
from plastisight.logo.stream import build_logo_stream
from plastisight.runlog import log_run
from plastisight.text.compare import load_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the logo stream on the dev set")
    parser.add_argument("--manifest", default="data/dev/manifest.csv")
    parser.add_argument("--root", default=None)
    parser.add_argument("--use-detector", action="store_true")
    parser.add_argument("--label", default=None)
    parser.add_argument("--out-dir", default="runs/logo_eval")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--notes", default="")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir = out_dir if out_dir.is_absolute() else REPO_ROOT / out_dir
    if args.summary:
        print(summary_table(out_dir))
        return 0

    files = ["logo.yaml"] + (["detector.yaml"] if args.use_detector else [])
    cfg = load_config(*files, overrides=args.overrides)
    rows, root, partition, manifest = load_rows(args.manifest, args.root)
    print(f"{len(rows)} images from {manifest.name} (partition: {partition})")
    try:
        stream = build_logo_stream(cfg)
    except (FileNotFoundError, RuntimeError) as e:
        print(f"Cannot load the logo stream: {e}")
        return 1
    print(f"Logo stream: {stream.describe()}")

    crop_fn = None
    if args.use_detector:
        from plastisight.detector import build_detector

        detector = build_detector(cfg)

        def crop_fn(image):
            top = detector.detect(image)[0]
            return top.crop, top.is_fallback

    records = evaluate_logo(stream, ((r, load_rgb(root / r.image_path)) for r in rows), crop_fn)
    metrics = summarize_logo(records, set(stream.gallery.brands) if stream.gallery else set())
    m = cfg["logo"]
    label = args.label or "_".join(
        ["finetuned" if m["model"]["weights"] else "pretrained", m["proposals"]["mode"]]
        + (["det"] if args.use_detector else [])
    )
    record = log_run(
        kind="eval", stage="logo_dev_eval", config=cfg, seed=cfg["seed"],
        dataset_version=dataset_version(manifest), metrics=metrics,
        notes=args.notes or f"logo stream on {partition}",
        log_path=resolve_path(cfg, "experiment_log"),
        extra={"label": label, "partition": partition, "stream": stream.describe()},
    )  # fmt: skip
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{label}.json").write_text(
        json.dumps({"run_id": record["run_id"], "metrics": metrics, "records": records}, indent=1),
        encoding="utf-8",
    )
    for r in records[:8]:
        top3 = zip(r["brands"][:3], r["scores"][:3], strict=True)
        print(f"  {r['label']:10s} -> " + ", ".join(f"{b} {s:.2f}" for b, s in top3))
    print(f"Logged run {record['run_id']}\n")
    print(summary_table(out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
