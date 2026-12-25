"""Compare OCR engines through the full text stream on labelled images (default: the dev set).

    python scripts\\compare_ocr.py --engine rapidocr
    python scripts\\compare_ocr.py --engine easyocr text.preprocess.glare_reduction=true
    .venv-paddle\\Scripts\\python scripts\\compare_ocr.py --engine paddleocr
    python scripts\\compare_ocr.py --summary            # table of every result so far

Each run writes runs/ocr_compare/<label>.json (per-image tokens and brands) and is logged to the
experiment log as an "eval" run with stage "text_ocr_compare". Only val rows, or a manifest with no
split assignments (the dev set), are used; test rows are never read (data rule 5).
Dev-set numbers are for choosing an engine only. They are never reported as results.
To try several speed settings in one go, use scripts/ocr_speed_grid.py.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from plastisight.config import REPO_ROOT, load_config
from plastisight.data.manifest import dataset_version
from plastisight.imageio import load_rgb
from plastisight.text.compare import load_rows, run_logged, summary_table
from plastisight.text.stream import build_text_stream

DEFAULT_OUT = "runs/ocr_compare"


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare OCR engines through the text stream")
    parser.add_argument("--engine", choices=["easyocr", "paddleocr", "rapidocr", "none"])
    parser.add_argument("--manifest", default="data/dev/manifest.csv")
    parser.add_argument("--root", default=None, help="image root (default: the manifest's folder)")
    parser.add_argument("--n", type=int, default=0, help="use only the first N rows (0 = all)")
    parser.add_argument(
        "--use-detector", action="store_true", help="read the detector's top crop, not the photo"
    )
    parser.add_argument("--label", default=None, help="name for the result file")
    parser.add_argument("--examples", type=int, default=8, help="print this many example rows")
    parser.add_argument("--summary", action="store_true", help="only print the results table")
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    parser.add_argument("--notes", default="")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir = out_dir if out_dir.is_absolute() else REPO_ROOT / out_dir

    if args.summary:
        print(summary_table(out_dir))
        return 0

    overrides = list(args.overrides)
    if args.engine:
        overrides.append(f"text.engine={args.engine}")
    files = ["text.yaml"] + (["detector.yaml"] if args.use_detector else [])
    cfg = load_config(*files, overrides=overrides)
    t = cfg["text"]

    rows, root, partition, manifest = load_rows(args.manifest, args.root, args.n)
    print(f"{len(rows)} images from {manifest.name} (partition: {partition})")

    t0 = time.perf_counter()
    stream = build_text_stream(cfg)
    load_s = time.perf_counter() - t0
    print(f"Loaded {stream.describe()} in {load_s:.1f} s")

    crop_fn = None
    if args.use_detector:
        from plastisight.detector import build_detector

        detector = build_detector(cfg)

        def crop_fn(image):
            top = detector.detect(image)[0]
            return top.crop, top.is_fallback

    model = [t["rapidocr"]["model_type"]] if t["engine"] == "rapidocr" else []
    label = args.label or "_".join(
        [t["engine"]]
        + model
        + (["glare"] if t["preprocess"]["glare_reduction"] else [])
        + (["det"] if args.use_detector else [])
    )
    record, _, records = run_logged(
        cfg,
        stream,
        ((r, load_rgb(root / r.image_path)) for r in rows),
        label=label,
        partition=partition,
        dataset_version=dataset_version(manifest),
        out_dir=out_dir,
        notes=args.notes,
        crop_fn=crop_fn,
        extra={"model_load_s": load_s},
    )
    for r in records[: args.examples]:
        shown = ", ".join(r.tokens[:6]) + (" ..." if len(r.tokens) > 6 else "")
        print(f"  {r.label:10s} -> {str(r.predicted):10s} {r.top_score:.2f}  [{shown}]")
    print(f"Logged run {record['run_id']}; details in {out_dir / (label + '.json')}")
    print()
    print(summary_table(out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
