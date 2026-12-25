"""Compare OCR engines through the full text stream on labelled images (default: the dev set).

    python scripts\\compare_ocr.py --engine easyocr
    python scripts\\compare_ocr.py --engine easyocr text.preprocess.glare_reduction=true
    .venv-paddle\\Scripts\\python scripts\\compare_ocr.py --engine paddleocr
    python scripts\\compare_ocr.py --summary            # table of every result so far

Each run writes runs/ocr_compare/<label>.json (per-image tokens and brands) and is logged to the
experiment log as an "eval" run with stage "text_ocr_compare". Only val rows, or a manifest with no
split assignments (the dev set), are used; test rows are never read (data rule 5).
Dev-set numbers are for choosing an engine only. They are never reported as results.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from plastisight.config import REPO_ROOT, load_config, resolve_path
from plastisight.data.manifest import dataset_version, load_manifest
from plastisight.imageio import load_rgb
from plastisight.runlog import log_run
from plastisight.text.compare import (
    SelectionError,
    evaluate,
    records_to_json,
    select_rows,
    summarize,
)
from plastisight.text.stream import build_text_stream

DEFAULT_OUT = "runs/ocr_compare"
COLUMNS = [
    ("known_top1", "right brand"),
    ("known_any", "right brand in list"),
    ("known_wrong", "wrong brand"),
    ("unknown_false_brand", "brand on unknown"),
    ("no_text", "no text"),
    ("latency_ms_mean", "ms/image"),
]


def print_summary(out_dir: Path) -> None:
    files = sorted(out_dir.glob("*.json"))
    if not files:
        print(f"No results in {out_dir} yet.")
        return
    print(f"{'run':28s} {'images':>6s} " + " ".join(f"{h:>19s}" for _, h in COLUMNS))
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        m = data["metrics"]
        cells = []
        for key, _ in COLUMNS:
            v = m.get(key)
            cells.append(f"{'-':>19s}" if v is None else f"{v:>19.0f}" if key.startswith("lat")
                         else f"{v:>19.2f}")  # fmt: skip
        print(f"{f.stem:28s} {int(m['images']):>6d} " + " ".join(cells))
    print("Dev-set numbers: for choosing an engine only, never for reporting.")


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
        print_summary(out_dir)
        return 0

    overrides = list(args.overrides)
    if args.engine:
        overrides.append(f"text.engine={args.engine}")
    files = ["text.yaml"] + (["detector.yaml"] if args.use_detector else [])
    cfg = load_config(*files, overrides=overrides)
    t = cfg["text"]

    manifest = Path(args.manifest)
    manifest = manifest if manifest.is_absolute() else REPO_ROOT / manifest
    if not manifest.exists():
        print(
            f"Manifest not found: {manifest}. Build the dev set first: "
            "python scripts/build_devset.py"
        )
        return 1
    root = Path(args.root) if args.root else manifest.parent
    try:
        rows, partition = select_rows(load_manifest(manifest, image_root=root))
    except SelectionError as e:
        print(f"Refusing to run: {e}")
        return 1
    if args.n:
        rows = rows[: args.n]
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

    records = evaluate(stream, ((r, load_rgb(root / r.image_path)) for r in rows), crop_fn)
    metrics = summarize(records)
    metrics["model_load_s"] = load_s

    for r in records[: args.examples]:
        shown = ", ".join(r.tokens[:6]) + (" ..." if len(r.tokens) > 6 else "")
        print(f"  {r.label:10s} -> {str(r.predicted):10s} {r.top_score:.2f}  [{shown}]")

    model = [t["rapidocr"]["model_type"]] if t["engine"] == "rapidocr" else []
    label = args.label or "_".join(
        [t["engine"]]
        + model
        + (["glare"] if t["preprocess"]["glare_reduction"] else [])
        + (["det"] if args.use_detector else [])
    )
    record = log_run(
        kind="eval",
        stage="text_ocr_compare",
        config=cfg,
        seed=cfg["seed"],
        dataset_version=dataset_version(manifest),
        metrics=metrics,
        notes=args.notes or f"OCR engine comparison on {partition}",
        log_path=resolve_path(cfg, "experiment_log"),
        extra={"label": label, "partition": partition, "stream": stream.describe()},
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{label}.json").write_text(
        json.dumps(
            {"run_id": record["run_id"], "metrics": metrics, "records": records_to_json(records)},
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"Logged run {record['run_id']}; details in {out_dir / (label + '.json')}")
    print()
    print_summary(out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
