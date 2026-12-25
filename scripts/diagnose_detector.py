"""Explain whole-image fallbacks and measure the main-item hit rate on TACO val.

    python scripts\\diagnose_detector.py              # all val images
    python scripts\\diagnose_detector.py --n 60       # a random sample (seeded), all batches

Prints, for the current config and a small grid of settings: how often the detector falls back
and why (no box above the confidence threshold, or boxes too small), and how often the top box
lands on a real item / on the largest item. The run is logged as an "eval" run.
Choosing conf / min_area from this uses TACO val only, never field data.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import yaml
from PIL import Image

from plastisight.config import REPO_ROOT, load_config, resolve_path
from plastisight.data.taco import yolo_dataset_version
from plastisight.detector.diagnose import ImageRecord, diagnose, yolo_labels_to_xyxy
from plastisight.detector.yolo import YoloDetector
from plastisight.device import pick_device
from plastisight.imageio import load_rgb
from plastisight.runlog import log_run

CONFS = [0.05, 0.1, 0.15, 0.25]
MIN_AREAS = [0.0, 0.002, 0.005, 0.01]


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose detector fallbacks on TACO val")
    parser.add_argument("--n", type=int, default=0, help="random sample size (0 = all)")
    parser.add_argument("--notes", default="")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config("detector.yaml", overrides=args.overrides)
    d = cfg["detector"]
    data_yaml = REPO_ROOT / d["train"]["data"]
    ds = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = REPO_ROOT / ds["path"]
    img_dir, label_dir = root / ds["val"], root / str(ds["val"]).replace("images", "labels", 1)
    paths = sorted(img_dir.glob("*.jpg"))
    if args.n and args.n < len(paths):
        rng = np.random.default_rng(cfg["seed"])
        paths = [paths[i] for i in sorted(rng.choice(len(paths), args.n, replace=False))]

    # conf 0.001 = keep every raw box; the filters are replayed in diagnose().
    det = YoloDetector(
        REPO_ROOT / d["weights"],
        imgsz=d["imgsz"],
        conf=0.001,
        iou=d["iou"],
        device=pick_device(cfg["device"]),
        max_detections=50,
    )
    records = []
    t0 = time.time()
    for i, p in enumerate(paths, 1):
        image = load_rgb(p)
        boxes, scores = det._raw_detect(image)
        with Image.open(p) as im:
            w, h = im.size
        label = label_dir / (p.stem + ".txt")
        lines = label.read_text(encoding="utf-8").splitlines() if label.is_file() else []
        records.append(ImageRecord(p.name, w, h, yolo_labels_to_xyxy(lines, w, h), boxes, scores))
        if i % 25 == 0:
            print(f"  {i}/{len(paths)} images", flush=True)

    result = diagnose(records, CONFS, MIN_AREAS, d["conf"], d["min_box_fraction"])
    out = resolve_path(cfg, "runs_dir") / "detector_diagnosis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    cur, gt = result["current"], result["ground_truth"]
    print(
        f"\n{len(records)} val images ({time.time() - t0:.0f} s), "
        f"current conf={d['conf']}, min_area={d['min_box_fraction']}"
    )
    print(
        f"  fallback rate        {cur['fallback_rate']:.2f}  "
        f"(below conf {cur['fallback_below_conf']:.2f}, too small {cur['fallback_too_small']:.2f})"
    )
    print(f"  hit rate (any item)  {cur['hit_rate']:.2f}")
    print(f"  main-item hit rate   {cur['main_item_hit_rate']:.2f}")
    print("\nGround truth:")
    for k, v in gt.items():
        print(f"  {k:<42} {v}")
    print(f"\n{'setting':<22}{'fallback':>9}{'<conf':>7}{'small':>7}{'hit':>7}{'main':>7}")
    for name, r in result["grid"].items():
        print(
            f"{name:<22}{r['fallback_rate']:>9.2f}{r['fallback_below_conf']:>7.2f}"
            f"{r['fallback_too_small']:>7.2f}{r['hit_rate']:>7.2f}{r['main_item_hit_rate']:>7.2f}"
        )

    record = log_run(
        kind="eval",
        stage="detector_diagnosis",
        config=cfg,
        seed=cfg["seed"],
        dataset_version=yolo_dataset_version(data_yaml),
        metrics=result,
        notes=args.notes,
        log_path=resolve_path(cfg, "experiment_log"),
        extra={"images": [r.name for r in records], "weights": str(REPO_ROOT / d["weights"])},
    )
    print(f"\nSaved {out / 'summary.json'}; logged as run {record['run_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
