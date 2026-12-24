"""Evaluate detector weights on TACO val and log the result.

python scripts/eval_detector.py                         # models/detector/best.pt
python scripts/eval_detector.py detector.weights=models/detector/detector-20261224-120000.pt
"""

from __future__ import annotations

import argparse
import sys
import time

from plastisight.config import REPO_ROOT, load_config, resolve_path
from plastisight.data.taco import yolo_dataset_version
from plastisight.detector.yolo import evaluate_yolo, ultralytics_device
from plastisight.device import pick_device
from plastisight.runlog import log_run
from plastisight.seeds import set_seed


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the item detector on TACO val")
    parser.add_argument("--notes", default="")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config("detector.yaml", overrides=args.overrides)
    set_seed(cfg["seed"], cfg["deterministic"])
    d = cfg["detector"]
    weights, data = REPO_ROOT / d["weights"], REPO_ROOT / d["train"]["data"]
    for p in (weights, data):
        if not p.is_file():
            print(f"Not found: {p}")
            return 1

    from ultralytics import YOLO

    device = ultralytics_device(pick_device(cfg["device"]))
    project = resolve_path(cfg, "runs_dir") / "detector" / time.strftime("eval-%Y%m%d-%H%M%S")
    metrics = evaluate_yolo(
        YOLO(str(weights)), data, d["imgsz"], device, cfg["num_workers"], project
    )
    record = log_run(
        kind="eval",
        stage="detector",
        config=cfg,
        seed=cfg["seed"],
        dataset_version=yolo_dataset_version(data),
        metrics=metrics,
        notes=args.notes,
        log_path=resolve_path(cfg, "experiment_log"),
        extra={"weights": str(weights)},
    )
    print("TACO val:")
    for k, v in metrics.items():
        print(f"  {k:<10} {v:.4f}")
    print(f"Logged as run {record['run_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
