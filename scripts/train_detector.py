"""Fine-tune the single-class YOLO item detector on TACO and log the run.

    python scripts/train_detector.py
    python scripts/train_detector.py --notes "smoke test" \
        detector.train.epochs=1 detector.train.fraction=0.1

What it does:
1. loads configs/base.yaml + configs/detector.yaml (+ overrides) and fixes the seed
2. fine-tunes the COCO-pretrained model on data/taco_yolo with the training-only augmentation
3. evaluates the best checkpoint on TACO val (mAP@0.5, mAP@0.5:0.95, precision, recall)
4. copies the best weights to models/detector/ and appends the run to runs/experiments.jsonl
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

from plastisight.config import REPO_ROOT, load_config, resolve_path
from plastisight.data.taco import yolo_dataset_version
from plastisight.detector.augment import build_augmentations
from plastisight.detector.yolo import evaluate_yolo, ultralytics_device
from plastisight.device import cuda_build_problem, pick_device
from plastisight.runlog import log_run
from plastisight.seeds import set_seed


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the item detector")
    parser.add_argument("--notes", default="", help="free text stored with the run")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="train on the CPU even though an NVIDIA GPU is present",
    )
    parser.add_argument("overrides", nargs="*", help="config overrides, e.g. seed=7")
    args = parser.parse_args()

    cfg = load_config("detector.yaml", overrides=args.overrides)
    problem = cuda_build_problem()
    if problem and not args.allow_cpu and cfg["device"] in ("auto", "cuda"):
        print(f"Stopping: {problem}\n(Use --allow-cpu to train on the CPU anyway.)")
        return 1
    seed = cfg["seed"]
    set_seed(seed, cfg["deterministic"])
    device = ultralytics_device(pick_device(cfg["device"]))
    d, t = cfg["detector"], cfg["detector"]["train"]
    data = REPO_ROOT / t["data"]
    if not data.is_file():
        print(f"Dataset file not found: {data}. Run scripts/prepare_taco.py first.")
        return 1
    dataset_version = yolo_dataset_version(data)

    from ultralytics import YOLO

    run_name = time.strftime("detector-%Y%m%d-%H%M%S")
    project = resolve_path(cfg, "runs_dir") / "detector"
    model = YOLO(t["model"])
    started = time.time()
    model.train(
        data=str(data),
        imgsz=t["imgsz"],
        epochs=t["epochs"],
        patience=t["patience"],
        batch=t["batch"],
        workers=cfg["num_workers"],
        device=device,
        seed=seed,
        deterministic=cfg["deterministic"],
        optimizer=t["optimizer"],
        cos_lr=t["cos_lr"],
        amp=t["amp"],
        fraction=t["fraction"],
        degrees=t["degrees"],
        perspective=t["perspective"],
        shear=t["shear"],
        fliplr=t["fliplr"],
        mosaic=t["mosaic"],
        close_mosaic=t["close_mosaic"],
        augmentations=build_augmentations(d["augment"]),
        project=str(project),
        name=run_name,
        exist_ok=False,
        plots=t["plots"],
        verbose=True,
    )
    minutes = (time.time() - started) / 60
    run_dir = Path(model.trainer.save_dir)
    best = run_dir / "weights" / "best.pt"

    best_model = YOLO(str(best))
    metrics = evaluate_yolo(
        best_model, data, t["imgsz"], device, cfg["num_workers"], run_dir, plots=t["plots"]
    )
    metrics["train_minutes"] = round(minutes, 1)
    metrics["epochs_completed"] = int(model.trainer.epoch) + 1

    models_dir = resolve_path(cfg, "models_dir") / "detector"
    models_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, models_dir / f"{run_name}.pt")
    shutil.copy2(best, models_dir / "best.pt")

    record = log_run(
        kind="train",
        stage="detector",
        config=cfg,
        seed=seed,
        dataset_version=dataset_version,
        metrics=metrics,
        notes=args.notes,
        log_path=resolve_path(cfg, "experiment_log"),
        extra={
            "run_name": run_name,
            "run_dir": str(run_dir),
            "weights": str(models_dir / f"{run_name}.pt"),
            "batch_used": int(model.trainer.batch_size),
        },
    )
    print("\nTACO val (best checkpoint):")
    for k, v in metrics.items():
        print(f"  {k:<18} {v}")
    print(f"\nWeights: {models_dir / 'best.pt'}  (also {run_name}.pt)")
    print(f"Logged as run {record['run_id']} in {resolve_path(cfg, 'experiment_log')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
