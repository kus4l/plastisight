"""Fine-tune the logo embedding on LogoDet-3K training brands (metric learning).

    python scripts\\train_logo.py --smoke             # a few minutes: checks everything runs
    python scripts\\train_logo.py                     # the full run (several hours; ETA is printed)
    python scripts\\train_logo.py --resume            # continue an interrupted run
    python scripts\\train_logo.py --name convnext_b2 logo.train.lr=0.0002

Before training it checks the brand split (scripts/check_logo_split.py) and stops if any
brands.yaml brand could leak into training. Checkpoints go to runs/logo/<name>/; after a full
run the best weights are copied to models/logo/best.pt and the run is logged.
Afterwards rebuild the gallery: python scripts\\build_gallery.py
"""

from __future__ import annotations

import argparse
import shutil
import sys

from plastisight.config import CONFIG_DIR, REPO_ROOT, load_config
from plastisight.data.brands import load_brands
from plastisight.data.logodet import read_crops_csv
from plastisight.data.manifest import dataset_version
from plastisight.device import cuda_build_problem, pick_device
from plastisight.logo.data import LogoSplitError, check_split_for_training
from plastisight.logo.train import ResumeError, train_logo
from plastisight.runlog import log_run
from plastisight.seeds import set_seed


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the logo embedding")
    parser.add_argument("--smoke", action="store_true", help="tiny run to check the setup")
    parser.add_argument(
        "--resume", action="store_true", help="continue from runs/logo/<name>/last.pt"
    )
    parser.add_argument("--name", default=None, help="run folder name (default: main or smoke)")
    parser.add_argument("--allow-cpu", action="store_true", help="train on the CPU anyway")
    parser.add_argument("--notes", default="")
    parser.add_argument("overrides", nargs="*", help="config overrides, e.g. logo.train.lr=0.0002")
    args = parser.parse_args()

    cfg = load_config("logo.yaml", overrides=args.overrides)
    problem = cuda_build_problem()
    if problem and not args.allow_cpu and cfg["device"] in ("auto", "cuda"):
        print(f"Stopping: {problem}\n(Use --allow-cpu to train on the CPU anyway.)")
        return 1
    t = cfg["logo"]["train"]
    crops_csv = REPO_ROOT / t["crops_csv"]
    if not crops_csv.is_file():
        print(f"{crops_csv} not found; run scripts/prepare_logodet.py first")
        return 1
    try:
        report = check_split_for_training(
            read_crops_csv(crops_csv), load_brands(CONFIG_DIR / "brands.yaml")
        )
    except LogoSplitError as e:
        print(f"Stopping: {e}")
        return 1
    print("Reserved brand folders held out in test:")
    for f in report["folders"]:
        print(
            f"  {f['brand']:<12} {f['folder']!r:<18} {f['crops']:>5} crops  "
            + ", ".join(f["splits"])
        )

    set_seed(cfg["seed"], cfg["deterministic"])
    device = pick_device(cfg["device"])
    name = args.name or ("smoke" if args.smoke else "main")
    out_dir = REPO_ROOT / t["out_dir"] / name
    print(f"Training on {device}; checkpoints in {out_dir}")
    try:
        summary = train_logo(cfg, out_dir, device, smoke=args.smoke, resume=args.resume)
    except ResumeError as e:
        print(f"Stopping: {e}")
        return 1
    except KeyboardInterrupt:
        print(f"\nInterrupted. Continue with: python scripts/train_logo.py --resume --name {name}")
        return 130

    history = summary.pop("history")
    if summary["epochs_this_session"] == 0 and args.resume:
        # Nothing was trained now: the run had already finished. It is still logged (rule 4),
        # but marked, so it is not mistaken for a second training run.
        print("Nothing left to train: this run had already finished all its epochs.")
        args.notes = (args.notes + " " if args.notes else "") + (
            "resume found the run already finished; no new epochs (same training as the "
            "earlier log entry for this run, if there is one)"
        )
    weights = cfg["logo"]["model"]["weights"]
    if not args.smoke and summary["best_epoch"] > 0 and weights:
        dest = REPO_ROOT / weights
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_dir / "best.pt", dest)
        print(f"Best weights (epoch {summary['best_epoch']}) copied to {dest}")
    record = log_run(
        kind="train",
        stage="logo_smoke" if args.smoke else "logo",
        config=cfg,
        seed=cfg["seed"],
        dataset_version=dataset_version(crops_csv),
        metrics={k: float(v) for k, v in summary.items()},
        notes=args.notes or ("smoke test" if args.smoke else ""),
        extra={"run_name": name, "history": history, "device": device},
        log_path=REPO_ROOT / cfg["paths"]["experiment_log"],
    )
    print(
        f"Logged run {record['run_id']}: val recall@1 {summary['val_recall_at_1']:.3f} "
        f"(epoch {summary['best_epoch']}); pretrained baseline "
        f"{summary['baseline_val_recall_at_1']:.3f}"
    )
    if not args.smoke:
        print("Next: python scripts/build_gallery.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
