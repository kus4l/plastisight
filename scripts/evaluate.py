"""Run the baselines B1-B4 through the evaluation harness (Step 7).

    python scripts\\evaluate.py                                  # dev set, all baselines
    python scripts\\evaluate.py --baselines B1,B3
    python scripts\\evaluate.py eval.use_detector=false --label dev_test_no_detector
    python scripts\\evaluate.py --manifest data\\field\\manifest_split.csv   # field data
    python scripts\\evaluate.py --report runs\\eval\\dev_test

Settings (fusion weight, temperature, unknown score, B4 threshold) are chosen on the val
partition only; the measured partition is test unless --split val is given. Stream outputs are
cached in runs/eval_cache, so a second run (or other baselines) takes seconds. Each baseline is
logged as one run (stage "eval_baseline") and saved to runs/eval/<label>/results.json with
reliability diagrams and risk-coverage curves. See docs/evaluation.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from plastisight.config import CONFIG_DIR, REPO_ROOT, load_config, resolve_path
from plastisight.data.brands import load_brands
from plastisight.data.leakage import LeakageError
from plastisight.data.manifest import ManifestError, dataset_version, load_manifest
from plastisight.eval.report import plot, report
from plastisight.eval.run import EvaluationError, run_evaluation
from plastisight.imageio import load_rgb


def _abs(p: str) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def build_stages(cfg: dict):
    """Load the enabled stages once. Returns (detector, text, logo, describe)."""
    from plastisight.logo.model import file_fingerprint

    describe = {}
    detector = None
    if cfg["eval"].get("use_detector", True):
        from plastisight.detector import build_detector

        detector = build_detector(cfg)
        d = cfg["detector"]
        describe["detector"] = {"backend": d["backend"]}
        if d["backend"] == "yolo":
            describe["detector"]["weights"] = file_fingerprint(REPO_ROOT / d["weights"])
    text = None
    if cfg["text"].get("enabled", True):
        from plastisight.text.stream import build_text_stream

        text = build_text_stream(cfg)
        describe["text"] = text.describe()
    logo = None
    if cfg["logo"].get("enabled", True):
        from plastisight.logo.stream import build_logo_stream

        logo = build_logo_stream(cfg)
        describe["logo"] = logo.describe()
    return detector, text, logo, describe


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the baselines B1-B4")
    parser.add_argument("--manifest", default="data/dev/manifest_split.csv")
    parser.add_argument("--root", default=None, help="image folder (default: the manifest's)")
    parser.add_argument("--split", default=None, choices=["test", "val"])
    parser.add_argument("--baselines", default=None, help="comma-separated, e.g. B1,B3")
    parser.add_argument("--label", default=None, help="name of the results folder")
    parser.add_argument("--report", default=None, help="print a saved results folder and stop")
    parser.add_argument("--notes", default="")
    parser.add_argument("overrides", nargs="*", help="config overrides, e.g. eval.alpha=0.1")
    args = parser.parse_args()

    if args.report:
        path = _abs(args.report)
        path = path / "results.json" if path.is_dir() else path
        print(report(path))
        return 0

    cfg = load_config("detector.yaml", "text.yaml", "logo.yaml", "eval.yaml",
                      overrides=args.overrides)  # fmt: skip
    catalog = load_brands(CONFIG_DIR / "brands.yaml")
    manifest = _abs(args.manifest)
    if not manifest.is_file():
        print(f"Manifest not found: {manifest}")
        if "dev" in manifest.parts:
            print("Split the dev set first:\n"
                  "  python scripts/make_splits.py data/dev/manifest.csv "
                  "data/dev/manifest_split.csv")  # fmt: skip
        return 1
    root = _abs(args.root) if args.root else manifest.parent
    try:
        rows = load_manifest(manifest, known_brands=set(catalog.names) | {"unknown"},
                             image_root=root)  # fmt: skip
    except ManifestError as e:
        print(e)
        return 1

    def stages():
        try:
            return build_stages(cfg)
        except (FileNotFoundError, RuntimeError) as e:
            raise EvaluationError(f"cannot load a pipeline stage: {e}") from None

    names = args.baselines.split(",") if args.baselines else None
    try:
        out = run_evaluation(
            cfg, rows, dataset_version(manifest), lambda r: load_rgb(root / r.image_path),
            stages, catalog.names, _abs(cfg["eval"]["out_dir"]), _abs(cfg["eval"]["cache_dir"]),
            resolve_path(cfg, "experiment_log"), image_root=root, split=args.split, names=names,
            label=args.label, notes=args.notes,
        )  # fmt: skip
    except (EvaluationError, LeakageError, ValueError) as e:
        print(f"Refusing to run: {e}")
        return 1

    results = out["path"] / "results.json"
    figures = plot(results)
    print()
    print(report(results))
    print()
    for name, rid in out["run_ids"].items():
        print(f"Logged {name} as run {rid}")
    print(f"Saved {results}" + "".join(f"\n      {f}" for f in figures))
    return 0


if __name__ == "__main__":
    sys.exit(main())
