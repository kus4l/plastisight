"""Fit the per-instance fusion weight model and save it for the pipeline (Step 8).

    python scripts\\fit_fusion.py                                   # dev set split
    python scripts\\fit_fusion.py --manifest data\\field\\manifest_split.csv

Fitted on the train partition; the L2 strength and the temperature are chosen on val. Calib and
test are never read. Stream outputs come from the same cache as scripts/evaluate.py (same
settings = no stream re-runs). Writes models/fusion/fusion.json and logs the run (stage "fusion").
To compare the learned weight with the fixed one, use scripts/evaluate.py: F against B3 (A3).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from plastisight.config import CONFIG_DIR, REPO_ROOT, load_config, resolve_path
from plastisight.contracts import UNKNOWN
from plastisight.data.brands import load_brands
from plastisight.data.leakage import check_leakage, rows_for
from plastisight.data.manifest import ManifestError, dataset_version, load_manifest
from plastisight.eval.collect import collect
from plastisight.eval.harness import to_arrays
from plastisight.eval.run import cache_key
from plastisight.eval.stages import build_stages
from plastisight.fusion.learned import FEATURES, fit_and_select
from plastisight.fusion.scores import class_list
from plastisight.imageio import load_rgb
from plastisight.runlog import log_run


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit the per-instance fusion weight model")
    parser.add_argument("--manifest", default="data/dev/manifest_split.csv")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config("detector.yaml", "text.yaml", "logo.yaml", "fusion.yaml", "eval.yaml",
                      overrides=args.overrides)  # fmt: skip
    catalog = load_brands(CONFIG_DIR / "brands.yaml")
    manifest = _abs(args.manifest)
    root = manifest.parent
    try:
        rows = load_manifest(manifest, known_brands=set(catalog.names) | {UNKNOWN},
                             image_root=root)  # fmt: skip
    except ManifestError as e:
        print(e)
        return 1
    issues = check_leakage(rows, root)
    if issues:
        print("Refusing to run: leakage check failed:\n  " + "\n  ".join(issues))
        return 1
    fit_rows, val_rows = rows_for(rows, "fit"), rows_for(rows, "tune")
    if not fit_rows or not val_rows:
        print("Refusing to run: the manifest needs train and val rows (scripts/make_splits.py)")
        return 1
    print(f"Fitting on {len(fit_rows)} train images; choosing L2 and temperature on "
          f"{len(val_rows)} val images")  # fmt: skip

    detector, text, logo, describe = build_stages(cfg)
    dv = dataset_version(manifest)
    cache = _abs(cfg["eval"]["cache_dir"]) / f"streams_{cache_key(cfg, dv, describe)}.jsonl"
    also_whole = cfg["eval"].get("also_whole_image", False)
    recs = collect(fit_rows + val_rows, lambda r: load_rgb(root / r.image_path), detector, text,
                   logo, cache, print, also_whole=also_whole)  # fmt: skip
    classes = class_list(catalog.names)
    fit_a = to_arrays(recs[: len(fit_rows)], classes)
    val_a = to_arrays(recs[len(fit_rows) :], classes)
    seed = int(cfg["seed"])
    model, table = fit_and_select((fit_a.X, fit_a.y, fit_a.text, fit_a.logo),
                                  (val_a.X, val_a.y, val_a.text, val_a.logo),
                                  cfg["fusion"]["l2_grid"], seed)  # fmt: skip
    out = _abs(cfg["fusion"]["model"])
    model.info.update(dataset_version=dv, stream_cache=cache.name)
    model.save(out)

    w_val = model.weights(val_a.X)
    print("\nVal NLL by L2 strength: " + ", ".join(f"{k:g}: {v:.3f}" for k, v in table.items()))
    print(f"Chosen L2 {model.l2:g}; temperature {model.temperature:.3g}"
          + ("  WARNING: at the end of its grid" if model.info["temperature_at_grid_edge"]
             else "") + f"; unknown score {model.unknown_score:.2f}")  # fmt: skip
    print(f"Text weight on val images: mean {w_val.mean():.2f}, min {w_val.min():.2f}, "
          f"max {w_val.max():.2f}")  # fmt: skip
    print("Feature effects (standardized; + means more weight on text):")
    for f, t in sorted(zip(FEATURES, model.theta, strict=True), key=lambda x: -abs(x[1])):
        print(f"  {f:20s} {t:+.2f}")
    metrics = {"val_nll": model.info["val_nll"], "train_nll": model.info["train_nll"],
               "l2": model.l2, "temperature": model.temperature,
               "unknown_score": model.unknown_score, "val_mean_text_weight": float(w_val.mean()),
               "val_nll_by_l2": {str(k): v for k, v in table.items()},
               "theta": dict(zip(FEATURES, model.theta, strict=True)),
               "train_images": len(fit_rows), "val_images": len(val_rows)}  # fmt: skip
    rec = log_run(kind="train", stage="fusion", config=cfg, seed=seed, dataset_version=dv,
                  metrics=metrics, log_path=resolve_path(cfg, "experiment_log"),
                  notes="per-instance fusion weight: fit on train, L2 and T chosen on val",
                  extra={"stages": describe, "model_file": str(out)})  # fmt: skip
    print(f"\nSaved {out}\nLogged run {rec['run_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
