"""Quick trial on a few new photos: each stream with each crop mode, one line per photo.

    :: 1. a manifest template for every photo in the folder (fill in brand and damage_level)
    python scripts\\trial_photos.py --make-manifest data\\field_trial

    :: 2. run the trial
    python scripts\\trial_photos.py data\\field_trial\\manifest.csv

The trial chooses no settings and reports no scores; it is a check for problems with photos,
labels, the brand list, the reference gallery and the crops (see src/plastisight/eval/trial.py).
Only photos not yet split (split column empty) are accepted. Stream outputs are cached per mode,
and the run is logged (stage "field_trial") and saved to runs/trial/<manifest name>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from plastisight.config import CONFIG_DIR, REPO_ROOT, load_config, resolve_path
from plastisight.contracts import UNKNOWN, Split
from plastisight.data.brands import load_brands
from plastisight.data.leakage import check_leakage
from plastisight.data.manifest import ManifestError, dataset_version, load_manifest
from plastisight.eval.collect import collect
from plastisight.eval.run import cache_key
from plastisight.eval.stages import build_stages
from plastisight.eval.trial import MODES, summarize_mode, top, training_overlap, write_template
from plastisight.imageio import load_rgb
from plastisight.runlog import log_run


def _abs(p: str) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def main() -> int:
    parser = argparse.ArgumentParser(description="Trial a few new photos")
    parser.add_argument("manifest", nargs="?", default="data/field_trial/manifest.csv")
    parser.add_argument("--make-manifest", metavar="FOLDER", default=None,
                        help="write FOLDER/manifest.csv listing every photo in FOLDER")  # fmt: skip
    parser.add_argument("--modes", default="crop,whole,both")
    parser.add_argument("--out-dir", default="runs/trial")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_intermixed_args()

    if args.make_manifest:
        folder = _abs(args.make_manifest)
        try:
            n = write_template(folder, folder / "manifest.csv")
        except FileExistsError as e:
            print(e)
            return 1
        print(f"Wrote {folder / 'manifest.csv'} with {n} photos. Fill in brand (a brands.yaml "
              "name or 'unknown') and damage_level (0-3) for every row, and give photos of the "
              "same item the same item_id.")  # fmt: skip
        return 0

    catalog = load_brands(CONFIG_DIR / "brands.yaml")
    manifest = _abs(args.manifest)
    root = manifest.parent
    try:
        rows = load_manifest(manifest, known_brands=set(catalog.names) | {UNKNOWN},
                             image_root=root)  # fmt: skip
    except ManifestError as e:
        print(e)
        return 1
    if any(r.split != Split.UNASSIGNED for r in rows):
        print("Refusing to run: these photos already have splits. The trial is for new photos "
              "only; use scripts/evaluate.py for split data.")  # fmt: skip
        return 1
    issues = check_leakage(rows, root)
    if issues:
        print("Note: " + "; ".join(issues))
    dv = dataset_version(manifest)

    base = load_config("detector.yaml", "text.yaml", "logo.yaml", "eval.yaml",
                       overrides=args.overrides)  # fmt: skip
    # Brands the logo model has already seen in training (its logo results are then optimistic).
    crops_csv = REPO_ROOT / base["logo"]["train"]["crops_csv"]
    if crops_csv.is_file():
        from plastisight.data.logodet import read_crops_csv

        for w in training_overlap(catalog, read_crops_csv(crops_csv)):
            print(f"WARNING: {w}")

    stages_cfg = dict(base, eval={**base["eval"], "use_detector": True})
    detector, text, logo, describe = build_stages(stages_cfg)
    gallery_brands = set(logo.gallery.brands) if logo is not None and logo.gallery else set()
    labelled = {r.brand for r in rows} - {UNKNOWN}
    for b in sorted(labelled - gallery_brands) if logo is not None else []:
        print(f"Note: no reference logos for {b} in the gallery (data/gallery/{b}/); "
              "the logo stream cannot name it")  # fmt: skip
    cache_dir = _abs(base["eval"]["cache_dir"])

    modes = [m.strip() for m in args.modes.split(",")]
    results = {}
    for mode in modes:
        e = {**base["eval"], **{k.split(".", 1)[1]: v for k, v in MODES[mode].items()}}
        cfg = dict(base, eval=e)
        det = detector if e["use_detector"] else None
        d = {k: v for k, v in describe.items() if e["use_detector"] or k != "detector"}
        cache = cache_dir / f"streams_{cache_key(cfg, dv, d)}.jsonl"
        print(f"\nMode '{mode}':")
        results[mode] = collect(rows, lambda r: load_rgb(root / r.image_path), det, text, logo,
                                cache, print, also_whole=e["also_whole_image"])  # fmt: skip

    print(f"\n{'photo':18s} {'label':12s} dmg  " + "  ".join(f"{m + ': text / logo':40s}"
                                                         for m in modes))  # fmt: skip
    for i, r in enumerate(rows):
        cells = []
        for m in modes:
            rec = results[m][i]
            tb, ts = top(rec["text_scores"])
            lb, ls = top(rec["logo_scores"])
            box = "" if m == "whole" else (" [no box]" if rec["det_fallback"] else "")
            cells.append(f"{tb[:10]} {ts:.2f} / {lb[:10]} {ls:.2f}{box}"[:40].ljust(40))
        dmg = "-" if r.damage_level is None else str(int(r.damage_level))
        print(f"{r.image_id[:18]:18s} {r.brand[:12]:12s} {dmg:>3s}  " + "  ".join(cells))

    summary = {m: summarize_mode(results[m], gallery_brands) for m in modes}
    print("\nCounts (photos, not scores):")
    for m, s in summary.items():
        print(f"  {m:5s}: text named the labelled brand on {int(s['text_right'])} of "
              f"{int(s['brand_photos'])} brand photos (found any brand on "
              f"{int(s['text_found_any'])}); logo on {int(s['logo_right'])} of "
              f"{int(s['logo_photos'])} photos of brands with reference logos")  # fmt: skip
    rec = log_run(
        kind="eval", stage="field_trial", config=base, seed=int(base["seed"]), dataset_version=dv,
        metrics=summary, notes=f"trial on {len(rows)} new photos: problem check, not scores",
        log_path=resolve_path(base, "experiment_log"), extra={"modes": modes, "stages": describe},
    )  # fmt: skip
    out = _abs(args.out_dir) / f"{manifest.parent.name}_{manifest.stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"run_id": rec["run_id"], "summary": summary, "records": results},
                              indent=1), encoding="utf-8")  # fmt: skip
    print(f"\nLogged run {rec['run_id']}; per-photo details in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
