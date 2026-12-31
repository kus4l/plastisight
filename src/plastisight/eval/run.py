"""End-to-end evaluation run: manifest -> stream records (cached) -> baselines -> files + log.

``scripts/evaluate.py`` is a thin command-line wrapper around ``run_evaluation``. Tests call
``run_evaluation`` directly with fake stages.

Partition rules (data rule 5, D005):
- settings are chosen only on val (``rows_for(rows, "tune")``); the learned fusion (Step 8) is
  fitted on train (``rows_for(rows, "fit")``);
- the measured partition is test (``rows_for(rows, "evaluate")``) or, for development, val itself
  (then the numbers are optimistic and labelled so);
- calib and train are refused: calib belongs to the conformal gate alone;
- the manifest must pass the leakage check first.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from plastisight.config import config_hash
from plastisight.contracts import ManifestRow, Source, Split
from plastisight.data.leakage import LeakageError, check_leakage, rows_for
from plastisight.eval.collect import collect
from plastisight.eval.harness import evaluate_baselines, finite
from plastisight.fusion.scores import class_list

EVAL_PURPOSE = {"test": "evaluate", "val": "tune"}


class EvaluationError(RuntimeError):
    pass


def select_partitions(rows: list[ManifestRow], split: str) -> tuple[list, list]:
    """(rows used to choose settings, rows measured). Raises EvaluationError on a bad request."""
    if split not in EVAL_PURPOSE:
        raise EvaluationError(
            f"cannot evaluate on {split!r}: use 'test' (final results) or 'val' (development). "
            "calib is reserved for the conformal threshold and train for fitting."
        )
    if all(r.split == Split.UNASSIGNED for r in rows):
        raise EvaluationError(
            "this manifest has no split assignments. Split it first, e.g.\n"
            "  python scripts/make_splits.py data/dev/manifest.csv data/dev/manifest_split.csv"
        )
    tune, measured = rows_for(rows, "tune"), rows_for(rows, EVAL_PURPOSE[split])
    if not tune:
        raise EvaluationError("no val rows: the baselines' settings must be chosen on val")
    if not measured:
        raise EvaluationError(f"no {split} rows to evaluate")
    return tune, measured


def partition_note(rows: list[ManifestRow], split: str) -> str:
    sources = {r.source for r in rows}
    if Source.DEV in sources:
        return "dev set: engineering checks only, never for reporting"
    if split == "val":
        return "val: the settings were chosen on these images, so results are optimistic"
    return "test partition: final reporting"


def cache_key(cfg: dict, dataset_version: str, describe: dict) -> str:
    """Everything that changes a stream's output for an image."""
    parts = {
        "dataset": dataset_version,
        "detector": cfg.get("detector"),
        "text": cfg.get("text"),
        "logo": cfg.get("logo"),
        "use_detector": cfg["eval"].get("use_detector", True),
        "also_whole_image": cfg["eval"].get("also_whole_image", False),
        "stages": describe,
    }
    return config_hash(parts)


def run_evaluation(
    cfg: dict,
    rows: list[ManifestRow],
    dataset_version: str,
    load_image: Callable[[ManifestRow], object],
    stages: Callable[[], tuple],
    brand_names: list[str],
    out_dir: Path,
    cache_dir: Path,
    log_path: Path,
    image_root: Path | None = None,
    split: str | None = None,
    names: list[str] | None = None,
    label: str | None = None,
    notes: str = "",
    progress: Callable[[str], None] = print,
) -> dict:
    """Run the baselines and return {"label", "results", "run_ids", "note", "path"}.

    ``stages()`` returns (detector, text_stream, logo_stream, describe), any stage may be None.
    It is only called once the partitions are known to be valid.
    """
    from plastisight.runlog import log_run

    e = cfg["eval"]
    split = split or e["split"]
    issues = check_leakage(rows, image_root)
    if issues:
        raise LeakageError("leakage check failed:\n  " + "\n  ".join(issues))
    tune_rows, eval_rows = select_partitions(rows, split)
    note = partition_note(rows, split)
    progress(f"Choosing settings on {len(tune_rows)} val images; measuring {len(eval_rows)} "
             f"{split} images ({note})")  # fmt: skip

    detector, text_stream, logo_stream, describe = stages()
    cache = cache_dir / f"streams_{cache_key(cfg, dataset_version, describe)}.jsonl"
    chosen = names or list(e["baselines"])
    needs_fit = any(e["baselines"].get(n, {}).get("fusion") == "learned" for n in chosen)
    fit_rows = rows_for(rows, "fit") if needs_fit else []
    if needs_fit:
        progress(f"Fitting the learned fusion on {len(fit_rows)} train images")
    wanted = {r.image_id: r for r in fit_rows + tune_rows + eval_rows}
    records = collect(list(wanted.values()), load_image, detector, text_stream, logo_stream,
                      cache, progress, also_whole=e.get("also_whole_image", False))  # fmt: skip
    by_id = {r["image_id"]: r for r in records}
    tune_rec = [by_id[r.image_id] for r in tune_rows]
    eval_rec = [by_id[r.image_id] for r in eval_rows]

    classes = class_list(brand_names)
    fit_rec = [by_id[r.image_id] for r in fit_rows]
    ecfg = {**e, "fusion": cfg.get("fusion", {})}
    results = evaluate_baselines(tune_rec, eval_rec, classes, ecfg, names, fit_records=fit_rec)

    sources = sorted({r.source.value for r in rows})
    label = label or f"{'_'.join(sources)}_{split}"
    run_ids = {}
    for name, res in results.items():
        metrics = finite(
            {
                "overall": res["overall"],
                "ci": res["ci"],
                "seed_sd": res["seed_sd"],
                "by_damage": res["by_damage"],
                "latency_ms": res["latency_ms"],
                "tuned": res["tuned"],
                "tune_images": res["tune_images"],
                "eval_images": res["eval_images"],
            }
        )
        rec = log_run(
            kind="eval", stage="eval_baseline", config=cfg, seed=int(e["seeds"][0]),
            dataset_version=dataset_version, metrics=metrics,
            notes=notes or f"{name} ({res['description']}) on {split}; {note}",
            log_path=log_path,
            extra={"baseline": name, "label": label, "split": split, "seeds": e["seeds"],
                   "partition_note": note, "stream_cache": cache.name, "stages": describe},
        )  # fmt: skip
        run_ids[name] = rec["run_id"]
        res["run_id"] = rec["run_id"]

    out = out_dir / label
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "label": label, "split": split, "note": note, "classes": classes,
        "dataset_version": dataset_version, "stream_cache": cache.name, "stages": describe,
        "image_ids": [r.image_id for r in eval_rows], "labels": [r.brand for r in eval_rows],
        "results": results,
    }  # fmt: skip
    (out / "results.json").write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    return {"label": label, "results": results, "run_ids": run_ids, "note": note, "path": out}
