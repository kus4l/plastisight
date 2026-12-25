"""Measure one OCR engine (through the full text stream) on labelled images, to choose an engine.

Choosing an engine is a tuning decision, so only the ``tune`` partition (val) may be used. A
manifest whose rows are all ``unassigned`` (the temporary dev set) is also allowed, but those
numbers are for engineering decisions only and are never reported as results. Test rows are never
read.

Ground truth is the brand label, not a transcription: an engine is better here if the text stream
built on it names the right brand more often, names a wrong brand less often, and is fast enough.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field

import numpy as np

from plastisight.contracts import UNKNOWN, ManifestRow, Split
from plastisight.data.leakage import rows_for


class SelectionError(RuntimeError):
    pass


def select_rows(rows: list[ManifestRow]) -> tuple[list[ManifestRow], str]:
    """The rows an engine comparison may use, and which partition they came from."""
    assigned = [r for r in rows if r.split != Split.UNASSIGNED]
    if not assigned:
        return rows, "unassigned (dev set: engineering use only)"
    tune = rows_for(rows, "tune")
    if not tune:
        raise SelectionError(
            "this manifest has split assignments but no 'val' rows; an OCR engine may only be "
            "chosen on the val partition (never on calib or test)"
        )
    return tune, "val"


@dataclass
class ImageRecord:
    image_id: str
    label: str
    predicted: str | None  # top text brand, or None when the stream names no brand
    top_score: float
    brands: list[str]
    tokens: list[str]
    token_count: int
    mean_ocr_confidence: float
    latency_ms: float
    used_fallback: bool = False
    extra: dict = field(default_factory=dict)


def evaluate(
    stream,
    items: Iterable[tuple[ManifestRow, np.ndarray]],
    crop_fn: Callable[[np.ndarray], tuple[np.ndarray, bool]] | None = None,
) -> list[ImageRecord]:
    """Run the stream on every (row, image). ``crop_fn`` optionally turns the photo into the crop
    the stream should read (e.g. the detector's top box) and says if it was a fallback."""
    records = []
    for row, image in items:
        fallback = False
        if crop_fn is not None:
            image, fallback = crop_fn(image)
        t0 = time.perf_counter()
        res = stream.run(image)
        ms = (time.perf_counter() - t0) * 1000.0
        engine = getattr(stream, "engine", None)
        stages = dict(getattr(engine, "last_timings", None) or {})
        records.append(
            ImageRecord(
                image_id=row.image_id,
                label=row.brand,
                predicted=res.brand_scores[0].brand if res.brand_scores else None,
                top_score=res.brand_scores[0].score if res.brand_scores else 0.0,
                brands=[s.brand for s in res.brand_scores],
                tokens=[t.text for t in res.tokens],
                token_count=res.reliability.token_count,
                mean_ocr_confidence=res.reliability.mean_ocr_confidence,
                latency_ms=ms,
                used_fallback=fallback,
                extra={"stage_ms": stages} if stages else {},
            )
        )
    return records


def summarize(records: list[ImageRecord], warmup: int = 1) -> dict[str, float]:
    """Metrics for the experiment log. Keys whose denominator is zero are left out (never NaN).

    known_top1          share of known-brand images where the top text brand is the right one
    known_any           share of known-brand images where the right brand is among the text brands
    known_wrong         share of known-brand images where the top text brand is a different brand
    unknown_false_brand share of unknown images where the stream names any brand
    no_text             share of images where OCR found no usable text
    latency_ms_*        time per image, skipping the first ``warmup`` (model warm-up and, on a
                        first run, the model download)
    stage_*_ms_median   median time of each OCR stage, when the engine reports it
    """
    m: dict[str, float] = {"images": float(len(records))}
    if not records:
        return m
    known = [r for r in records if r.label != UNKNOWN]
    unknown = [r for r in records if r.label == UNKNOWN]
    m["known_images"] = float(len(known))
    m["unknown_images"] = float(len(unknown))
    if known:
        m["known_top1"] = sum(r.predicted == r.label for r in known) / len(known)
        m["known_any"] = sum(r.label in r.brands for r in known) / len(known)
        m["known_wrong"] = sum(r.predicted not in (None, r.label) for r in known) / len(known)
    if unknown:
        m["unknown_false_brand"] = sum(r.predicted is not None for r in unknown) / len(unknown)
    m["no_text"] = sum(r.token_count == 0 for r in records) / len(records)
    m["mean_tokens"] = float(np.mean([r.token_count for r in records]))
    with_text = [r.mean_ocr_confidence for r in records if r.token_count]
    if with_text:
        m["mean_ocr_confidence"] = float(np.mean(with_text))
    timed = records[warmup:] or records
    lat = [r.latency_ms for r in timed]
    m["latency_ms_mean"] = float(np.mean(lat))
    m["latency_ms_median"] = float(np.median(lat))
    m["latency_ms_p95"] = float(np.percentile(lat, 95))
    stage_names = sorted({k for r in timed for k in r.extra.get("stage_ms", {})})
    for k in stage_names:
        vals = [r.extra["stage_ms"][k] for r in timed if k in r.extra.get("stage_ms", {})]
        m[f"stage_{k.removesuffix('_ms')}_ms_median"] = float(np.median(vals))
    if any(r.used_fallback for r in records):
        m["detector_fallback"] = sum(r.used_fallback for r in records) / len(records)
    return m


def records_to_json(records: list[ImageRecord]) -> list[dict]:
    return [asdict(r) for r in records]


# ---- shared by scripts/compare_ocr.py and scripts/ocr_speed_grid.py ------------------------

SUMMARY_COLUMNS = [
    ("known_top1", "right brand", "{:.2f}"),
    ("known_wrong", "wrong brand", "{:.2f}"),
    ("unknown_false_brand", "brand on unknown", "{:.2f}"),
    ("no_text", "no text", "{:.2f}"),
    ("latency_ms_median", "median ms", "{:.0f}"),
    ("latency_ms_mean", "mean ms", "{:.0f}"),
    ("stage_det_ms_median", "det ms", "{:.0f}"),
    ("stage_cls_ms_median", "orient ms", "{:.0f}"),
    ("stage_rec_ms_median", "rec ms", "{:.0f}"),
]


def summary_table(out_dir) -> str:
    """The comparison table of every result file in ``out_dir``."""
    import json
    from pathlib import Path

    files = sorted(Path(out_dir).glob("*.json"))
    if not files:
        return f"No results in {out_dir} yet."
    width = max(28, *(len(f.stem) + 1 for f in files))
    lines = [
        f"{'run':{width}s} {'images':>6s} " + " ".join(f"{h:>16s}" for _, h, _ in SUMMARY_COLUMNS)
    ]
    for f in files:
        m = json.loads(f.read_text(encoding="utf-8"))["metrics"]
        cells = [
            f"{'-':>16s}" if m.get(k) is None else f"{fmt.format(m[k]):>16s}"
            for k, _, fmt in SUMMARY_COLUMNS
        ]
        lines.append(f"{f.stem:{width}s} {int(m['images']):>6d} " + " ".join(cells))
    lines.append("Dev-set numbers: for choosing an engine only, never for reporting.")
    return "\n".join(lines)


def run_logged(
    cfg: dict,
    stream,
    items: list,
    *,
    label: str,
    partition: str,
    dataset_version: str,
    out_dir,
    notes: str = "",
    crop_fn=None,
    extra: dict | None = None,
) -> tuple[dict, dict, list[ImageRecord]]:
    """Evaluate ``stream`` on ``items`` [(row, image)], log the run, save the per-image records
    to ``out_dir/<label>.json``. Returns (run record, metrics, per-image records)."""
    import json
    from pathlib import Path

    from plastisight.config import resolve_path
    from plastisight.runlog import log_run

    records = evaluate(stream, items, crop_fn)
    metrics = summarize(records)
    for k, v in (extra or {}).items():
        metrics[k] = v
    record = log_run(
        kind="eval",
        stage="text_ocr_compare",
        config=cfg,
        seed=cfg["seed"],
        dataset_version=dataset_version,
        metrics=metrics,
        notes=notes or f"OCR engine comparison on {partition}",
        log_path=resolve_path(cfg, "experiment_log"),
        extra={"label": label, "partition": partition, "stream": stream.describe()},
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{label}.json").write_text(
        json.dumps(
            {"run_id": record["run_id"], "metrics": metrics, "records": records_to_json(records)},
            indent=1,
        ),
        encoding="utf-8",
    )
    return record, metrics, records


def load_rows(manifest_arg: str, root_arg: str | None, n: int = 0):
    """(rows, image root, partition, manifest path), or raises SystemExit with a message."""
    from pathlib import Path

    from plastisight.config import REPO_ROOT
    from plastisight.data.manifest import load_manifest

    manifest = Path(manifest_arg)
    manifest = manifest if manifest.is_absolute() else REPO_ROOT / manifest
    if not manifest.exists():
        raise SystemExit(
            f"Manifest not found: {manifest}. Build the dev set first: "
            "python scripts/build_devset.py"
        )
    root = Path(root_arg) if root_arg else manifest.parent
    try:
        rows, partition = select_rows(load_manifest(manifest, image_root=root))
    except SelectionError as e:
        print(f"Refusing to run: {e}")
        raise SystemExit(1) from None
    if n:
        rows = rows[:n]
    return rows, root, partition, manifest
