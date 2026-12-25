"""Measure the logo stream on labelled images (default: the dev set), like text/compare.py.

Only the val partition, or a manifest with no split assignments (the dev set), may be used; test
rows are never read. Dev-set numbers are for engineering choices only, never reported results.

The logo stream always names a nearest brand, so "right brand" alone says little about unknown
images. What matters for fusion and the gate is whether the top similarity separates known-brand
images from unknown ones: ``auroc_known_vs_unknown`` (1.0 = perfectly, 0.5 = not at all).
"""

from __future__ import annotations

import time

import numpy as np

from plastisight.contracts import UNKNOWN
from plastisight.logo.metrics import auroc


def evaluate_logo(stream, items, crop_fn=None) -> list[dict]:
    records = []
    for row, image in items:
        fallback = False
        if crop_fn is not None:
            image, fallback = crop_fn(image)
        t0 = time.perf_counter()
        res = stream.run(image)
        ms = (time.perf_counter() - t0) * 1000.0
        records.append(
            {
                "image_id": row.image_id,
                "label": row.brand,
                "brands": [s.brand for s in res.brand_scores],
                "scores": [round(s.score, 4) for s in res.brand_scores],
                "retrieved": res.retrieved_ids[:3],
                "latency_ms": ms,
                "used_fallback": fallback,
            }
        )
    return records


def summarize_logo(records: list[dict], gallery_brands: set[str], warmup: int = 1) -> dict:
    """Metrics (finite numbers only; undefined ones are left out).

    known_top1 / known_top3   right brand first / among the first three (images whose brand has
                              reference logos)
    known_wrong               a different brand first
    top_score_known/_unknown  mean best similarity on known-brand / unknown images
    auroc_known_vs_unknown    how well the best similarity separates the two
    """
    m: dict[str, float] = {"images": float(len(records))}
    if not records:
        return m
    gb = gallery_brands
    is_known = [r["label"] != UNKNOWN and r["label"] in gb for r in records]
    is_unknown = [r["label"] == UNKNOWN for r in records]
    known = [r for r, k in zip(records, is_known, strict=True) if k]
    top = [r["scores"][0] if r["scores"] else -1.0 for r in records]
    top_known = [t for t, k in zip(top, is_known, strict=True) if k]
    top_unknown = [t for t, u in zip(top, is_unknown, strict=True) if u]
    m["known_images"], m["unknown_images"] = float(len(known)), float(len(top_unknown))
    if known:
        first = [r["brands"][0] if r["brands"] else None for r in known]
        m["known_top1"] = float(
            np.mean([f == r["label"] for f, r in zip(first, known, strict=True)])
        )
        m["known_top3"] = float(np.mean([r["label"] in r["brands"][:3] for r in known]))
        m["known_wrong"] = float(
            np.mean([f not in (None, r["label"]) for f, r in zip(first, known, strict=True)])
        )
        m["top_score_known"] = float(np.mean(top_known))
    if top_unknown:
        m["top_score_unknown"] = float(np.mean(top_unknown))
    a = auroc(top_known, top_unknown)
    if a is not None:
        m["auroc_known_vs_unknown"] = a
    lat = [r["latency_ms"] for r in records[warmup:]] or [r["latency_ms"] for r in records]
    m["latency_ms_median"] = float(np.median(lat))
    m["latency_ms_mean"] = float(np.mean(lat))
    if any(r["used_fallback"] for r in records):
        m["detector_fallback"] = float(np.mean([r["used_fallback"] for r in records]))
    return m


SUMMARY_COLUMNS = [
    ("known_top1", "right brand", "{:.2f}"),
    ("known_top3", "right in top 3", "{:.2f}"),
    ("top_score_known", "score known", "{:.3f}"),
    ("top_score_unknown", "score unknown", "{:.3f}"),
    ("auroc_known_vs_unknown", "known vs unknown", "{:.2f}"),
    ("latency_ms_median", "median ms", "{:.0f}"),
]


def summary_table(out_dir) -> str:
    import json
    from pathlib import Path

    files = sorted(Path(out_dir).glob("*.json"))
    if not files:
        return f"No results in {out_dir} yet."
    width = max(24, *(len(f.stem) + 1 for f in files))
    lines = [
        f"{'run':{width}s} {'images':>6s} " + " ".join(f"{h:>16s}" for _, h, _ in SUMMARY_COLUMNS)
    ]
    for f in files:
        m = json.loads(f.read_text(encoding="utf-8"))["metrics"]
        cells = [f"{'-':>16s}" if m.get(k) is None else f"{fmt.format(m[k]):>16s}"
                 for k, _, fmt in SUMMARY_COLUMNS]  # fmt: skip
        lines.append(f"{f.stem:{width}s} {int(m['images']):>6d} " + " ".join(cells))
    lines.append("Dev-set numbers: for engineering choices only, never for reporting.")
    return "\n".join(lines)
