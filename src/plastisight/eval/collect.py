"""Run detector -> text stream + logo stream once per image and keep what fusion needs.

The streams are the slow part (OCR and sliding windows take seconds per image on CPU), while the
baselines differ only in how the two score lists are combined. So each image's stream outputs are
computed once and saved to a JSONL cache, and every baseline, seed and bootstrap resample reuses
them. The cache file name contains a hash of the data and every stream setting, so changing a
setting, the models or the manifest starts a new cache instead of reusing stale outputs (D052).

One photo shows one labelled item, so only the detector's most confident box is used (or the whole
image when the detector finds nothing, which is recorded as ``det_fallback``). With
``also_whole=True`` each stream also reads the whole photo and keeps, per brand, the higher of the
two scores (D055): a crop that cut the logo or text off then costs nothing, at about twice the
stream time.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from pathlib import Path

from plastisight.contracts import ManifestRow


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


def _max_scores(a: dict, b: dict) -> dict:
    return {k: max(a.get(k, 0.0), b.get(k, 0.0)) for k in set(a) | set(b)}


def stream_record(
    row: ManifestRow, image, detector, text_stream, logo_stream, also_whole: bool = False
) -> dict:
    """Run the stages on one image. ``detector``, ``text_stream`` or ``logo_stream`` may be None
    (stage switched off): the crop is then the whole image / the stream gives no scores."""
    latency = {"detector": 0.0, "text": 0.0, "logo": 0.0}
    crop, det_conf, fallback = image, 1.0, True
    if detector is not None:
        t0 = time.perf_counter()
        top = detector.detect(image)[0]
        latency["detector"] = _ms(t0)
        crop, det_conf, fallback = top.crop, float(top.confidence), bool(top.is_fallback)
    # Inputs each stream reads: the crop, plus the whole photo when asked and it is different.
    views = [crop] + ([image] if also_whole and not fallback else [])

    text_scores, text_rel, tokens = {}, {}, []
    if text_stream is not None:
        t0 = time.perf_counter()
        for v in views:
            res = text_stream.run(v)
            text_scores = _max_scores(text_scores, {s.brand: float(s.score)
                                                    for s in res.brand_scores})  # fmt: skip
            if not text_rel or res.reliability.best_match_score > text_rel["best_match_score"]:
                text_rel = res.reliability.model_dump()
            tokens += [t.text for t in res.tokens]
        latency["text"] = _ms(t0)

    logo_scores, logo_margin, retrieved = {}, 0.0, []
    if logo_stream is not None:
        t0 = time.perf_counter()
        best_top = -2.0
        for v in views:
            res = logo_stream.run(v)
            logo_scores = _max_scores(logo_scores, {s.brand: float(s.score)
                                                    for s in res.brand_scores})  # fmt: skip
            top = res.brand_scores[0].score if res.brand_scores else -1.0
            if top > best_top:
                best_top, retrieved = top, list(res.retrieved_ids[:3])
        ranked = sorted(logo_scores.values(), reverse=True)
        logo_margin = (ranked[0] - (ranked[1] if len(ranked) > 1 else 0.0)) if ranked else 0.0
        latency["logo"] = _ms(t0)

    return {
        "image_id": row.image_id,
        "item_id": row.item_id,
        "label": row.brand,
        "split": row.split.value,
        "source": row.source.value,
        "damage_level": None if row.damage_level is None else int(row.damage_level),
        "text_scores": text_scores,
        "text_reliability": text_rel,
        "text_tokens": tokens,
        "logo_scores": logo_scores,
        "logo_margin": logo_margin,
        "logo_retrieved": retrieved,
        "det_confidence": det_conf,
        "det_fallback": fallback,
        "latency_ms": latency,
    }


def load_cache(path: Path) -> dict[str, dict]:
    """image_id -> record. A half-written last line (run interrupted) is ignored."""
    out: dict[str, dict] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        out[rec["image_id"]] = rec
    return out


def collect(
    rows: list[ManifestRow],
    load_image: Callable[[ManifestRow], object],
    detector,
    text_stream,
    logo_stream,
    cache_path: Path | None = None,
    progress: Callable[[str], None] | None = None,
    also_whole: bool = False,
) -> list[dict]:
    """Stream records for ``rows`` (same order), computing only those not yet in the cache.
    Interrupted runs continue where they stopped, because each record is appended as it is made.
    """
    cached = load_cache(cache_path) if cache_path else {}
    todo = [r for r in rows if r.image_id not in cached]
    if progress and cached:
        progress(f"{len(rows) - len(todo)} of {len(rows)} images already in the stream cache")
    if todo and cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
    fh = cache_path.open("a", encoding="utf-8") if (todo and cache_path) else None
    try:
        for n, row in enumerate(todo, 1):
            rec = stream_record(row, load_image(row), detector, text_stream, logo_stream,
                                also_whole)  # fmt: skip
            cached[row.image_id] = rec
            if fh:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
            if progress and (n % 10 == 0 or n == len(todo)):
                progress(f"  streams: {n}/{len(todo)} images")
    finally:
        if fh:
            fh.close()
    # The cache may hold more images than asked for (e.g. from a larger earlier run); keep the
    # labels from the current manifest, which is the source of truth.
    out = []
    for r in rows:
        rec = dict(cached[r.image_id])
        rec.update(
            item_id=r.item_id, label=r.brand, split=r.split.value,
            damage_level=None if r.damage_level is None else int(r.damage_level),
        )  # fmt: skip
        out.append(rec)
    return out


def iter_partition(records: Iterable[dict], split: str) -> list[dict]:
    return [r for r in records if r["split"] == split]
