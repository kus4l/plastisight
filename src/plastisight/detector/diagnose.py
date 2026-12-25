"""Why does the detector fall back to the whole image? And how often does it find the main item?

For each validation photo we take ALL raw boxes (confidence >= 0.001) once, then replay the
detector's own filters for several settings:

    conf          minimum confidence (config: detector.conf)
    min_area      minimum box area as a fraction of the photo (config: detector.min_box_fraction)

and record, per setting:
- fallback rate, split by cause: ``below_conf`` (no box reached the confidence threshold) or
  ``too_small`` (boxes passed the threshold but all were smaller than min_area);
- hit rate: the top kept box overlaps a ground-truth item (IoU >= 0.5);
- main-item hit rate: the top kept box overlaps the LARGEST ground-truth item (IoU >= 0.5).
  PlastiSight photos show one main item, so this is the number closest to how the pipeline is used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ImageRecord:
    name: str
    width: int
    height: int
    gt: np.ndarray  # (M, 4) xyxy pixels
    boxes: np.ndarray  # (N, 4) raw xyxy pixels
    scores: np.ndarray  # (N,)


def yolo_labels_to_xyxy(lines: list[str], width: int, height: int) -> np.ndarray:
    rows = []
    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            continue
        _, cx, cy, w, h = map(float, parts)
        rows.append(
            [
                (cx - w / 2) * width,
                (cy - h / 2) * height,
                (cx + w / 2) * width,
                (cy + h / 2) * height,
            ]
        )
    return np.array(rows, dtype=float).reshape(-1, 4)


def iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    """IoU of one xyxy box against an (M, 4) array."""
    if len(others) == 0:
        return np.zeros(0)
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-9)


def _area_fraction(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) / float(width * height)


def evaluate_setting(
    records: list[ImageRecord], conf: float, min_area: float, iou_threshold: float = 0.5
) -> dict:
    n = len(records)
    counts = {"kept": 0, "below_conf": 0, "too_small": 0, "hit": 0, "main_hit": 0}
    for r in records:
        above = r.scores >= conf
        boxes, scores = r.boxes[above], r.scores[above]
        if len(boxes):
            big = _area_fraction(boxes, r.width, r.height) >= min_area
            boxes, scores = boxes[big], scores[big]
        if not above.any():
            counts["below_conf"] += 1
            continue
        if len(boxes) == 0:
            counts["too_small"] += 1
            continue
        counts["kept"] += 1
        top = boxes[int(np.argmax(scores))]
        if len(r.gt):
            ious = iou(top, r.gt)
            counts["hit"] += int(ious.max() >= iou_threshold)
            largest = int(np.argmax(_area_fraction(r.gt, r.width, r.height)))
            counts["main_hit"] += int(ious[largest] >= iou_threshold)
    rate = (lambda k: round(counts[k] / n, 4)) if n else (lambda k: 0.0)
    return {
        "fallback_rate": round(rate("below_conf") + rate("too_small"), 4),
        "fallback_below_conf": rate("below_conf"),
        "fallback_too_small": rate("too_small"),
        "hit_rate": rate("hit"),
        "main_item_hit_rate": rate("main_hit"),
    }


def ground_truth_stats(records: list[ImageRecord], min_area: float) -> dict:
    largest = [float(_area_fraction(r.gt, r.width, r.height).max()) for r in records if len(r.gt)]
    all_areas = np.concatenate(
        [_area_fraction(r.gt, r.width, r.height) for r in records if len(r.gt)] or [np.zeros(0)]
    )
    return {
        "images": len(records),
        "boxes": int(sum(len(r.gt) for r in records)),
        "median_largest_item_area": round(float(np.median(largest)), 4) if largest else 0.0,
        "share_images_largest_item_below_min_area": round(
            float(np.mean(np.array(largest) < min_area)), 4
        )
        if largest
        else 0.0,
        "share_items_below_min_area": round(float(np.mean(all_areas < min_area)), 4)
        if len(all_areas)
        else 0.0,
    }


def diagnose(
    records: list[ImageRecord],
    confs: list[float],
    min_areas: list[float],
    current_conf: float,
    current_min_area: float,
) -> dict:
    grid = {
        f"conf{c:g}_area{a:g}": evaluate_setting(records, c, a) for c in confs for a in min_areas
    }
    return {
        "current": evaluate_setting(records, current_conf, current_min_area),
        "ground_truth": ground_truth_stats(records, current_min_area),
        "grid": grid,
    }
