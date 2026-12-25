import numpy as np
import pytest

from plastisight.detector.diagnose import (
    ImageRecord,
    diagnose,
    evaluate_setting,
    ground_truth_stats,
    iou,
    yolo_labels_to_xyxy,
)

W, H = 100, 100


def rec(gt, boxes, scores):
    return ImageRecord(
        "x",
        W,
        H,
        np.array(gt, float).reshape(-1, 4),
        np.array(boxes, float).reshape(-1, 4),
        np.array(scores, float),
    )


def test_yolo_labels_to_xyxy():
    boxes = yolo_labels_to_xyxy(["0 0.5 0.5 0.2 0.4", "bad line"], W, H)
    assert boxes.tolist() == [[40, 30, 60, 70]]


def test_iou():
    assert iou(
        np.array([0, 0, 10, 10.0]), np.array([[0, 0, 10, 10.0], [5, 0, 15, 10.0]])
    ) == pytest.approx([1.0, 1 / 3])
    assert len(iou(np.array([0, 0, 1, 1.0]), np.zeros((0, 4)))) == 0


def test_fallback_causes_are_separated():
    records = [
        rec([[0, 0, 50, 50]], [[0, 0, 50, 50]], [0.1]),  # below conf at 0.25
        rec([[0, 0, 5, 5]], [[0, 0, 5, 5]], [0.9]),  # 0.25% of image: too small at 1%
        rec([[0, 0, 50, 50]], [[0, 0, 50, 50]], [0.9]),  # kept and hits
        rec([[0, 0, 50, 50]], [], []),  # nothing at all: below conf
    ]
    r = evaluate_setting(records, conf=0.25, min_area=0.01)
    assert r["fallback_below_conf"] == 0.5
    assert r["fallback_too_small"] == 0.25
    assert r["fallback_rate"] == 0.75
    assert r["hit_rate"] == 0.25


def test_lower_thresholds_reduce_fallback():
    records = [rec([[0, 0, 5, 5]], [[0, 0, 5, 5]], [0.1])]
    assert evaluate_setting(records, 0.25, 0.01)["fallback_rate"] == 1.0
    r = evaluate_setting(records, 0.05, 0.0)
    assert r["fallback_rate"] == 0.0 and r["hit_rate"] == 1.0


def test_main_item_hit_needs_the_largest_item():
    # Top box hits the small item, not the large one.
    records = [rec([[0, 0, 10, 10], [20, 20, 90, 90]], [[0, 0, 10, 10]], [0.9])]
    r = evaluate_setting(records, 0.25, 0.0)
    assert r["hit_rate"] == 1.0 and r["main_item_hit_rate"] == 0.0


def test_ground_truth_stats_and_grid():
    records = [rec([[0, 0, 5, 5]], [], []), rec([[0, 0, 50, 50]], [], [])]
    gt = ground_truth_stats(records, 0.01)
    assert gt["images"] == 2 and gt["share_images_largest_item_below_min_area"] == 0.5
    out = diagnose(records, [0.1, 0.25], [0.0, 0.01], 0.25, 0.01)
    assert set(out) == {"current", "ground_truth", "grid"} and len(out["grid"]) == 4
