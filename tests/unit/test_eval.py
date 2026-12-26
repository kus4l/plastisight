"""Unit tests for the Step 7 evaluation harness: score vectors, fixed fusion, metrics, tuning."""

from __future__ import annotations

import math

import numpy as np
import pytest

from plastisight.contracts import UNKNOWN, BrandScore, FusedResult, ManifestRow, Source, Split
from plastisight.eval import metrics as M
from plastisight.eval.harness import (
    evaluate_baselines,
    finite,
    to_arrays,
    tune_fusion,
    tune_threshold,
)
from plastisight.eval.run import EvaluationError, partition_note, select_partitions
from plastisight.fusion.scores import FixedWeightFusion, class_list, score_vector, softmax

CLASSES = ["a", "b", "c", UNKNOWN]


# ------------------------------------------------------------------------------ score vectors --


def test_class_list_puts_unknown_last_once():
    assert class_list(["a", UNKNOWN, "b"]) == ["a", "b", UNKNOWN]


def test_score_vector_fills_missing_with_zero_and_clips():
    v = score_vector({"a": 0.7, "b": -0.2, "zzz": 0.9, UNKNOWN: 0.8}, CLASSES)
    assert v.tolist() == [0.7, 0.0, 0.0, 0.0]
    v = score_vector([BrandScore(brand="c", score=1.3)], CLASSES)
    assert v.tolist() == [0.0, 0.0, 1.0, 0.0]


def test_softmax_rows_sum_to_one_and_temperature_sharpens():
    p_soft = softmax(np.array([1.0, 0.0]), 1.0)
    p_sharp = softmax(np.array([1.0, 0.0]), 0.1)
    assert p_soft.sum() == pytest.approx(1.0) and p_sharp[0] > p_soft[0]


# ----------------------------------------------------------------------------- fixed fusion --


def test_weight_one_ignores_logo_and_zero_ignores_text():
    text, logo = score_vector({"a": 0.9}, CLASSES), score_vector({"b": 0.9}, CLASSES)
    assert FixedWeightFusion(1.0, 0.3, 0.1).probs(text, logo).argmax() == 0
    assert FixedWeightFusion(0.0, 0.3, 0.1).probs(text, logo).argmax() == 1


def test_unknown_wins_when_every_brand_is_below_the_unknown_score():
    text, logo = score_vector({"a": 0.2}, CLASSES), score_vector({"a": 0.1}, CLASSES)
    p = FixedWeightFusion(0.5, 0.4, 0.1).probs(text, logo)
    assert CLASSES[p.argmax()] == UNKNOWN


def test_fuse_returns_a_valid_fused_result():
    f = FixedWeightFusion(0.6, 0.3, 0.2)
    res = f.fuse({"a": 0.8}, [BrandScore(brand="b", score=0.5)], CLASSES)
    assert isinstance(res, FusedResult) and res.text_weight == 0.6
    assert sum(res.probs.values()) == pytest.approx(1.0) and UNKNOWN in res.probs
    assert res.text_scores == {"a": 0.8} and res.logo_scores == {"b": 0.5}


@pytest.mark.parametrize("w,t", [(1.5, 0.1), (-0.1, 0.1), (0.5, 0.0)])
def test_fixed_fusion_rejects_bad_settings(w, t):
    with pytest.raises(ValueError):
        FixedWeightFusion(w, 0.3, t)


# ----------------------------------------------------------------------------------- metrics --


def onehot(idx, c=4, p=1.0):
    out = np.full((len(idx), c), (1 - p) / (c - 1))
    out[np.arange(len(idx)), idx] = p
    return out


def test_topk_accuracy():
    probs = np.array([[0.5, 0.3, 0.2, 0.0], [0.5, 0.3, 0.2, 0.0], [0.1, 0.2, 0.3, 0.4]])
    y = np.array([0, 2, 0])
    assert M.topk_accuracy(y, probs, 1) == pytest.approx(1 / 3)
    assert M.topk_accuracy(y, probs, 3) == pytest.approx(2 / 3)


def test_per_class_f1_by_hand():
    # true: a a b b ; predicted: a b b b  -> a: P=1 R=.5 F1=2/3 ; b: P=2/3 R=1 F1=.8
    y = np.array([0, 0, 1, 1])
    per = M.per_class_f1(y, onehot([0, 1, 1, 1]), CLASSES)
    assert per["a"]["f1"] == pytest.approx(2 / 3) and per["b"]["f1"] == pytest.approx(0.8)
    assert "c" not in per  # never true and never predicted
    assert M.macro_f1(y, onehot([0, 1, 1, 1]), CLASSES) == pytest.approx((2 / 3 + 0.8) / 2)


def test_macro_f1_ignores_classes_that_are_only_predicted():
    # c is predicted once but never true: it lowers b's recall, but is not averaged in itself.
    y = np.array([0, 1])
    assert M.macro_f1(y, onehot([0, 2]), CLASSES) == pytest.approx((1.0 + 0.0) / 2)


def test_ece_is_zero_when_confidence_equals_accuracy():
    # 10 images at confidence 0.8, 8 right: perfectly calibrated.
    y = np.array([0] * 8 + [1] * 2)
    probs = np.tile([0.8, 0.2 / 3, 0.2 / 3, 0.2 / 3], (10, 1))
    assert M.ece(y, probs) == pytest.approx(0.0, abs=1e-12)


def test_ece_of_overconfident_predictions():
    y = np.array([0, 1])  # both predicted "a" with confidence 0.9; one right -> |0.5 - 0.9|
    probs = np.tile([0.9, 0.1 / 3, 0.1 / 3, 0.1 / 3], (2, 1))
    assert M.ece(y, probs) == pytest.approx(0.4)
    bins = M.reliability_bins(y, probs, 10)
    assert sum(b["count"] for b in bins) == 2 and len(bins) == 10


def test_confidence_of_one_lands_in_the_last_bin():
    bins = M.reliability_bins(np.array([0]), onehot([0]), 15)
    assert bins[-1]["count"] == 1


def test_brier_and_nll():
    y = np.array([0, 1])
    assert M.brier(y, onehot([0, 1])) == pytest.approx(0.0)
    assert M.brier(y, np.full((2, 4), 0.25)) == pytest.approx(0.75)
    assert M.nll(y, np.full((2, 4), 0.25)) == pytest.approx(math.log(4))


def test_risk_coverage_and_aurc():
    conf, correct = [0.9, 0.8, 0.7, 0.6], [True, True, False, True]
    cov, risk = M.risk_coverage(conf, correct)
    assert cov.tolist() == [0.25, 0.5, 0.75, 1.0]
    assert risk.tolist() == pytest.approx([0.0, 0.0, 1 / 3, 0.25])
    assert M.aurc(conf, correct) == pytest.approx((0 + 0 + 1 / 3 + 0.25) / 4)


def test_selective_accepts_at_or_above_threshold():
    s = M.selective([0.9, 0.8, 0.7], [True, False, True], 0.8)
    assert s == {"coverage": pytest.approx(2 / 3), "selective_risk": 0.5, "accepted": 2.0}
    assert M.selective([0.5], [True], 0.9)["selective_risk"] == 0.0  # nothing accepted


def test_bootstrap_ci_is_seeded_and_keeps_items_together():
    groups = ["i1", "i1", "i2", "i2", "i3", "i3"]
    values = np.array([1, 1, 0, 0, 1, 1], dtype=float)
    seen_pairs = []

    def stat(idx):
        # Photos of one item are adjacent: an index i (even) must always come with i + 1.
        idx = list(idx)
        seen_pairs.append(all(i + 1 in idx for i in idx if i % 2 == 0))
        return float(values[idx].mean())

    a = M.bootstrap_ci(stat, groups, 200, seed=3)
    b = M.bootstrap_ci(stat, groups, 200, seed=3)
    assert a == b and all(seen_pairs)
    assert 0.0 <= a[0] <= a[1] <= 1.0


def test_bootstrap_ci_of_a_constant_is_that_constant():
    assert M.bootstrap_ci(lambda idx: 0.5, ["a", "b", "c"], 50, seed=0) == (0.5, 0.5)


# ------------------------------------------------------------------------------------ tuning --


def records(labels, text, logo, split="val", damage=None):
    out = []
    for i, (lab, t, lg) in enumerate(zip(labels, text, logo, strict=True)):
        out.append(
            {
                "image_id": f"{split}{i}", "item_id": f"{split}-item{i}", "label": lab,
                "split": split, "damage_level": damage, "text_scores": t, "logo_scores": lg,
                "latency_ms": {"detector": 5.0, "text": 50.0, "logo": 20.0},
            }
        )  # fmt: skip
    return out


def informative_text_set(n=30, seed=0, split="val"):
    """Text names the right brand; logo is random noise. Some images are unknown."""
    rng = np.random.default_rng(seed)
    labels, text, logo = [], [], []
    for i in range(n):
        lab = ["a", "b", "c", UNKNOWN][i % 4]
        labels.append(lab)
        text.append({} if lab == UNKNOWN else {lab: 0.9})
        logo.append({b: float(rng.uniform(0.2, 0.6)) for b in "abc"})
    return records(labels, text, logo, split)


GRID = {"weights": [0.0, 0.5, 1.0], "unknown_scores": [0.1, 0.4, 0.7],
        "temperatures": [0.05, 0.2, 1.0]}  # fmt: skip


def test_tune_fusion_trusts_the_informative_stream():
    tuned = tune_fusion(to_arrays(informative_text_set(), CLASSES), **GRID)
    assert tuned.text_weight == 1.0


def test_tune_threshold_keeps_the_most_coverage_within_alpha():
    conf = [0.95, 0.9, 0.8, 0.7, 0.6]
    correct = [True, True, True, False, True]
    t, cov, risk = tune_threshold(conf, correct, alpha=0.0)
    assert t == 0.8 and cov == pytest.approx(0.6) and risk == 0.0
    t, cov, _ = tune_threshold(conf, correct, alpha=0.25)
    assert t == 0.6 and cov == 1.0


def test_tune_threshold_defers_everything_when_nothing_is_safe():
    t, cov, _ = tune_threshold([0.9, 0.8], [False, False], alpha=0.05)
    assert t > 1.0 and cov == 0.0


EVAL_CFG = {
    "seeds": [0, 1],
    "alpha": 0.1,
    "ece_bins": 10,
    "bootstrap": {"resamples": 50, "level": 0.9, "metrics": ["top1", "ece", "coverage"]},
    "tune": GRID,
    "baselines": {
        "B1": {"text_weight": 1.0},
        "B2": {"text_weight": 0.0},
        "B3": {"text_weight": "tune"},
        "B4": {"text_weight": "tune", "threshold": True},
    },
}


def test_evaluate_baselines_runs_all_four():
    res = evaluate_baselines(informative_text_set(), informative_text_set(20, 1, "test"),
                             CLASSES, EVAL_CFG)  # fmt: skip
    assert list(res) == ["B1", "B2", "B3", "B4"]
    assert (
        res["B1"]["overall"]["top1"] == 1.0
        and res["B1"]["overall"]["top1"] > (res["B2"]["overall"]["top1"])
    )
    assert "coverage" in res["B4"]["overall"] and "coverage" not in res["B3"]["overall"]
    assert res["B4"]["tuned"]["threshold"] is not None
    assert len(res["B3"]["per_seed"]) == 2 and res["B3"]["seed_sd"]["top1"] == 0.0
    assert set(res["B1"]["latency_ms"]) == {"detector", "text", "logo", "fusion"}


def test_tuning_never_looks_at_the_evaluated_records():
    """Leakage check: wildly different eval records must not change any tuned setting."""
    val = informative_text_set()
    test_a = informative_text_set(20, 1, "test")
    test_b = records([UNKNOWN] * 20, [{"a": 1.0}] * 20, [{"b": 1.0}] * 20, "test")
    a = evaluate_baselines(val, test_a, CLASSES, EVAL_CFG)
    b = evaluate_baselines(val, test_b, CLASSES, EVAL_CFG)
    for name in a:
        assert a[name]["tuned"] == b[name]["tuned"]
    assert a["B3"]["overall"]["top1"] != b["B3"]["overall"]["top1"]


def test_unknown_baseline_name_is_rejected():
    with pytest.raises(ValueError, match="unknown baseline"):
        evaluate_baselines(informative_text_set(), informative_text_set(), CLASSES, EVAL_CFG,
                           names=["B9"])  # fmt: skip


def test_results_are_broken_down_by_damage_level():
    test = records(["a", "b"], [{"a": 0.9}, {"b": 0.9}], [{}, {}], "test", damage=2)
    test += records(["a"], [{}], [{}], "test", damage=None)
    test[-1]["image_id"], test[-1]["item_id"] = "x", "x"
    res = evaluate_baselines(informative_text_set(), test, CLASSES, EVAL_CFG, names=["B1"])
    by = res["B1"]["by_damage"]
    assert by["2"]["images"] == 2 and by["2"]["top1"] == 1.0 and by["not given"]["images"] == 1


def test_finite_drops_undefined_values():
    assert finite({"a": 1.0, "b": float("nan"), "c": {"d": None}, "e": [1, float("inf")],
                   "f": "text", "g": True}) == {"a": 1.0, "e": [1]}  # fmt: skip


# -------------------------------------------------------------------------- partition rules --


def row(i, split, source=Source.DEV):
    damage = 1 if source == Source.FIELD else None
    return ManifestRow(item_id=f"i{i}", image_id=f"p{i}", image_path=f"{i}.jpg", brand="a",
                       split=split, source=source, damage_level=damage)  # fmt: skip


def test_select_partitions_tunes_on_val_and_measures_test():
    rows = [row(0, Split.VAL), row(1, Split.TEST), row(2, Split.CALIB), row(3, Split.TRAIN)]
    tune, measured = select_partitions(rows, "test")
    assert [r.split for r in tune] == [Split.VAL] and [r.split for r in measured] == [Split.TEST]


@pytest.mark.parametrize("split", ["calib", "train", "unassigned"])
def test_select_partitions_refuses_calib_and_train(split):
    with pytest.raises(EvaluationError, match="calib is reserved"):
        select_partitions([row(0, Split.VAL), row(1, Split.TEST)], split)


def test_select_partitions_needs_splits_and_val():
    with pytest.raises(EvaluationError, match="make_splits"):
        select_partitions([row(0, Split.UNASSIGNED)], "test")
    with pytest.raises(EvaluationError, match="no val rows"):
        select_partitions([row(0, Split.TEST)], "test")


def test_partition_note_labels_dev_and_val_results():
    assert "engineering" in partition_note([row(0, Split.TEST)], "test")
    field = [row(0, Split.TEST, Source.FIELD)]
    assert "optimistic" in partition_note(field, "val")
    assert "final" in partition_note(field, "test")


def test_separable_val_pushes_temperature_to_the_grid_edge_and_is_flagged():
    tuned = tune_fusion(to_arrays(informative_text_set(), CLASSES), **GRID)
    assert tuned.temperature == min(GRID["temperatures"]) and "temperature" in tuned.at_grid_edge
