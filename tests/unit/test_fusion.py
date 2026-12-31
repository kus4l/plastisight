"""Unit tests for the Step 8 fusion module, including the synthetic conflict cases from the brief:
text strong + logo weak, the reverse, both weak, and the two disagreeing."""

from __future__ import annotations

import numpy as np
import pytest

from plastisight.contracts import (
    UNKNOWN,
    BrandScore,
    FusedResult,
    LogoResult,
    OcrToken,
    TextReliability,
    TextResult,
)
from plastisight.eval.harness import evaluate_baselines, to_arrays
from plastisight.fusion.learned import (
    FEATURES,
    LearnedFusion,
    feature_matrix,
    features_from_record,
    features_from_results,
    fit,
    fit_and_select,
    loss_and_grad,
)

BRANDS = ["a", "b", "c"]
CLASSES = BRANDS + [UNKNOWN]


def record(label, text=None, logo=None, ocr_conf=0.9, tokens=2, split="train", i=0):
    """A stream record. ``text`` / ``logo`` = (brand, score) or None (stream found nothing)."""
    text_scores = {text[0]: text[1]} if text else {}
    logo_scores = {}
    if logo:
        logo_scores = {b: 0.15 for b in BRANDS}
        logo_scores[logo[0]] = logo[1]
    rel = {"best_match_score": text[1] if text else 0.0,
           "mean_ocr_confidence": ocr_conf if text else 0.0,
           "margin": text[1] if text else 0.0, "token_count": tokens if text else 0}  # fmt: skip
    ranked = sorted(logo_scores.values(), reverse=True)
    return {
        "image_id": f"{split}{i}", "item_id": f"{split}-{i}", "label": label, "split": split,
        "damage_level": None, "text_scores": text_scores, "text_reliability": rel,
        "logo_scores": logo_scores, "logo_margin": ranked[0] - ranked[1] if ranked else 0.0,
        "latency_ms": {"detector": 1.0, "text": 1.0, "logo": 1.0},
    }  # fmt: skip


def synthetic(n=400, seed=0, split="train"):
    """Each stream is either reliable (high score, right brand) or unreliable (low score, often a
    wrong brand), independently. A quarter of the images are unknown (both streams weak)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        if i % 4 == 3:
            wrong = BRANDS[rng.integers(3)]
            out.append(
                record(
                    UNKNOWN,
                    None if rng.random() < 0.7 else (wrong, 0.5),
                    (BRANDS[rng.integers(3)], rng.uniform(0.15, 0.3)),
                    split=split,
                    i=i,
                )
            )
            continue  # fmt: skip
        lab = BRANDS[i % 3]
        other = BRANDS[(i + 1) % 3]
        text_ok, logo_ok = rng.random() < 0.6, rng.random() < 0.6
        text = (lab, 1.0) if text_ok else (None if rng.random() < 0.5 else (other, 0.82))
        conf = rng.uniform(0.8, 1.0) if text_ok else rng.uniform(0.3, 0.6)
        logo = (lab, rng.uniform(0.55, 0.8)) if logo_ok else (other, rng.uniform(0.25, 0.4))
        out.append(record(lab, text, logo, ocr_conf=conf, split=split, i=i))
    return out


def arrays(recs):
    a = to_arrays(recs, CLASSES)
    return a.X, a.y, a.text, a.logo


@pytest.fixture(scope="module")
def model():
    m, _ = fit_and_select(arrays(synthetic(400, 0)), arrays(synthetic(150, 1, "val")),
                          [0.001, 0.01, 0.1], seed=0)  # fmt: skip
    return m


def probs_of(m, rec):
    a = to_arrays([rec], CLASSES)
    return m.probs(a.X, a.text, a.logo)[0], float(m.weights(a.X)[0])


# ----------------------------------------------------------------------------------- features --


def test_features_from_record_and_results_agree():
    rec = record("a", ("a", 0.9), ("a", 0.7), ocr_conf=0.8, tokens=3)
    x = features_from_record(rec)
    assert len(x) == len(FEATURES)
    assert x[FEATURES.index("text_best_match")] == 0.9
    assert x[FEATURES.index("logo_top")] == pytest.approx(0.7)
    assert x[FEATURES.index("agree")] == 1.0
    tr = TextResult(tokens=[OcrToken(text="a", confidence=0.8)] * 3,
                    brand_scores=[BrandScore(brand="a", score=0.9)],
                    reliability=TextReliability(mean_ocr_confidence=0.8, best_match_score=0.9,
                                                margin=0.9, token_count=3))  # fmt: skip
    lr = LogoResult.from_scores([BrandScore(brand="a", score=0.7),
                                 BrandScore(brand="b", score=0.15)], ["r"])  # fmt: skip
    assert features_from_results(tr, lr) == pytest.approx(x)


def test_features_when_a_stream_found_nothing():
    x = features_from_record(record(UNKNOWN))
    assert x.tolist() == [0.0] * len(FEATURES)


# ----------------------------------------------------------------------------------- fitting --


def test_gradient_matches_finite_differences():
    X, y, t, lg = arrays(synthetic(40, 3))
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)
    rng = np.random.default_rng(0)
    p = np.concatenate([rng.normal(0, 0.5, Z.shape[1]), [0.2, 0.4, np.log(0.2)]])
    _, g = loss_and_grad(p, Z, y, t, lg, 0.05)
    eps = 1e-6
    for i in range(len(p)):
        d = np.zeros_like(p)
        d[i] = eps
        num = (loss_and_grad(p + d, Z, y, t, lg, 0.05)[0]
               - loss_and_grad(p - d, Z, y, t, lg, 0.05)[0]) / (2 * eps)  # fmt: skip
        assert g[i] == pytest.approx(num, rel=1e-4, abs=1e-6)


def test_fit_is_reproducible_per_seed():
    train = arrays(synthetic(120, 5))
    a, b = fit(*train, l2=0.01, seed=1), fit(*train, l2=0.01, seed=1)
    assert a.theta == b.theta and a.info["converged"]


def test_strong_l2_shrinks_towards_a_fixed_weight():
    train = arrays(synthetic(200, 6))
    loose, tight = fit(*train, l2=0.001, seed=0), fit(*train, l2=100.0, seed=0)
    assert np.std(tight.weights(train[0])) < 0.2 * np.std(loose.weights(train[0]))


def test_save_and_load_round_trip(tmp_path, model):
    model.save(tmp_path / "fusion.json")
    back = LearnedFusion.load(tmp_path / "fusion.json")
    X, _, t, lg = arrays(synthetic(10, 9))
    assert back.probs(X, t, lg) == pytest.approx(model.probs(X, t, lg))


def test_load_refuses_other_features(tmp_path, model):
    import json

    model.save(tmp_path / "f.json")
    data = json.loads((tmp_path / "f.json").read_text())
    data["features"] = ["something_else"]
    (tmp_path / "f.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="other features"):
        LearnedFusion.load(tmp_path / "f.json")


# ---------------------------------------------------------------------- conflict cases (brief) --


def test_text_strong_logo_weak_trusts_text(model):
    p, w = probs_of(model, record("a", ("a", 1.0), ("b", 0.3), ocr_conf=0.95))
    assert CLASSES[p.argmax()] == "a" and w > 0.5


def test_logo_strong_text_weak_trusts_logo(model):
    p, w = probs_of(model, record("a", ("b", 0.82), ("a", 0.75), ocr_conf=0.4))
    assert CLASSES[p.argmax()] == "a" and w < 0.5


def test_logo_strong_no_text_trusts_logo(model):
    p, w = probs_of(model, record("a", None, ("a", 0.75)))
    assert CLASSES[p.argmax()] == "a" and w < 0.5


def test_both_weak_says_unknown(model):
    p, _ = probs_of(model, record(UNKNOWN, None, ("b", 0.2)))
    assert CLASSES[p.argmax()] == UNKNOWN


def test_disagreeing_streams_are_less_confident_than_agreeing_ones(model):
    agree, _ = probs_of(model, record("a", ("a", 1.0), ("a", 0.7), ocr_conf=0.9))
    disagree, _ = probs_of(model, record("a", ("a", 1.0), ("b", 0.7), ocr_conf=0.9))
    assert disagree.max() < agree.max()
    # Both named brands keep real probability, so a prediction set can hold both (Step 9).
    assert disagree[CLASSES.index("b")] > 0.01


def test_per_instance_weight_beats_a_fixed_weight_on_held_out_data(model):
    """The point of Step 8: when stream reliability varies per image, a learned weight should fit
    better than any single weight (ablation A3 on synthetic data)."""
    from plastisight.eval.harness import tune_fusion
    from plastisight.eval.metrics import nll

    val, test = to_arrays(synthetic(150, 1, "val"), CLASSES), to_arrays(synthetic(300, 2), CLASSES)
    fixed = tune_fusion(val, np.linspace(0, 1, 11), np.linspace(0, 0.9, 10),
                        [0.02, 0.05, 0.1, 0.2, 0.5]).fusion()  # fmt: skip
    learned_nll = nll(test.y, model.probs(test.X, test.text, test.logo))
    fixed_nll = nll(test.y, fixed.probs(test.text, test.logo))
    assert learned_nll < fixed_nll


def test_fuse_returns_a_valid_fused_result(model):
    tr = TextResult(tokens=[OcrToken(text="a", confidence=0.9)],
                    brand_scores=[BrandScore(brand="a", score=1.0)],
                    reliability=TextReliability(mean_ocr_confidence=0.9, best_match_score=1.0,
                                                margin=1.0, token_count=1))  # fmt: skip
    lr = LogoResult.from_scores([BrandScore(brand="b", score=0.3)], ["r"])
    res = model.fuse(tr, lr, CLASSES)
    assert isinstance(res, FusedResult) and res.top_brand == "a" and 0 <= res.text_weight <= 1


# ------------------------------------------------------------------------------ in the harness --

CFG = {
    "seeds": [0, 1],
    "alpha": 0.1,
    "ece_bins": 10,
    "bootstrap": {"resamples": 20, "level": 0.9, "metrics": ["top1"]},
    "tune": {
        "weights": [0.0, 0.5, 1.0],
        "unknown_scores": [0.2, 0.4],
        "temperatures": [0.05, 0.2],
    },  # fmt: skip
    "baselines": {"B3": {"text_weight": "tune"}, "F": {"fusion": "learned"}},
    "fusion": {"mode": "learned", "l2_grid": [0.01, 0.1]},
}


def test_harness_fits_on_train_and_varies_with_seed():
    res = evaluate_baselines(synthetic(60, 1, "val"), synthetic(80, 2, "test"), CLASSES, CFG,
                             fit_records=synthetic(200, 0))  # fmt: skip
    f = res["F"]
    assert f["tuned"]["fusion"] == "learned" and len(f["per_seed"]) == 2
    assert "mean_text_weight_eval" in f["tuned"] and "_weights" not in f["tuned"]


def test_learned_fusion_never_looks_at_the_evaluated_records():
    val, fitr = synthetic(60, 1, "val"), synthetic(200, 0)
    a = evaluate_baselines(val, synthetic(80, 2, "test"), CLASSES, CFG, fit_records=fitr)
    b = evaluate_baselines(val, [record(UNKNOWN, ("a", 1.0), ("b", 0.9), split="test")] * 5,
                           CLASSES, CFG, fit_records=fitr)  # fmt: skip
    for key in ("theta", "bias", "temperature", "unknown_score", "l2"):
        assert a["F"]["tuned"][key] == b["F"]["tuned"][key]


def test_fixed_mode_switch_is_the_ablation_a3():
    cfg = {**CFG, "fusion": {"mode": "fixed"}}
    res = evaluate_baselines(synthetic(60, 1, "val"), synthetic(80, 2, "test"), CLASSES, cfg,
                             fit_records=synthetic(50, 0))  # fmt: skip
    assert res["F"]["tuned"]["fusion"] == "fixed"
    assert res["F"]["overall"] == res["B3"]["overall"]


def test_learned_fusion_needs_train_images():
    with pytest.raises(ValueError, match="train images"):
        evaluate_baselines(synthetic(20, 1, "val"), synthetic(20, 2, "test"), CLASSES, CFG,
                           names=["F"])  # fmt: skip


def test_feature_matrix_shape():
    assert feature_matrix(synthetic(7)).shape == (7, len(FEATURES))
