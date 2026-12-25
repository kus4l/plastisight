import numpy as np
import pytest
from pydantic import ValidationError

from plastisight.contracts import (
    UNKNOWN,
    BrandScore,
    DamageLevel,
    Detection,
    FusedResult,
    GateDecision,
    LexiconMatch,
    LogoResult,
    ManifestRow,
    OcrToken,
    Source,
    Split,
    TextReliability,
    TextResult,
    top_margin,
)


def row(**kw):
    base = dict(item_id="i1", image_id="m1", image_path="dev/a.jpg", brand="brand_a", source="dev")
    base.update(kw)
    return ManifestRow(**base)


# ---------------- ManifestRow ----------------


def test_minimal_row_defaults():
    r = row()
    assert r.split == Split.UNASSIGNED
    assert r.source == Source.DEV
    assert r.damage_level is None


def test_coordinates_rounded_for_privacy():
    r = row(lat=6.9270786, lon=79.8612437)
    assert (r.lat, r.lon) == (6.927, 79.861)


@pytest.mark.parametrize("kw", [{"lat": 6.9}, {"lon": 79.8}])
def test_lat_lon_must_come_together(kw):
    with pytest.raises(ValidationError, match="both"):
        row(**kw)


@pytest.mark.parametrize("kw", [{"lat": 91, "lon": 0}, {"lat": 0, "lon": -181}])
def test_coordinates_out_of_range(kw):
    with pytest.raises(ValidationError):
        row(**kw)


def test_windows_path_converted_to_forward_slashes():
    assert row(image_path=r"field\site1\a.jpg").image_path == "field/site1/a.jpg"


@pytest.mark.parametrize("p", ["/abs/a.jpg", "C:/data/a.jpg", r"C:\data\a.jpg", "../a.jpg"])
def test_absolute_or_escaping_paths_rejected(p):
    with pytest.raises(ValidationError):
        row(image_path=p)


def test_field_images_need_damage_level():
    with pytest.raises(ValidationError, match="damage_level"):
        row(source="field")
    assert row(source="field", damage_level=2).damage_level == DamageLevel.MODERATE


@pytest.mark.parametrize(
    "bad",
    [
        {"damage_level": 4},
        {"split": "validation"},
        {"source": "web"},
        {"brand": "  "},
        {"brnad": "x"},
    ],
)
def test_invalid_values_and_typos_rejected(bad):
    with pytest.raises(ValidationError):
        row(**bad)


def test_assignment_is_validated():
    r = row()
    with pytest.raises(ValidationError):
        r.split = "nope"


# ---------------- Detection ----------------


def test_detection_with_crop_and_json_excludes_crop():
    crop = np.zeros((10, 20, 3), dtype=np.uint8)
    d = Detection(box=(0, 0, 20, 10), confidence=0.9, crop=crop)
    assert d.crop.shape == (10, 20, 3)
    assert "crop" not in d.model_dump()


@pytest.mark.parametrize("box", [(10, 0, 5, 10), (0, 10, 10, 10), (-1, 0, 5, 5)])
def test_detection_bad_box(box):
    with pytest.raises(ValidationError):
        Detection(box=box, confidence=0.5)


@pytest.mark.parametrize(
    "crop",
    [
        np.zeros((10, 10), np.uint8),
        np.zeros((10, 10, 3), np.float32),
        np.zeros((0, 5, 3), np.uint8),
        "image",
    ],
)
def test_detection_bad_crop(crop):
    with pytest.raises(ValidationError):
        Detection(box=(0, 0, 5, 5), confidence=0.5, crop=crop)


@pytest.mark.parametrize("c", [-0.1, 1.1])
def test_detection_confidence_range(c):
    with pytest.raises(ValidationError):
        Detection(box=(0, 0, 5, 5), confidence=c)


# ---------------- TextResult ----------------


def test_empty_text_result():
    t = TextResult.empty()
    assert t.is_empty
    assert t.reliability.token_count == 0


def test_text_result_full():
    t = TextResult(
        tokens=[OcrToken(text="C0ca-Cola", confidence=0.8)],
        matches=[
            LexiconMatch(
                brand="coca_cola",
                alias="coca cola",
                ocr_text="coca cola",
                score=0.95,
                ocr_confidence=0.8,
            )
        ],
        brand_scores=[
            BrandScore(brand="coca_cola", score=0.95),
            BrandScore(brand="pepsi", score=0.3),
        ],
        reliability=TextReliability(
            mean_ocr_confidence=0.8, best_match_score=0.95, margin=0.65, token_count=1
        ),
    )
    assert not t.is_empty
    assert top_margin(t.brand_scores) == pytest.approx(0.65)


def test_text_scores_must_be_sorted_unique_and_in_range():
    rel = TextReliability(mean_ocr_confidence=0, best_match_score=0, margin=0, token_count=0)
    with pytest.raises(ValidationError, match="sorted"):
        TextResult(
            brand_scores=[BrandScore(brand="a", score=0.1), BrandScore(brand="b", score=0.9)],
            reliability=rel,
        )
    with pytest.raises(ValidationError, match="once"):
        TextResult(
            brand_scores=[BrandScore(brand="a", score=0.9), BrandScore(brand="a", score=0.1)],
            reliability=rel,
        )
    with pytest.raises(ValidationError):
        TextResult(brand_scores=[BrandScore(brand="a", score=1.5)], reliability=rel)


def test_text_token_count_must_match():
    rel = TextReliability(mean_ocr_confidence=0, best_match_score=0, margin=0, token_count=2)
    with pytest.raises(ValidationError, match="token_count"):
        TextResult(tokens=[OcrToken(text="x", confidence=0.5)], reliability=rel)


# ---------------- LogoResult ----------------


def test_logo_from_scores_computes_margin():
    r = LogoResult.from_scores(
        [BrandScore(brand="a", score=0.8), BrandScore(brand="b", score=0.5)], ["ref1", "ref2"]
    )
    assert r.margin == pytest.approx(0.3)


def test_logo_wrong_margin_rejected():
    with pytest.raises(ValidationError, match="margin"):
        LogoResult(
            brand_scores=[BrandScore(brand="a", score=0.8), BrandScore(brand="b", score=0.5)],
            margin=0.1,
        )


def test_logo_empty_and_similarity_range():
    assert LogoResult().is_empty
    with pytest.raises(ValidationError):
        LogoResult.from_scores([BrandScore(brand="a", score=1.5)], [])


def test_top_margin_edge_cases():
    assert top_margin([]) == 0.0
    assert top_margin([BrandScore(brand="a", score=0.4)]) == 0.4


# ---------------- FusedResult ----------------


def test_fused_result_ranked():
    f = FusedResult(probs={"a": 0.7, "b": 0.2, UNKNOWN: 0.1}, text_weight=0.6)
    assert f.top_brand == "a"
    assert [b for b, _ in f.ranked] == ["a", "b", UNKNOWN]


@pytest.mark.parametrize(
    "probs",
    [{"a": 0.9, "b": 0.1}, {"a": 0.5, UNKNOWN: 0.4}, {"a": 1.2, UNKNOWN: -0.2}],
)
def test_fused_result_invalid_probs(probs):
    with pytest.raises(ValidationError):
        FusedResult(probs=probs, text_weight=0.5)


def test_fused_weight_range():
    with pytest.raises(ValidationError):
        FusedResult(probs={UNKNOWN: 1.0}, text_weight=1.5)


# ---------------- GateDecision ----------------


def test_singleton_is_accept():
    g = GateDecision(prediction_set=["a"], decision="accept", alpha=0.05, message="Confident: a")
    assert g.accepted_brand == "a"


@pytest.mark.parametrize("pset", [[], ["a", "b"]])
def test_empty_or_multi_is_defer(pset):
    g = GateDecision(prediction_set=pset, decision="defer", alpha=0.05, message="Needs review")
    assert g.accepted_brand is None


@pytest.mark.parametrize(
    "pset,decision", [(["a"], "defer"), ([], "accept"), (["a", "b"], "accept")]
)
def test_inconsistent_decision_rejected(pset, decision):
    with pytest.raises(ValidationError):
        GateDecision(prediction_set=pset, decision=decision, alpha=0.05, message="x")


@pytest.mark.parametrize("alpha", [0, 1, -0.1])
def test_alpha_range(alpha):
    with pytest.raises(ValidationError):
        GateDecision(prediction_set=["a"], decision="accept", alpha=alpha, message="x")


def test_gate_duplicate_brands_rejected():
    with pytest.raises(ValidationError):
        GateDecision(prediction_set=["a", "a"], decision="defer", alpha=0.05, message="x")
