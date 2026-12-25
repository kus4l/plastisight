"""Lexicon matching on the kind of messy text OCR returns from damaged packaging."""

import pytest

from plastisight.config import CONFIG_DIR, load_config
from plastisight.contracts import OcrToken
from plastisight.data.brands import BrandCatalog, load_brands
from plastisight.text.matcher import LexiconMatcher, build_candidates, fix_lookalikes, similarity


@pytest.fixture(scope="module")
def matcher():
    cfg = load_config("text.yaml")
    return LexiconMatcher.from_config(load_brands(CONFIG_DIR / "brands.yaml"), cfg["text"]["match"])


def toks(*texts, conf=0.9):
    return [OcrToken(text=t, confidence=conf) for t in texts]


def top(result):
    return result.brand_scores[0].brand if result.brand_scores else None


@pytest.mark.parametrize(
    "texts,brand",
    [
        (["C0ca-Cola"], "coca_cola"),  # digit zero read for the letter o
        (["COCA-COLA"], "coca_cola"),
        (["COCA", "COLA"], "coca_cola"),  # one word split into two tokens
        (["CocaCola"], "coca_cola"),  # space lost
        (["cocacolazero"], "coca_cola"),  # run together with the next word
        (["Coca-Co1a"], "coca_cola"),  # digit one read for the letter l
        (["NESTLF"], "nestle"),  # last letter misread
        (["NESTL"], "nestle"),  # last letter torn off
        (["Nestlé"], "nestle"),  # accent
        (["ringles"], "pringles"),  # first letter torn off
        (["PRINGLES", "original"], "pringles"),
        (["PEPS"], "pepsi"),  # partial word
        (["pepsi"], "pepsi"),
        (["LAY'S"], "lays"),  # apostrophe
        (["Lays", "classic"], "lays"),
        (["SPR1TE"], "sprite"),
        (["Coke"], "coca_cola"),
        (["ENJOY", "COKE"], "coca_cola"),
    ],
)
def test_messy_strings_match_the_right_brand(matcher, texts, brand):
    assert top(matcher.match(toks(*texts))) == brand


@pytest.mark.parametrize(
    "texts",
    [
        ["always", "fresh"],  # contains "lays" inside a word, and scores 0.80 by plain ratio
        ["hello", "world"],
        ["500", "ml"],
        ["best", "before", "2026"],
        ["cok"],  # short aliases need an exact match
        ["recycle"],
    ],
)
def test_ordinary_text_matches_no_brand(matcher, texts):
    res = matcher.match(toks(*texts))
    assert res.brand_scores == []
    assert res.reliability.token_count == len(texts)  # text was found, it just names no brand
    assert res.reliability.best_match_score == 0.0


def test_no_tokens_gives_empty_result(matcher):
    res = matcher.match([])
    assert res.is_empty and res.reliability.token_count == 0


def test_reliability_signals(matcher):
    res = matcher.match(
        [OcrToken(text="Coca-Cola", confidence=0.9), OcrToken(text="Pepsi", confidence=0.5)]
    )
    assert [s.brand for s in res.brand_scores] == ["coca_cola", "pepsi"]
    r = res.reliability
    assert r.mean_ocr_confidence == pytest.approx(0.7)
    assert r.best_match_score == pytest.approx(1.0)
    assert r.margin == pytest.approx(0.0)  # both read perfectly: the stream is torn
    assert r.token_count == 2


def test_margin_is_top1_minus_top2(matcher):
    res = matcher.match(toks("Coca-Cola", "PEPS"))
    assert res.brand_scores[0].brand == "coca_cola"
    expected = res.brand_scores[0].score - res.brand_scores[1].score
    assert res.reliability.margin == pytest.approx(expected) and expected > 0


def test_joined_tokens_use_the_lowest_confidence(matcher):
    res = matcher.match(
        [OcrToken(text="COCA", confidence=0.9), OcrToken(text="COLA", confidence=0.4)]
    )
    m = res.matches[0]
    assert m.brand == "coca_cola" and m.ocr_text == "coca cola"
    assert m.ocr_confidence == pytest.approx(0.4)


def test_on_a_tie_the_more_confident_reading_wins(matcher):
    res = matcher.match(
        [OcrToken(text="pepsi", confidence=0.3), OcrToken(text="PEPSI", confidence=0.95)]
    )
    assert res.matches[0].ocr_confidence == pytest.approx(0.95)


def test_one_score_per_brand_sorted(matcher):
    res = matcher.match(toks("coca cola", "coke", "Coca-Cola", "nestle"))
    names = [s.brand for s in res.brand_scores]
    assert len(names) == len(set(names))
    scores = [s.score for s in res.brand_scores]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_fix_lookalikes():
    assert "coca-cola" in fix_lookalikes("C0ca-Co1a")
    assert fix_lookalikes("500") == set()  # numbers stay numbers
    assert "sprite" in fix_lookalikes("SPR1TE")  # "1" read as "i" ...
    assert "cola" in fix_lookalikes("co1a")  # ... or as "l"


def test_candidates_include_ngrams_and_digit_fixed_variants():
    cands = {c.text for c in build_candidates(toks("C0CA", "COLA", "zero"), max_ngram=2)}
    assert {"c0ca", "coca", "cola", "coca cola", "c0ca cola", "cola zero"} <= cands
    assert "coca cola zero" not in cands  # longer than max_ngram
    no_fix = {c.text for c in build_candidates(toks("C0CA"), fix_digits=False)}
    assert no_fix == {"c0ca"}


def test_similarity_rules():
    assert similarity("coca cola", "coca cola") == 1.0
    assert similarity("cocacola", "coca cola") == 1.0  # spaces ignored
    assert similarity("lays", "lays") == 1.0
    assert similarity("always", "lays") == 0.0  # short alias: exact only
    assert similarity("lays chips", "lays") == 1.0  # ... or as a whole word
    embedded = similarity("cocacolazero", "coca cola")
    assert embedded == pytest.approx(0.95)  # found inside a longer word, small penalty
    assert similarity("", "pepsi") == 0.0


def test_min_score_is_respected():
    catalog = BrandCatalog(
        brands=[{"name": "nestle", "display_name": "Nestle", "aliases": ["nestle"]}]
    )
    strict = LexiconMatcher(catalog, min_score=0.95)
    loose = LexiconMatcher(catalog, min_score=0.80)
    assert strict.match(toks("NESTLF")).brand_scores == []
    assert top(loose.match(toks("NESTLF"))) == "nestle"
    with pytest.raises(ValueError):
        LexiconMatcher(catalog, min_score=0.0)


def test_new_brands_need_no_code_changes():
    # A Sri Lankan brand added in brands.yaml is matched with no code change.
    catalog = BrandCatalog(
        brands=[{"name": "elephant_house", "display_name": "Elephant House",
                 "aliases": ["elephant house", "ElephantHouse"]}]
    )  # fmt: skip
    assert top(LexiconMatcher(catalog).match(toks("ELEPHANT", "H0USE"))) == "elephant_house"
