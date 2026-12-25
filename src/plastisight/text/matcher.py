"""Fuzzy matching of OCR text against the brand lexicon (``brands.yaml`` aliases).

OCR on crushed, dirty packaging rarely returns clean words. Typical errors and how they are handled:

    error                      example               handled by
    -------------------------  --------------------  ------------------------------------------
    digit read for a letter    C0ca-Cola, PEPS1      also try a "digits as letters" variant
    one wrong / missing letter NESTLF, ringles       Indel similarity (rapidfuzz ``ratio``)
    word split in two          "COCA" "COLA"         join up to ``max_ngram`` neighbouring tokens
    words run together         CocaCola, cocacolazero compare without spaces; find the alias
                                                     inside a longer word (small penalty)
    case, accents, punctuation Nestlé, LAY'S         ``normalize_text`` (same as brands.yaml)

Short aliases (``coke``, ``lays``) are only accepted as exact matches, because a single edit on a
four-letter word already turns many ordinary words into a "brand" (``always`` vs ``lays`` scores
0.80).

The score of a match is pure text similarity in [0, 1]. The OCR engine's own confidence is kept
separately (``LexiconMatch.ocr_confidence`` and ``TextReliability``) so that fusion (Step 8) can
learn how much to trust each, instead of this module mixing them with a hand-picked formula.
"""

from __future__ import annotations

from dataclasses import dataclass

from rapidfuzz import fuzz

from plastisight.contracts import BrandScore, LexiconMatch, OcrToken, TextReliability, TextResult
from plastisight.contracts import top_margin as _top_margin
from plastisight.data.brands import BrandCatalog, normalize_text

# Look-alike digits and symbols that OCR engines put in place of letters.
_LOOKALIKE = str.maketrans(
    {"0": "o", "1": "l", "2": "z", "3": "e", "4": "a", "5": "s", "6": "g", "7": "t", "8": "b",
     "9": "g", "|": "l", "$": "s", "@": "a", "!": "i"}
)  # fmt: skip


# "1" is as often an "i" as an "l" (SPR1TE, Co1a), so both readings are tried.
_LOOKALIKE_ALT = str.maketrans({"1": "i"})


def fix_lookalikes(text: str) -> set[str]:
    """Readings of ``text`` with look-alike digits replaced by letters:
    ``"C0ca-Co1a"`` -> ``{"coca-cola", "coca-coia"}``. Only applied to text that contains a
    letter, so a pure number such as ``"500"`` is left alone (empty set)."""
    if not any(ch.isalpha() for ch in text):
        return set()
    low = text.lower()
    return {low.translate(_LOOKALIKE), low.translate(_LOOKALIKE_ALT).translate(_LOOKALIKE)}


@dataclass(frozen=True)
class Candidate:
    """A piece of OCR text to compare with the lexicon: one token or a few neighbouring tokens."""

    text: str  # normalized
    confidence: float  # lowest OCR confidence of the tokens used


def build_candidates(
    tokens: list[OcrToken], max_ngram: int = 3, fix_digits: bool = True
) -> list[Candidate]:
    """All single tokens plus runs of up to ``max_ngram`` neighbouring tokens (in OCR order),
    each normalized, and optionally also with look-alike digits read as letters."""
    best: dict[str, float] = {}

    def add(raw: str, conf: float) -> None:
        variants = {normalize_text(raw)}
        if fix_digits:
            variants |= {normalize_text(v) for v in fix_lookalikes(raw)}
        for v in variants:
            if v and conf > best.get(v, -1.0):
                best[v] = conf

    for i in range(len(tokens)):
        for n in range(1, max_ngram + 1):
            run = tokens[i : i + n]
            if len(run) < n:
                break
            add(" ".join(t.text for t in run), min(t.confidence for t in run))
    return [Candidate(text, conf) for text, conf in best.items()]


def similarity(
    candidate: str, alias: str, short_alias_len: int = 5, embedded_penalty: float = 0.95
) -> float:
    """Similarity in [0, 1] between a normalized OCR string and a normalized alias."""
    c_ns, a_ns = candidate.replace(" ", ""), alias.replace(" ", "")
    if not c_ns or not a_ns:
        return 0.0
    if len(a_ns) < short_alias_len:
        # Short aliases: exact match only (spaces ignored), or as a whole word in the candidate.
        return 1.0 if c_ns == a_ns or alias in candidate.split() else 0.0
    score = max(fuzz.ratio(candidate, alias), fuzz.ratio(c_ns, a_ns)) / 100.0
    if len(c_ns) > len(a_ns):
        # The alias may sit inside a longer run-together word ("cocacolazero").
        score = max(score, embedded_penalty * fuzz.partial_ratio(a_ns, c_ns) / 100.0)
    return min(score, 1.0)


class LexiconMatcher:
    """Turns OCR tokens into ranked brand scores using the brands.yaml lexicon."""

    def __init__(
        self,
        catalog: BrandCatalog,
        min_score: float = 0.80,
        short_alias_len: int = 5,
        embedded_penalty: float = 0.95,
        max_ngram: int = 3,
        fix_digits: bool = True,
    ):
        if not 0.0 < min_score <= 1.0:
            raise ValueError("min_score must be in (0, 1]")
        self.lexicon = catalog.lexicon()  # normalized alias -> brand
        self.min_score = min_score
        self.short_alias_len = short_alias_len
        self.embedded_penalty = embedded_penalty
        self.max_ngram = max_ngram
        self.fix_digits = fix_digits

    @classmethod
    def from_config(cls, catalog: BrandCatalog, match_cfg: dict) -> LexiconMatcher:
        return cls(catalog, **match_cfg)

    def match(self, tokens: list[OcrToken]) -> TextResult:
        """Score every brand. No tokens -> ``TextResult.empty()``. Tokens but no brand above
        ``min_score`` -> a result with the tokens and no brand scores (text was found, but it
        names no known brand)."""
        if not tokens:
            return TextResult.empty()
        best: dict[str, LexiconMatch] = {}  # brand -> its best match
        for cand in build_candidates(tokens, self.max_ngram, self.fix_digits):
            for alias, brand in self.lexicon.items():
                s = similarity(cand.text, alias, self.short_alias_len, self.embedded_penalty)
                if s < self.min_score:
                    continue
                cur = best.get(brand)
                # Higher score wins; on a tie, the more confidently read text wins.
                if cur is None or (s, cand.confidence) > (cur.score, cur.ocr_confidence):
                    best[brand] = LexiconMatch(
                        brand=brand,
                        alias=alias,
                        ocr_text=cand.text,
                        score=round(s, 6),
                        ocr_confidence=cand.confidence,
                    )
        matches = sorted(best.values(), key=lambda m: (-m.score, -m.ocr_confidence, m.brand))
        scores = [BrandScore(brand=m.brand, score=m.score) for m in matches]
        reliability = TextReliability(
            mean_ocr_confidence=sum(t.confidence for t in tokens) / len(tokens),
            best_match_score=scores[0].score if scores else 0.0,
            margin=_top_margin(scores),
            token_count=len(tokens),
        )
        return TextResult(
            tokens=tokens, matches=matches, brand_scores=scores, reliability=reliability
        )
