"""A common brand-score vector for both streams, and fixed-weight fusion (baselines B1-B3).

Both streams name brands with a score in roughly [0, 1]: the text stream a fuzzy-match similarity,
the logo stream a cosine similarity. ``score_vector`` puts each on the same list of classes, the
brands in brands.yaml plus ``unknown``:

- a brand the stream did not score (no text match, no reference logo) gets 0;
- scores are clipped to [0, 1] (a negative cosine means "unlike", the same as 0 here);
- ``unknown`` has no score of its own. Its logit is a constant ``unknown_score`` chosen on val:
  when no brand scores above it, ``unknown`` wins.

``FixedWeightFusion`` then computes, per brand,  fused = w * text + (1 - w) * logo,  appends the
unknown logit and applies a softmax with temperature T. w = 1 is OCR only (B1), w = 0 is logo only
(B2), and one w chosen on val for every image is B3. Step 8 replaces the fixed w with a per-image
weight predicted from each stream's reliability signals (ablation A3 compares the two). See D050.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from plastisight.contracts import UNKNOWN, FusedResult


def class_list(brand_names: list[str]) -> list[str]:
    """Brands in catalogue order, then ``unknown`` last."""
    names = [b for b in brand_names if b != UNKNOWN]
    return names + [UNKNOWN]


def score_vector(brand_scores, classes: list[str]) -> np.ndarray:
    """Brand scores (BrandScore list or {brand: score}) as an array over ``classes``.
    The ``unknown`` slot is left at 0; brands outside ``classes`` are ignored."""
    items = brand_scores.items() if isinstance(brand_scores, dict) else (
        (s.brand, s.score) for s in brand_scores
    )  # fmt: skip
    index = {c: i for i, c in enumerate(classes)}
    v = np.zeros(len(classes))
    for brand, score in items:
        i = index.get(brand)
        if i is not None and brand != UNKNOWN:
            v[i] = max(v[i], min(max(float(score), 0.0), 1.0))
    return v


def softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = np.asarray(logits, dtype=float) / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


@dataclass(frozen=True)
class FixedWeightFusion:
    """fused = w*text + (1-w)*logo; unknown logit = ``unknown_score``; softmax at temperature."""

    text_weight: float
    unknown_score: float
    temperature: float

    def __post_init__(self):
        if not 0.0 <= self.text_weight <= 1.0:
            raise ValueError("text_weight must be in [0, 1]")
        if self.temperature <= 0:
            raise ValueError("temperature must be > 0")

    def logits(self, text: np.ndarray, logo: np.ndarray) -> np.ndarray:
        """Works on one image (shape [C]) or many (shape [N, C]); the last class is unknown."""
        fused = self.text_weight * np.asarray(text) + (1.0 - self.text_weight) * np.asarray(logo)
        fused = np.array(fused, dtype=float)
        fused[..., -1] = self.unknown_score
        return fused

    def probs(self, text: np.ndarray, logo: np.ndarray) -> np.ndarray:
        return softmax(self.logits(text, logo), self.temperature)

    def fuse(self, text_scores, logo_scores, classes: list[str]) -> FusedResult:
        """Fuse one image's stream outputs (BrandScore lists or dicts) into a FusedResult."""
        t, lg = score_vector(text_scores, classes), score_vector(logo_scores, classes)
        p = self.probs(t, lg)
        p = p / p.sum()
        return FusedResult(
            probs={c: float(v) for c, v in zip(classes, p, strict=True)},
            text_weight=self.text_weight,
            text_scores={c: float(v) for c, v in zip(classes[:-1], t[:-1], strict=True) if v > 0},
            logo_scores={c: float(v) for c, v in zip(classes[:-1], lg[:-1], strict=True) if v > 0},
        )
