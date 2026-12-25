"""Shared data contracts: the objects every stage passes to the next.

    manifest row ──► detector ──► Detection ──┬─► text stream ──► TextResult ──┐
                                              └─► logo stream ──► LogoResult ──┴─► fusion
                                                     ──► FusedResult ──► gate ──► GateDecision

Each contract is a pydantic model, so wrong types or impossible values (a confidence of 1.7, a box
with x2 < x1, an "accept" decision with two brands) fail immediately with a clear message instead
of causing a confusing error three stages later. Because every stage only talks through these
objects, any stage can be swapped or switched off for an ablation without touching the others.
"""

from __future__ import annotations

import math
from datetime import datetime
from enum import Enum, StrEnum
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# The label used when an image shows no known brand (or the brand is not in brands.yaml).
UNKNOWN = "unknown"

# Coordinates are rounded to this many decimal places (about 110 m) for contributor privacy.
COORD_DECIMALS = 3

# Tolerance when checking that probabilities sum to 1.
PROB_TOLERANCE = 1e-4


class _Contract(BaseModel):
    """Common settings: reject unknown fields (catches typos such as ``brnad``) and re-validate
    when a field is changed after creation."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# ----------------------------------------------------------------------------------------------
# Manifest
# ----------------------------------------------------------------------------------------------


class Source(StrEnum):
    """Where an image came from."""

    TACO = "taco"
    LOGODET = "logodet"
    BRANDWASTE = "brandwaste"
    FIELD = "field"
    DEV = "dev"  # temporary development set: for testing code only, never for evaluation claims


class Split(StrEnum):
    """Item-level partitions (decision D005). ``unassigned`` = not split yet."""

    TRAIN = "train"
    VAL = "val"
    CALIB = "calib"
    TEST = "test"
    UNASSIGNED = "unassigned"


class DamageLevel(int, Enum):
    """Ordinal damage scale (decision D013). Stored as 0-3 so results can be broken down and
    sorted by severity."""

    INTACT = 0  # label and logo fully readable
    LIGHT = 1  # creased or dirty, but text and logo mostly visible
    MODERATE = 2  # torn, faded or crushed; part of the text or logo missing
    SEVERE = 3  # most of the label missing, burnt or shredded


class ManifestRow(_Contract):
    """One row of a dataset manifest = one photo.

    All photos of one physical item share an ``item_id`` and must be in the same split.
    """

    item_id: str = Field(min_length=1)
    image_id: str = Field(min_length=1)
    image_path: str = Field(
        min_length=1, description="Relative to the dataset root, '/' separators"
    )
    brand: str = Field(min_length=1, description=f"Brand name from brands.yaml, or '{UNKNOWN}'")
    parent_company: str | None = None
    packaging_type: str | None = None
    damage_level: DamageLevel | None = None
    capture_time: datetime | None = None
    lat: float | None = Field(default=None, ge=-90, le=90)
    lon: float | None = Field(default=None, ge=-180, le=180)
    site: str | None = None
    contributor_id: str | None = None
    split: Split = Split.UNASSIGNED
    annotator_id: str | None = None
    second_annotator_label: str | None = None
    source: Source

    @field_validator("item_id", "image_id", "brand", "image_path")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("must not be blank")
        return v

    @field_validator("image_path")
    @classmethod
    def _portable_path(cls, v: str) -> str:
        # Store paths with '/' so a manifest made on Windows also works on the Mac and Colab.
        v = v.replace("\\", "/")
        if v.startswith("/") or (len(v) > 1 and v[1] == ":"):
            raise ValueError("must be relative to the dataset root, not an absolute path")
        if ".." in v.split("/"):
            raise ValueError("must not contain '..'")
        return v

    @field_validator("lat", "lon")
    @classmethod
    def _reduce_precision(cls, v: float | None) -> float | None:
        # Privacy: never keep more than COORD_DECIMALS decimal places.
        if v is None:
            return None
        if math.isnan(v):
            raise ValueError("must be a number, not NaN")
        return round(v, COORD_DECIMALS)

    @model_validator(mode="after")
    def _check_row(self) -> ManifestRow:
        if (self.lat is None) != (self.lon is None):
            raise ValueError("lat and lon must both be given or both be empty")
        if self.source == Source.FIELD and self.damage_level is None:
            raise ValueError("field images must have a damage_level (0-3)")
        return self


# ----------------------------------------------------------------------------------------------
# Detector output
# ----------------------------------------------------------------------------------------------


class Detection(_Contract):
    """One localized waste item.

    ``box`` is (x1, y1, x2, y2) in pixels of the original image. ``crop`` is the cut-out image
    (H x W x 3, uint8, RGB). It is not included when the detection is saved as JSON.
    ``is_fallback`` is True when nothing was detected and the whole image is used instead.
    """

    model_config = ConfigDict(
        extra="forbid", validate_assignment=True, arbitrary_types_allowed=True
    )

    box: tuple[float, float, float, float]
    confidence: float = Field(ge=0.0, le=1.0)
    crop: Any = Field(default=None, exclude=True, repr=False)
    is_fallback: bool = False

    @field_validator("box")
    @classmethod
    def _valid_box(cls, b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = b
        if min(b) < 0:
            raise ValueError(f"box coordinates must be >= 0, got {b}")
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"box must have x2 > x1 and y2 > y1, got {b}")
        return b

    @field_validator("crop")
    @classmethod
    def _valid_crop(cls, c: Any) -> Any:
        if c is None:
            return c
        if not isinstance(c, np.ndarray) or c.ndim != 3 or c.shape[2] != 3 or c.dtype != np.uint8:
            raise ValueError("crop must be a uint8 numpy array of shape (H, W, 3)")
        if c.shape[0] == 0 or c.shape[1] == 0:
            raise ValueError("crop must not be empty")
        return c


# ----------------------------------------------------------------------------------------------
# Stream outputs
# ----------------------------------------------------------------------------------------------


class BrandScore(_Contract):
    """A brand and how strongly a stream supports it."""

    brand: str = Field(min_length=1)
    score: float


def _check_ranked(scores: list[BrandScore]) -> list[BrandScore]:
    """Brand score lists must be sorted best-first and name each brand once."""
    values = [s.score for s in scores]
    if any(math.isnan(v) for v in values):
        raise ValueError("scores must not be NaN")
    if values != sorted(values, reverse=True):
        raise ValueError("brand_scores must be sorted from highest to lowest score")
    names = [s.brand for s in scores]
    if len(names) != len(set(names)):
        raise ValueError("each brand may appear only once in brand_scores")
    return scores


def top_margin(scores: list[BrandScore]) -> float:
    """Top-1 minus top-2 score. One candidate: its own score. No candidates: 0.

    A large margin means the stream clearly prefers one brand; a small one means it is torn.
    """
    if not scores:
        return 0.0
    if len(scores) == 1:
        return scores[0].score
    return scores[0].score - scores[1].score


class OcrToken(_Contract):
    """One piece of text found by the OCR engine."""

    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    box: tuple[float, float, float, float] | None = None


class LexiconMatch(_Contract):
    """An OCR string that fuzzy-matched a brand alias from brands.yaml."""

    brand: str = Field(min_length=1)
    alias: str = Field(description="The alias in brands.yaml that matched")
    ocr_text: str = Field(description="The (normalized) OCR text that matched it")
    score: float = Field(ge=0.0, le=1.0, description="Fuzzy match score scaled to 0-1")
    ocr_confidence: float = Field(
        ge=0.0, le=1.0, description="Lowest OCR confidence of the tokens that formed ocr_text"
    )


class TextReliability(_Contract):
    """Signals that tell fusion how much to trust the text stream for this image."""

    mean_ocr_confidence: float = Field(ge=0.0, le=1.0)
    best_match_score: float = Field(ge=0.0, le=1.0)
    margin: float = Field(description="Top-1 minus top-2 brand score")
    token_count: int = Field(ge=0)


class TextResult(_Contract):
    """Output of the text stream. No text found -> ``TextResult.empty()``, not an error."""

    tokens: list[OcrToken] = []
    matches: list[LexiconMatch] = []
    brand_scores: list[BrandScore] = Field(default=[], description="Best first, scores in [0, 1]")
    reliability: TextReliability

    @field_validator("brand_scores")
    @classmethod
    def _ranked(cls, v: list[BrandScore]) -> list[BrandScore]:
        for s in v:
            if not 0.0 <= s.score <= 1.0:
                raise ValueError(f"text brand scores must be in [0, 1], got {s.score}")
        return _check_ranked(v)

    @model_validator(mode="after")
    def _consistent(self) -> TextResult:
        if self.reliability.token_count != len(self.tokens):
            raise ValueError("reliability.token_count must equal the number of tokens")
        return self

    @classmethod
    def empty(cls) -> TextResult:
        return cls(
            reliability=TextReliability(
                mean_ocr_confidence=0.0, best_match_score=0.0, margin=0.0, token_count=0
            )
        )

    @property
    def is_empty(self) -> bool:
        return not self.brand_scores


class LogoResult(_Contract):
    """Output of the logo stream: nearest reference logos from the gallery.

    ``brand_scores`` hold cosine similarities in [-1, 1], best first, one entry per brand (the
    best-matching reference logo of that brand). ``retrieved_ids`` are the gallery IDs of the
    retrieved reference logos, kept for the evidence trail.
    """

    brand_scores: list[BrandScore] = []
    margin: float = 0.0
    retrieved_ids: list[str] = []

    @field_validator("brand_scores")
    @classmethod
    def _ranked(cls, v: list[BrandScore]) -> list[BrandScore]:
        for s in v:
            if not -1.0 - 1e-6 <= s.score <= 1.0 + 1e-6:
                raise ValueError(f"cosine similarity must be in [-1, 1], got {s.score}")
        return _check_ranked(v)

    @model_validator(mode="after")
    def _margin_matches(self) -> LogoResult:
        if not math.isclose(self.margin, top_margin(self.brand_scores), abs_tol=1e-6):
            raise ValueError("margin must equal top-1 minus top-2 similarity")
        return self

    @classmethod
    def from_scores(cls, brand_scores: list[BrandScore], retrieved_ids: list[str]) -> LogoResult:
        """Build a result and compute the margin, so callers cannot get it wrong."""
        return cls(
            brand_scores=brand_scores,
            margin=top_margin(brand_scores),
            retrieved_ids=retrieved_ids,
        )

    @property
    def is_empty(self) -> bool:
        return not self.brand_scores


# ----------------------------------------------------------------------------------------------
# Fusion and gate
# ----------------------------------------------------------------------------------------------


class FusedResult(_Contract):
    """Fused brand probabilities. ``probs`` covers every candidate brand plus ``unknown``
    and sums to 1. ``text_weight`` is w in fused = w*text + (1-w)*logo."""

    probs: dict[str, float]
    text_weight: float = Field(ge=0.0, le=1.0)
    text_scores: dict[str, float] = {}
    logo_scores: dict[str, float] = {}

    @field_validator("probs")
    @classmethod
    def _valid_probs(cls, p: dict[str, float]) -> dict[str, float]:
        if UNKNOWN not in p:
            raise ValueError(f"probs must include '{UNKNOWN}'")
        if any(not (0.0 <= v <= 1.0) or math.isnan(v) for v in p.values()):
            raise ValueError("every probability must be in [0, 1]")
        total = sum(p.values())
        if abs(total - 1.0) > PROB_TOLERANCE:
            raise ValueError(f"probabilities must sum to 1, got {total:.6f}")
        return p

    @property
    def ranked(self) -> list[tuple[str, float]]:
        """(brand, probability) pairs, most likely first."""
        return sorted(self.probs.items(), key=lambda kv: kv[1], reverse=True)

    @property
    def top_brand(self) -> str:
        return self.ranked[0][0]


class GateDecision(_Contract):
    """Decision of the conformal gate.

    One brand in the prediction set -> ``accept``. Empty set or several brands -> ``defer`` to a
    human reviewer. ``message`` is the plain-language text shown on the dashboard.
    """

    prediction_set: list[str]
    decision: Literal["accept", "defer"]
    alpha: float = Field(gt=0.0, lt=1.0)
    message: str = Field(min_length=1)

    @field_validator("prediction_set")
    @classmethod
    def _unique(cls, v: list[str]) -> list[str]:
        if len(v) != len(set(v)):
            raise ValueError("prediction_set must not repeat a brand")
        return v

    @model_validator(mode="after")
    def _decision_matches_set(self) -> GateDecision:
        should_accept = len(self.prediction_set) == 1
        if should_accept and self.decision != "accept":
            raise ValueError("a single-brand prediction set must be accepted")
        if not should_accept and self.decision != "defer":
            raise ValueError("an empty or multi-brand prediction set must be deferred")
        return self

    @property
    def accepted_brand(self) -> str | None:
        return self.prediction_set[0] if self.decision == "accept" else None
