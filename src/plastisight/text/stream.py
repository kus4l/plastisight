"""The text stream: crop -> resize (+ optional glare reduction) -> OCR -> lexicon match -> result.

    stream = build_text_stream(load_config("text.yaml"))
    result = stream.run(detection.crop)        # or stream.run_detection(detection)

With ``text.enabled: false`` (or ``engine: none``) every call returns ``TextResult.empty()``, which
is how the logo-only ablation switches this stream off without touching any other stage.
"""

from __future__ import annotations

import numpy as np

from plastisight.config import CONFIG_DIR, REPO_ROOT
from plastisight.contracts import Detection, OcrToken, TextResult
from plastisight.data.brands import BrandCatalog, load_brands, normalize_text
from plastisight.imageio import to_rgb_array
from plastisight.text.matcher import LexiconMatcher
from plastisight.text.ocr import NoOcrEngine, OcrEngine, build_ocr_engine
from plastisight.text.preprocess import reduce_glare, resize_for_ocr


class TextStream:
    def __init__(
        self,
        engine: OcrEngine,
        matcher: LexiconMatcher,
        enabled: bool = True,
        min_token_confidence: float = 0.0,
        min_side: int = 0,
        max_side: int = 0,
        glare_reduction: bool = False,
        glare_params: dict | None = None,
    ):
        self.engine = engine
        self.matcher = matcher
        self.enabled = enabled
        self.min_token_confidence = min_token_confidence
        self.min_side = min_side
        self.max_side = max_side
        self.glare_reduction = glare_reduction
        self.glare_params = dict(glare_params or {})

    def prepare(self, image) -> tuple[np.ndarray, float]:
        """The image exactly as the OCR engine sees it, and the resize factor used."""
        img = to_rgb_array(image)
        img, scale = resize_for_ocr(img, self.min_side, self.max_side)
        if self.glare_reduction:
            img = reduce_glare(img, **self.glare_params)
        return img, scale

    def read_tokens(self, image) -> list[OcrToken]:
        """OCR tokens with boxes in the coordinates of the input image (before resizing)."""
        img, scale = self.prepare(image)
        tokens = []
        for t in self.engine.read(img):
            if t.confidence < self.min_token_confidence or not normalize_text(t.text):
                continue  # too unsure, or only punctuation
            box = None
            if t.box is not None:
                box = tuple(v / scale for v in t.box)
            tokens.append(OcrToken(text=t.text, confidence=t.confidence, box=box))
        return tokens

    def run(self, image) -> TextResult:
        if not self.enabled or isinstance(self.engine, NoOcrEngine):
            return TextResult.empty()
        return self.matcher.match(self.read_tokens(image))

    def run_detection(self, detection: Detection) -> TextResult:
        if detection.crop is None:
            raise ValueError("detection has no crop; the detector must attach one")
        return self.run(detection.crop)

    def describe(self) -> dict:
        return {
            "enabled": self.enabled,
            **self.engine.describe(),
            "glare_reduction": self.glare_reduction,
        }


def build_text_stream(
    config: dict,
    catalog: BrandCatalog | None = None,
    engine: OcrEngine | None = None,
) -> TextStream:
    """Build the stream from a loaded config (``configs/text.yaml`` merged with base.yaml).
    ``engine`` can be passed in to reuse an already loaded OCR model (or a fake one in tests)."""
    t = config["text"]
    if catalog is None:
        catalog = load_brands(CONFIG_DIR / "brands.yaml")
    if engine is None:
        engine = (
            build_ocr_engine(t, device=config.get("device", "auto"), models_root=REPO_ROOT)
            if t.get("enabled", True)
            else NoOcrEngine()
        )
    pre = t.get("preprocess", {})
    return TextStream(
        engine=engine,
        matcher=LexiconMatcher.from_config(catalog, t.get("match", {})),
        enabled=t.get("enabled", True),
        min_token_confidence=t.get("min_token_confidence", 0.0),
        min_side=pre.get("min_side", 0),
        max_side=pre.get("max_side", 0),
        glare_reduction=pre.get("glare_reduction", False),
        glare_params=pre.get("glare", {}),
    )
