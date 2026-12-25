"""Text stream: scene-text OCR + fuzzy matching against the brand lexicon -> TextResult.

Use ``build_text_stream(config)`` with ``configs/text.yaml``. See docs/text.md.
"""

from plastisight.text.matcher import LexiconMatcher
from plastisight.text.ocr import EasyOcrEngine, NoOcrEngine, OcrEngine, PaddleOcrEngine
from plastisight.text.stream import TextStream, build_text_stream

__all__ = [
    "EasyOcrEngine",
    "LexiconMatcher",
    "NoOcrEngine",
    "OcrEngine",
    "PaddleOcrEngine",
    "TextStream",
    "build_text_stream",
]
