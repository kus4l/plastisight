"""Detector interface shared by every localization backend.

Every detector takes an RGB image and returns ``list[Detection]`` (see ``contracts.py``), sorted
by confidence, best first. If nothing usable is found, it returns ONE detection covering the
whole image with ``is_fallback=True``, so the text and logo streams always get something to read.

Backends:
- ``YoloDetector``  (yolo.py): the fine-tuned single-class YOLO model.
- ``WholeImageDetector``: no localization at all, for the ablation "what if we skip the detector?".
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from plastisight.contracts import Detection
from plastisight.imageio import to_rgb_array


def crop_box(
    image: np.ndarray, box: tuple[float, float, float, float], pad_fraction: float = 0.0
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Cut ``box`` (x1, y1, x2, y2) out of ``image``, enlarged by ``pad_fraction`` of its size on
    each side and clipped to the image. Returns the crop and the box actually used."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad_fraction, (y2 - y1) * pad_fraction
    ix1, iy1 = int(max(0, np.floor(x1 - px))), int(max(0, np.floor(y1 - py)))
    ix2, iy2 = int(min(w, np.ceil(x2 + px))), int(min(h, np.ceil(y2 + py)))
    ix2, iy2 = max(ix2, ix1 + 1), max(iy2, iy1 + 1)
    return image[iy1:iy2, ix1:ix2].copy(), (float(ix1), float(iy1), float(ix2), float(iy2))


def whole_image_detection(image: np.ndarray) -> Detection:
    """The fallback: the full image as one 'detection'. Confidence 0 means 'the detector found
    nothing', which later stages can use as a reliability signal."""
    h, w = image.shape[:2]
    return Detection(
        box=(0.0, 0.0, float(w), float(h)), confidence=0.0, crop=image.copy(), is_fallback=True
    )


def postprocess(
    image: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    max_detections: int = 5,
    min_box_fraction: float = 0.002,
    pad_fraction: float = 0.05,
) -> list[Detection]:
    """Turn raw boxes and scores into ``Detection`` objects.

    Drops boxes smaller than ``min_box_fraction`` of the image area (usually specks of litter in
    the background), keeps the ``max_detections`` most confident, adds padding, crops, and falls
    back to the whole image when nothing is left.
    """
    h, w = image.shape[:2]
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    order = np.argsort(-scores, kind="stable")
    detections = []
    for i in order:
        x1, y1, x2, y2 = boxes[i]
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(float(w), x2), min(float(h), y2)
        if x2 <= x1 or y2 <= y1:
            continue
        if (x2 - x1) * (y2 - y1) < min_box_fraction * w * h:
            continue
        crop, used = crop_box(image, (x1, y1, x2, y2), pad_fraction)
        conf = float(np.clip(scores[i], 0.0, 1.0))
        detections.append(Detection(box=used, confidence=conf, crop=crop))
        if len(detections) >= max_detections:
            break
    return detections or [whole_image_detection(image)]


class Detector(ABC):
    """Stable interface: swap backends through the config without touching other stages."""

    name: str = "detector"

    @abstractmethod
    def _raw_detect(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (boxes as N x 4 xyxy pixels, scores as N) for an RGB uint8 image."""

    def __init__(
        self, max_detections: int = 5, min_box_fraction: float = 0.002, pad_fraction: float = 0.05
    ):
        self.max_detections = max_detections
        self.min_box_fraction = min_box_fraction
        self.pad_fraction = pad_fraction

    def detect(self, image) -> list[Detection]:
        image = to_rgb_array(image)
        boxes, scores = self._raw_detect(image)
        return postprocess(
            image, boxes, scores, self.max_detections, self.min_box_fraction, self.pad_fraction
        )


class WholeImageDetector(Detector):
    """Ablation backend: never localizes, always passes the whole image on."""

    name = "whole_image"

    def _raw_detect(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros((0, 4)), np.zeros(0)
