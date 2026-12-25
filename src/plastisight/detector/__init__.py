"""Item localization: ``detect(image) -> list[Detection]``.

Use ``build_detector(config)`` to get the backend named in ``configs/detector.yaml``.
"""

from __future__ import annotations

from plastisight.config import REPO_ROOT
from plastisight.detector.base import Detector, WholeImageDetector


def build_detector(config: dict) -> Detector:
    """Create the detector chosen by ``config["detector"]["backend"]``: ``yolo`` or
    ``whole_image`` (ablation without localization)."""
    from plastisight.device import pick_device

    d = config["detector"]
    common = {
        "max_detections": d["max_detections"],
        "min_box_fraction": d["min_box_fraction"],
        "pad_fraction": d["crop_pad_fraction"],
    }
    backend = d["backend"]
    if backend == "whole_image":
        return WholeImageDetector(**common)
    if backend == "yolo":
        from plastisight.detector.yolo import YoloDetector

        weights = REPO_ROOT / d["weights"]
        return YoloDetector(
            weights,
            imgsz=d["imgsz"],
            conf=d["conf"],
            iou=d["iou"],
            device=pick_device(config.get("device", "auto")),
            **common,
        )
    raise ValueError(f"unknown detector backend {backend!r}; use 'yolo' or 'whole_image'")


__all__ = ["Detector", "WholeImageDetector", "build_detector"]
