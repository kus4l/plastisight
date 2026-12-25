"""YOLO backend (Ultralytics), fine-tuned on TACO with one class, ``item``.

Ultralytics resizes each image so its longer side equals ``imgsz`` and pads the rest
("letterbox"), so the aspect ratio is kept. Boxes are returned in the original image's pixels.
The model is loaded once, when the detector is created.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from plastisight.detector.base import Detector


def ultralytics_device(device: str) -> str:
    """Our device names -> Ultralytics' ("cuda" -> "0")."""
    return "0" if device == "cuda" else device


class YoloDetector(Detector):
    name = "yolo"

    def __init__(
        self,
        weights: str | Path,
        imgsz: int = 1024,
        conf: float = 0.25,
        iou: float = 0.5,
        device: str = "cpu",
        **kwargs,
    ):
        super().__init__(**kwargs)
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(
                f"Detector weights not found: {weights}. Train first with "
                "scripts/train_detector.py, or set detector.weights in configs/detector.yaml."
            )
        from ultralytics import YOLO  # imported here so light modules don't need ultralytics

        self.model = YOLO(str(weights))
        self.imgsz, self.conf, self.iou = imgsz, conf, iou
        self.device = ultralytics_device(device)

    def _raw_detect(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Ultralytics expects OpenCV channel order (BGR) for numpy input.
        bgr = np.ascontiguousarray(image[:, :, ::-1])
        result = self.model.predict(
            bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            max_det=max(self.max_detections * 4, 20),
            verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return np.zeros((0, 4)), np.zeros(0)
        return boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()


def evaluate_yolo(
    model,
    data: str | Path,
    imgsz: int,
    device: str,
    workers: int,
    project: str | Path,
    batch: int = 4,
    plots: bool = True,
) -> dict:
    """Run Ultralytics validation on the dataset's ``val`` split and return plain numbers:
    mAP@0.5, mAP@0.5:0.95, mean precision and mean recall. Plots go to ``project/val``."""
    m = model.val(
        data=str(data),
        split="val",
        imgsz=imgsz,
        device=device,
        workers=workers,
        batch=batch,
        plots=plots,
        project=str(project),
        name="val",
        exist_ok=True,
        verbose=False,
    )
    return {
        "map50": float(m.box.map50),
        "map50_95": float(m.box.map),
        "precision": float(m.box.mp),
        "recall": float(m.box.mr),
    }
