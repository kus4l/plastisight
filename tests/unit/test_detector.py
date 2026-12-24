import numpy as np
import pytest

from plastisight.config import load_config
from plastisight.contracts import Detection
from plastisight.detector import WholeImageDetector, build_detector
from plastisight.detector.base import Detector, crop_box, postprocess, whole_image_detection

IMG = np.random.default_rng(0).integers(0, 255, (100, 200, 3), dtype=np.uint8)


def test_crop_box_with_padding_and_clipping():
    crop, used = crop_box(IMG, (10, 10, 50, 30), pad_fraction=0.5)
    assert used == (0.0, 0.0, 70.0, 40.0)
    assert crop.shape == (40, 70, 3)
    crop, used = crop_box(IMG, (190, 90, 200, 100), pad_fraction=1.0)
    assert used[2] == 200 and used[3] == 100  # clipped to the image


def test_whole_image_fallback():
    d = whole_image_detection(IMG)
    assert d.is_fallback and d.confidence == 0.0
    assert d.box == (0.0, 0.0, 200.0, 100.0) and d.crop.shape == IMG.shape


def test_postprocess_sorts_filters_and_limits():
    boxes = [[0, 0, 50, 50], [10, 10, 100, 90], [0, 0, 5, 5], [20, 20, 60, 60], [1, 1, 80, 80]]
    scores = [0.3, 0.9, 0.99, 0.6, 0.5]
    dets = postprocess(
        IMG,
        np.array(boxes),
        np.array(scores),
        max_detections=3,
        min_box_fraction=0.01,
        pad_fraction=0.0,
    )
    assert [round(d.confidence, 2) for d in dets] == [0.9, 0.6, 0.5]  # tiny 0.99 box dropped
    assert all(isinstance(d, Detection) and not d.is_fallback for d in dets)
    assert dets[0].crop.shape == (80, 90, 3)


def test_postprocess_falls_back_when_empty_or_all_filtered():
    for boxes, scores in (
        (np.zeros((0, 4)), np.zeros(0)),
        (np.array([[0, 0, 2, 2]]), [0.9]),
        (np.array([[50, 50, 40, 40]]), [0.9]),
    ):
        dets = postprocess(IMG, boxes, np.asarray(scores))
        assert len(dets) == 1 and dets[0].is_fallback


def test_postprocess_clips_boxes_outside_image():
    dets = postprocess(IMG, np.array([[-20, -5, 250, 120]]), np.array([0.8]), pad_fraction=0.0)
    assert dets[0].box == (0.0, 0.0, 200.0, 100.0)


class FakeDetector(Detector):
    def _raw_detect(self, image):
        return np.array([[10, 10, 110, 90]]), np.array([0.7])


def test_detector_accepts_gray_and_pil_input():
    from PIL import Image

    det = FakeDetector()
    assert det.detect(IMG[:, :, 0])[0].crop.ndim == 3
    assert det.detect(Image.fromarray(IMG))[0].confidence == pytest.approx(0.7)


def test_whole_image_detector_and_factory():
    cfg = load_config("detector.yaml", overrides=["detector.backend=whole_image"])
    det = build_detector(cfg)
    assert isinstance(det, WholeImageDetector)
    dets = det.detect(IMG)
    assert len(dets) == 1 and dets[0].is_fallback


def test_factory_errors():
    with pytest.raises(ValueError, match="backend"):
        build_detector(load_config("detector.yaml", overrides=["detector.backend=rcnn"]))
    cfg = load_config("detector.yaml", overrides=["detector.weights=models/none/missing.pt"])
    pytest.importorskip("ultralytics")
    with pytest.raises(FileNotFoundError, match="train_detector"):
        build_detector(cfg)


def test_config_keeps_aspect_ratio_and_sane_values():
    d = load_config("detector.yaml")["detector"]
    assert d["imgsz"] % 32 == 0 and d["train"]["imgsz"] % 32 == 0  # YOLO stride
    assert 0 < d["conf"] < 1 and 0 < d["iou"] < 1
    assert d["max_detections"] >= 1
