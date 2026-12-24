import numpy as np
import pytest

A = pytest.importorskip("albumentations")

from plastisight.config import load_config  # noqa: E402
from plastisight.detector.augment import GlareHighlight, build_augmentations  # noqa: E402

CFG = load_config("detector.yaml")["detector"]["augment"]
IMG = np.random.default_rng(0).integers(0, 255, (120, 160, 3), dtype=np.uint8)

EXPECTED = {
    "RandomBrightnessContrast",
    "MotionBlur",
    "Defocus",
    "GaussNoise",
    "ImageCompression",
    "GlareHighlight",
    "CoarseDropout",
}


def test_all_degradations_built_from_config():
    assert {type(t).__name__ for t in build_augmentations(CFG)} == EXPECTED


def test_disabled_or_zero_probability():
    assert build_augmentations({**CFG, "enabled": False}) == []
    assert build_augmentations(None) == []
    names = {
        type(t).__name__ for t in build_augmentations({**CFG, "glare": {**CFG["glare"], "p": 0}})
    }
    assert "GlareHighlight" not in names


def test_output_shape_and_dtype_unchanged():
    compose = A.Compose(build_augmentations(CFG), seed=0)
    for _ in range(10):
        out = compose(image=IMG)["image"]
        assert out.shape == IMG.shape and out.dtype == np.uint8


def test_same_seed_same_result():
    a = A.Compose(build_augmentations(CFG), seed=5)(image=IMG)["image"]
    b = A.Compose(build_augmentations(CFG), seed=5)(image=IMG)["image"]
    assert np.array_equal(a, b)


def test_glare_brightens_part_of_image():
    dark = np.full((100, 100, 3), 40, np.uint8)
    out = A.Compose([GlareHighlight(intensity_range=(0.9, 0.9), p=1.0)], seed=1)(image=dark)[
        "image"
    ]
    assert out.max() > 200  # a bright highlight appeared
    assert np.median(out) < 120  # but most of the image is unchanged


def test_transforms_survive_serialization():
    # Ultralytics stores the augmentations in its checkpoints with A.to_dict / A.from_dict.
    for t in build_augmentations(CFG):
        back = A.from_dict(A.to_dict(t))
        assert type(back).__name__ == type(t).__name__


def test_boxes_kept_through_compose():
    compose = A.Compose(
        build_augmentations(CFG),
        bbox_params=A.BboxParams(format="yolo", label_fields=["cls"]),
        seed=2,
    )
    out = compose(image=IMG, bboxes=[[0.5, 0.5, 0.5, 0.5]], cls=[0])
    assert len(out["bboxes"]) <= 1
    if out["bboxes"]:
        assert np.allclose(out["bboxes"][0], [0.5, 0.5, 0.5, 0.5], atol=0.02)
