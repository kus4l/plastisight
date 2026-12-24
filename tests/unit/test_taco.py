import pytest
from PIL import Image

from plastisight.data.taco import coco_box_to_yolo, convert_taco, draw_previews, split_ids
from tests.synthetic import make_taco


def test_coco_to_yolo_basic():
    assert coco_box_to_yolo([10, 20, 30, 40], 100, 200) == pytest.approx((0.25, 0.2, 0.3, 0.2))


def test_coco_to_yolo_clips_and_drops_tiny():
    cx, cy, w, h = coco_box_to_yolo([90, 90, 20, 20], 100, 100)
    assert (cx, w) == pytest.approx((0.95, 0.1))
    assert coco_box_to_yolo([0, 0, 0.5, 0.5], 100, 100) is None
    assert coco_box_to_yolo([200, 200, 10, 10], 100, 100) is None


def test_split_ids_deterministic_and_sized():
    a = split_ids(list(range(100)), 0.2, seed=1)
    assert a == split_ids(list(range(100)), 0.2, seed=1)
    assert a != split_ids(list(range(100)), 0.2, seed=2)
    assert sum(v == "val" for v in a.values()) == 20
    with pytest.raises(ValueError):
        split_ids([1, 2], 0.0, seed=1)


@pytest.fixture
def converted(tmp_path):
    ann, images_root = make_taco(tmp_path / "taco")
    out = tmp_path / "yolo"
    stats = convert_taco(ann, images_root, out, val_fraction=0.3, seed=0, max_side=70)
    return out, stats


def test_convert_counts(converted):
    out, stats = converted
    assert stats["missing_image"] == 1
    assert stats["orientation_mismatch"] == 1
    assert stats["orientation_exif"] == 8  # rotated one + normal ones (rotation is a no-op)
    assert stats["box_too_small"] == 1
    assert stats["images_train"] + stats["images_val"] == 8
    assert stats["images_val"] >= 1
    assert stats["downscaled"] == 2  # 80-px images with max_side=70


def test_exif_rotated_image_saved_upright(converted):
    out, _ = converted
    img = next(out.glob("images/*/batch_1_000001.jpg"))
    with Image.open(img) as im:
        w, h = im.size
        assert h > w  # portrait, matching the annotation
        assert 0x0112 not in im.getexif()  # EXIF orientation removed


def test_labels_single_class_and_normalized(converted):
    out, _ = converted
    label_files = list(out.glob("labels/*/*.txt"))
    assert len(label_files) == 8
    for f in label_files:
        for line in f.read_text().splitlines():
            parts = line.split()
            assert parts[0] == "0"
            assert all(0.0 <= float(v) <= 1.0 for v in parts[1:])
    first = next(out.glob("labels/*/batch_1_000000.txt")).read_text().splitlines()
    assert len(first) == 2  # tiny box dropped, clipped box kept


def test_every_image_has_a_label_and_yaml(converted):
    out, _ = converted
    for split in ("train", "val"):
        imgs = {p.stem for p in (out / "images" / split).glob("*.jpg")}
        labels = {p.stem for p in (out / "labels" / split).glob("*.txt")}
        assert imgs == labels
    text = (out / "taco.yaml").read_text()
    assert "0: item" in text and "train: images/train" in text


def test_previews(converted):
    out, _ = converted
    assert len(draw_previews(out, n=2)) >= 1
