"""Logo stream pieces: windows, letterbox, metrics, gallery, stream (fake embedder), data rules."""

import numpy as np
import pytest

from plastisight.config import CONFIG_DIR, load_config
from plastisight.contracts import LogoResult
from plastisight.data.brands import load_brands
from plastisight.data.logodet import LogoCrop, check_reserved_held_out, reserved_brand_ids
from plastisight.logo.data import (
    LogoSplitError,
    PartialCrop,
    build_train_transform,
    check_split_for_training,
    crops_of,
    label_map,
    retrieval_split,
    subsample_brands,
)
from plastisight.logo.evaluate import summarize_logo
from plastisight.logo.metrics import auroc, retrieval_metrics
from plastisight.logo.model import letterbox
from plastisight.logo.proposals import propose, window_boxes

# ---- proposals --------------------------------------------------------------------------


def test_windows_cover_the_crop_and_start_with_the_whole():
    boxes = window_boxes(300, 200, scales=(0.5,), overlap=0.5, max_windows=100)
    assert boxes[0] == (0, 0, 200, 300)
    wins = boxes[1:]
    assert all(x2 - x1 == 100 and y2 - y1 == 100 for x1, y1, x2, y2 in wins)
    assert max(x2 for _, _, x2, _ in wins) == 200 and max(y2 for *_, y2 in wins) == 300
    assert len(set(boxes)) == len(boxes)


def test_window_cap_and_whole_mode():
    boxes = window_boxes(1000, 1000, scales=(0.75, 0.5, 0.25), max_windows=10)
    assert len(boxes) == 11  # whole + 10
    assert boxes == window_boxes(1000, 1000, scales=(0.75, 0.5, 0.25), max_windows=10)
    crops, b = propose(np.zeros((50, 80, 3), np.uint8), {"mode": "whole"})
    assert b == [(0, 0, 80, 50)] and crops[0].shape == (50, 80, 3)
    with pytest.raises(ValueError):
        window_boxes(10, 10, overlap=1.0)


def test_tiny_crop_gives_valid_windows():
    crops, boxes = propose(np.zeros((3, 2, 3), np.uint8), {"mode": "windows"})
    assert all(c.shape[0] > 0 and c.shape[1] > 0 for c in crops)


def test_letterbox_keeps_aspect():
    img = np.full((50, 200, 3), 255, np.uint8)
    out = letterbox(img, 100)
    assert out.shape == (100, 100, 3)
    assert out[0, 50, 0] == 128 and out[50, 50, 0] == 255  # grey bars above, logo in the middle


# ---- metrics ----------------------------------------------------------------------------


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_retrieval_metrics():
    g = unit([[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0], [0, 0, 1]])
    gl = ["a", "a", "b", "c"]
    q = unit([[1, 0.05, 0], [0, 0.2, 1], [0.6, 0.8, 0]])
    ql = ["a", "c", "a"]  # the last one is closer to b
    m = retrieval_metrics(q, ql, g, gl, ks=(1, 2))
    assert m["recall_at_1"] == pytest.approx(2 / 3)
    assert m["recall_at_2"] == pytest.approx(1.0)
    assert m["gallery_brands"] == 3
    assert retrieval_metrics(q[:0], [], g, gl) == {}


def test_auroc():
    assert auroc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert auroc([0.1], [0.9]) == 0.0
    assert auroc([0.5], [0.5]) == 0.5
    assert auroc([], [0.1]) is None


# ---- gallery and stream (fake embedder) ------------------------------------------------


class ColorEmbedder:
    """Embeds an image as its unit-length mean colour, so 'logos' are colours."""

    fingerprint = "fake:3"

    class model:  # noqa: N801
        out_dim = 3

    def embed(self, images):
        if not images:
            return np.zeros((0, 3), np.float32)
        v = np.stack([im.reshape(-1, 3).mean(0) + 1e-3 for im in images]).astype(np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def solid(rgb, h=40, w=40):
    return np.full((h, w, 3), rgb, np.uint8)


@pytest.fixture
def gallery_dir(tmp_path):
    from PIL import Image

    for brand, rgb in [("coca_cola", (220, 20, 20)), ("pepsi", (20, 20, 220))]:
        (tmp_path / brand).mkdir()
        Image.fromarray(solid(rgb)).save(tmp_path / brand / "ref1.png")
    return tmp_path


def test_gallery_build_save_load_and_mismatch(gallery_dir, tmp_path):
    pytest.importorskip("faiss")
    from plastisight.logo.gallery import Gallery, GalleryMismatchError, build_gallery

    catalog = load_brands(CONFIG_DIR / "brands.yaml")
    g = build_gallery(ColorEmbedder(), catalog, gallery_dir)
    assert sorted(g.brands) == ["coca_cola", "pepsi"] and g.ids[0].endswith("ref1.png")
    g.save(tmp_path / "g.faiss", tmp_path / "g.json")
    g2 = Gallery.load(tmp_path / "g.faiss", tmp_path / "g.json", fingerprint="fake:3")
    assert g2.brands == g.brands and np.allclose(g2.embeddings, g.embeddings)
    with pytest.raises(GalleryMismatchError):
        Gallery.load(tmp_path / "g.faiss", tmp_path / "g.json", fingerprint="other")
    with pytest.raises(FileNotFoundError):
        Gallery.load(tmp_path / "nope.faiss", tmp_path / "g.json")


def test_stream_finds_the_logo_inside_a_larger_item(gallery_dir):
    pytest.importorskip("faiss")
    from plastisight.logo.gallery import build_gallery
    from plastisight.logo.stream import LogoStream

    g = build_gallery(ColorEmbedder(), load_brands(CONFIG_DIR / "brands.yaml"), gallery_dir)
    item = solid((128, 128, 128), 200, 200)
    item[100:200, 100:200] = (220, 20, 20)  # a red "logo" in one corner of a grey item
    windows = LogoStream(ColorEmbedder(), g, {"mode": "windows", "scales": [0.5]})
    whole = LogoStream(ColorEmbedder(), g, {"mode": "whole"})
    rw, rh = windows.run(item), whole.run(item)
    assert isinstance(rw, LogoResult) and rw.brand_scores[0].brand == "coca_cola"
    # Looking through windows gives the right brand a much higher similarity than the whole crop.
    assert rw.brand_scores[0].score > rh.brand_scores[0].score + 0.05
    assert windows.last_best_windows["coca_cola"] != (0, 0, 200, 200)
    assert rw.margin == pytest.approx(rw.brand_scores[0].score - rw.brand_scores[1].score)


def test_disabled_or_empty_stream_gives_empty_result():
    from plastisight.logo.gallery import Gallery
    from plastisight.logo.stream import LogoStream, build_logo_stream

    cfg = load_config("logo.yaml", overrides=["logo.enabled=false"])
    assert build_logo_stream(cfg).run(solid((1, 2, 3))).is_empty
    empty = Gallery(np.zeros((0, 3), np.float32), [], [], "fake:3")
    assert LogoStream(ColorEmbedder(), empty).run(solid((1, 2, 3))).is_empty


# ---- data rules -------------------------------------------------------------------------


def crop(i, brand, split, name=None, img=None, cat="Food"):
    return LogoCrop(f"{brand}/{i}", brand, name or brand, cat, img or f"{brand}/{i}.jpg",
                    0, 0, 10, 10, f"crops/{brand}/{i}.jpg", split)  # fmt: skip


@pytest.fixture
def catalog():
    return load_brands(CONFIG_DIR / "brands.yaml")


def safe_crops():
    out = []
    for i in range(3):
        out += [crop(i, "acme", "train"), crop(i, "zeta", "val"),
                crop(i, "pepsi_jazz", "test", "pepsi jazz"),
                crop(i, "pepsi_lime", "test", "pepsi lime"),
                crop(i, "coca-cola", "test", "Coca-Cola"),
                crop(i, "food__nestle", "test", "Nestle"),
                crop(i, "drinks__nestle", "test", "Nestle", cat="Drinks")]  # fmt: skip
    return out


def test_split_check_passes_and_lists_every_reserved_folder(catalog):
    report = check_split_for_training(safe_crops(), catalog)
    folders = {f["folder"] for f in report["folders"]}
    assert folders == {"pepsi jazz", "pepsi lime", "Coca-Cola", "Nestle"}
    assert {f["brand_id"] for f in report["folders"]} >= {"food__nestle", "drinks__nestle"}


@pytest.mark.parametrize(
    "change,match",
    [
        (lambda cs: setattr(cs[2], "brand_split", "train"), "pepsi jazz"),
        (lambda cs: setattr(cs[6], "brand_split", "val"), "Nestle"),  # category-prefixed ID
        (lambda cs: setattr(cs[0], "brand_split", ""), "no brand_split"),
        (lambda cs: setattr(cs[7], "brand_split", "val"), "more than one split"),
    ],
)  # fmt: skip
def test_split_check_refuses_unsafe_splits(catalog, change, match):
    cs = safe_crops()
    change(cs)
    with pytest.raises(LogoSplitError, match=match):
        check_split_for_training(cs, catalog)


def test_split_check_refuses_when_a_reserved_brand_is_missing(catalog):
    cs = [c for c in safe_crops() if c.brand_name != "Coca-Cola"]
    with pytest.raises(LogoSplitError, match="coca_cola"):
        check_split_for_training(cs, catalog)


def test_reserved_ids_match_folder_names_not_ids():
    cs = safe_crops()
    assert reserved_brand_ids(cs, ["Nestle"]) == {"food__nestle", "drinks__nestle"}
    rep = check_reserved_held_out(cs, {"nestle": ["Nestle"]})
    assert rep["problems"] == [] and len(rep["folders"]) == 2


def test_test_crops_can_never_be_selected():
    with pytest.raises(LogoSplitError):
        crops_of(safe_crops(), "test")
    assert {c.brand_split for c in crops_of(safe_crops(), "train")} == {"train"}


def test_retrieval_split_keeps_queries_off_reference_images():
    cs = [crop(i, "acme", "val", img=f"acme/{i // 2}.jpg") for i in range(8)]  # 2 logos/image
    g, q = retrieval_split(cs, gallery_per_brand=2, queries_per_brand=10, seed=0)
    assert len(g) == 2 and q
    assert not {c.source_image for c in g} & {c.source_image for c in q}
    # A brand with too few crops is skipped.
    assert retrieval_split(cs[:2], 2, 5, 0) == ([], [])


def test_subsample_and_labels():
    cs = [crop(i, b, "train") for b in "abcdef" for i in range(2)]
    sub = subsample_brands(cs, 3, seed=1)
    assert len({c.brand for c in sub}) == 3
    assert subsample_brands(cs, 3, seed=1) == sub
    assert label_map(cs) == {b: i for i, b in enumerate("abcdef")}


def test_train_transform_runs_and_partial_crop_shrinks():
    pytest.importorskip("cv2")
    cfg = load_config("logo.yaml")["logo"]["train"]["augment"]
    t = build_train_transform(cfg)
    img = np.random.default_rng(0).integers(0, 255, (60, 120, 3), dtype=np.uint8)
    for _ in range(10):
        out = t(image=img)["image"]
        assert out.dtype == np.uint8 and out.ndim == 3 and out.shape[2] == 3
    pc = PartialCrop(keep=(0.5, 0.5), p=1.0)
    assert pc(image=img)["image"].shape[:2] == (30, 60)
    assert build_train_transform({"enabled": False}) is None


def test_summarize_logo():
    recs = [
        {"label": "pepsi", "brands": ["pepsi", "coca_cola"], "scores": [0.9, 0.5],
         "latency_ms": 5, "used_fallback": False},
        {"label": "coca_cola", "brands": ["pepsi", "coca_cola"], "scores": [0.6, 0.55],
         "latency_ms": 5, "used_fallback": False},
        {"label": "unknown", "brands": ["pepsi"], "scores": [0.4], "latency_ms": 5,
         "used_fallback": False},
        {"label": "sprite", "brands": ["pepsi"], "scores": [0.3], "latency_ms": 5,
         "used_fallback": False},  # no reference logos: not counted as known
    ]  # fmt: skip
    m = summarize_logo(recs, {"pepsi", "coca_cola"}, warmup=0)
    assert m["known_images"] == 2 and m["known_top1"] == 0.5 and m["known_top3"] == 1.0
    assert m["known_wrong"] == 0.5 and m["auroc_known_vs_unknown"] == 1.0
    assert m["top_score_unknown"] == pytest.approx(0.4)


def test_pretrained_baseline_has_no_random_projection_and_is_reproducible():
    # Regression: the baseline used an untrained random projection, built afresh in each
    # process, so gallery and query embeddings came from different networks (scores near 0).
    pytest.importorskip("timm")
    import torch.nn as nn

    from plastisight.logo.model import Embedder

    a = Embedder("resnet18", 16, 64, weights=None, pretrained=False)
    b = Embedder("resnet18", 16, 64, weights=None, pretrained=False)
    assert isinstance(a.model.head, nn.Identity) and a.model.out_dim == 512
    assert a.fingerprint == "resnet18:512:64:pretrained"
    img = np.random.default_rng(0).integers(0, 255, (50, 70, 3), dtype=np.uint8)
    ea, eb = a.embed([img]), b.embed([img])
    assert ea.shape == (1, 512) and np.allclose(ea, eb, atol=1e-5)
