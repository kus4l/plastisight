"""Text stream, OCR engine adapters, preprocessing and the engine-comparison helpers.

The real OCR engines are replaced by small fakes here, so these tests run on any laptop in a
second. The real EasyOCR engine is exercised in tests/integration/test_text_pipeline.py.
"""

import math

import numpy as np
import pytest

from plastisight.config import CONFIG_DIR, load_config
from plastisight.contracts import Detection, ManifestRow, OcrToken, Source, Split
from plastisight.data.brands import load_brands
from plastisight.text.compare import SelectionError, evaluate, select_rows, summarize
from plastisight.text.matcher import LexiconMatcher
from plastisight.text.ocr import (
    EasyOcrEngine,
    NoOcrEngine,
    OcrEngine,
    PaddleOcrEngine,
    _points_to_box,
    build_ocr_engine,
    paddle_device,
)
from plastisight.text.preprocess import glare_fraction, reduce_glare, resize_for_ocr
from plastisight.text.stream import TextStream, build_text_stream


class FakeEngine(OcrEngine):
    name = "fake"

    def __init__(self, tokens):
        self.tokens = tokens
        self.seen_shapes = []

    def read(self, image):
        self.seen_shapes.append(image.shape)
        return list(self.tokens)


@pytest.fixture(scope="module")
def catalog():
    return load_brands(CONFIG_DIR / "brands.yaml")


@pytest.fixture
def cfg():
    return load_config("text.yaml")


def image(h=400, w=300):
    return np.full((h, w, 3), 128, np.uint8)


# ---- stream ---------------------------------------------------------------------------------


def test_stream_end_to_end_with_fake_engine(cfg, catalog):
    engine = FakeEngine([OcrToken(text="C0ca-Cola", confidence=0.8)])
    res = build_text_stream(cfg, catalog, engine=engine).run(image())
    assert res.brand_scores[0].brand == "coca_cola"
    assert res.reliability.token_count == 1


def test_no_text_gives_empty_result(cfg, catalog):
    res = build_text_stream(cfg, catalog, engine=FakeEngine([])).run(image())
    assert res.is_empty and res.tokens == []


def test_disabled_stream_never_calls_ocr(cfg, catalog):
    cfg["text"]["enabled"] = False
    engine = FakeEngine([OcrToken(text="pepsi", confidence=0.9)])
    res = build_text_stream(cfg, catalog, engine=engine).run(image())
    assert res.is_empty and engine.seen_shapes == []
    # Built from config alone, a disabled stream needs no OCR library at all.
    assert isinstance(build_text_stream(cfg, catalog).engine, NoOcrEngine)


def test_engine_none_gives_empty_result(cfg, catalog):
    cfg["text"]["engine"] = "none"
    assert build_text_stream(cfg, catalog).run(image()).is_empty


def test_low_confidence_and_punctuation_tokens_are_dropped(catalog):
    engine = FakeEngine(
        [
            OcrToken(text="pepsi", confidence=0.05),
            OcrToken(text="--", confidence=0.9),
            OcrToken(text="Nestle", confidence=0.6),
        ]
    )
    stream = TextStream(engine, LexiconMatcher(catalog), min_token_confidence=0.1)
    res = stream.run(image())
    assert [t.text for t in res.tokens] == ["Nestle"]
    assert [s.brand for s in res.brand_scores] == ["nestle"]


def test_small_crops_are_upscaled_and_boxes_mapped_back(catalog):
    engine = FakeEngine([OcrToken(text="pepsi", confidence=0.9, box=(40, 20, 200, 80))])
    stream = TextStream(engine, LexiconMatcher(catalog), min_side=320)
    res = stream.run(image(h=80, w=160))  # shorter side 80 -> scaled x4
    assert engine.seen_shapes[0][:2] == (320, 640)
    assert res.tokens[0].box == pytest.approx((10, 5, 50, 20))


def test_run_detection_uses_the_crop(cfg, catalog):
    engine = FakeEngine([OcrToken(text="Pringles", confidence=0.7)])
    stream = build_text_stream(cfg, catalog, engine=engine)
    det = Detection(box=(0, 0, 50, 60), confidence=0.9, crop=image(60, 50))
    assert stream.run_detection(det).brand_scores[0].brand == "pringles"
    with pytest.raises(ValueError, match="crop"):
        stream.run_detection(Detection(box=(0, 0, 5, 5), confidence=0.9))


def test_config_keys_match_the_code(cfg, catalog):
    t = cfg["text"]
    assert t["engine"] in {"easyocr", "paddleocr", "rapidocr", "none"}
    LexiconMatcher.from_config(catalog, t["match"])  # unknown keys would raise TypeError
    assert t["preprocess"]["glare_reduction"] is False  # opt-in only (D033)
    reduce_glare_kwargs = set(t["preprocess"]["glare"])
    assert reduce_glare_kwargs <= set(reduce_glare.__code__.co_varnames)


# ---- OCR adapters -----------------------------------------------------------------------


class FakeEasyReader:
    def readtext(self, img, decoder="greedy"):
        return [
            ([[10, 5], [60, 5], [60, 25], [10, 25]], "Coca-Cola", 0.91),
            ([[0, 0], [1, 0], [1, 1], [0, 1]], "  ", 0.5),  # blank: dropped
            ([[5, 30], [40, 30], [40, 50], [5, 50]], "zero", 1.3),  # out of range: clipped
        ]


def test_easyocr_adapter():
    eng = EasyOcrEngine(reader=FakeEasyReader())
    toks = eng.read(image())
    assert [t.text for t in toks] == ["Coca-Cola", "zero"]
    assert toks[0].box == (10, 5, 60, 25)
    assert toks[1].confidence == 1.0
    assert eng.describe()["engine"] == "easyocr"


class FakePaddle:
    def __init__(self, results):
        self.results = results
        self.seen = None

    def predict(self, img):
        self.seen = img
        return self.results


def test_paddleocr_adapter_reads_v3_results_and_passes_bgr():
    res = {
        "rec_texts": ["NESTLE", "", "pure life"],
        "rec_scores": [0.88, 0.1, 0.7],
        "rec_boxes": np.array([[1, 2, 30, 12], [0, 0, 1, 1], [3, 15, 40, 25]]),
    }
    fake = FakePaddle([res])
    img = image()
    img[..., 0] = 200  # red channel
    toks = PaddleOcrEngine(ocr=fake).read(img)
    assert [t.text for t in toks] == ["NESTLE", "pure life"]
    assert toks[0].box == (1, 2, 30, 12) and toks[0].confidence == pytest.approx(0.88)
    assert fake.seen[0, 0, 2] == 200  # red moved to the last channel: BGR


def test_paddleocr_adapter_falls_back_to_polygons_and_handles_nothing():
    res = {
        "rec_texts": ["pepsi"],
        "rec_scores": [0.6],
        "rec_polys": [[[0, 0], [9, 0], [9, 4], [0, 4]]],
    }
    toks = PaddleOcrEngine(ocr=FakePaddle([res])).read(image())
    assert toks[0].box == (0, 0, 9, 4)
    assert PaddleOcrEngine(ocr=FakePaddle([])).read(image()) == []
    assert PaddleOcrEngine(ocr=FakePaddle(None)).read(image()) == []


def test_points_to_box():
    assert _points_to_box([[3, 4], [9, 4], [9, 8], [3, 8]]) == (3, 4, 9, 8)
    assert _points_to_box([1, 2, 5, 6]) == (1, 2, 5, 6)
    assert _points_to_box([[2, 2], [2, 2]]) is None  # zero size
    assert _points_to_box([]) is None


def test_build_ocr_engine_choices():
    assert isinstance(build_ocr_engine({"engine": "none"}), NoOcrEngine)
    with pytest.raises(ValueError, match="unknown OCR engine"):
        build_ocr_engine({"engine": "tesseract"})
    assert paddle_device("cpu") == "cpu"
    assert paddle_device("mps") == "cpu"


# ---- preprocessing ----------------------------------------------------------------------


def test_resize_for_ocr():
    img = image(100, 50)
    out, s = resize_for_ocr(img, min_side=200)
    assert out.shape[:2] == (400, 200) and s == pytest.approx(4.0)
    out, s = resize_for_ocr(image(3000, 1000), min_side=320, max_side=1600)
    assert max(out.shape[:2]) == 1600 and s < 1
    out, s = resize_for_ocr(img)  # no limits: unchanged
    assert out is img and s == 1.0
    # The cap wins over the minimum for very long, thin crops.
    out, _ = resize_for_ocr(image(40, 2000), min_side=320, max_side=1600)
    assert max(out.shape[:2]) == 1600


def test_glare_reduction_removes_highlights():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    img = rng.integers(40, 160, (120, 160, 3), dtype=np.uint8)
    img[30:70, 50:110] = 255  # a white specular highlight
    before = glare_fraction(img)
    out = reduce_glare(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert before > 0.1 and glare_fraction(out) < before / 4


def test_glare_reduction_keeps_white_lettering():
    # Regression (D035): white print on a red label is as bright and colourless as glare. The first
    # version inpainted it away, so EasyOCR found no text on most Coca-Cola dev images.
    pytest.importorskip("cv2")
    from PIL import Image, ImageDraw, ImageFont

    from plastisight.text.preprocess import bright_mask, glare_mask

    for font_size, size in [(40, (300, 100)), (64, (480, 160)), (110, (640, 220))]:
        im = Image.new("RGB", size, (200, 30, 30))
        ImageDraw.Draw(im).text(
            (15, size[1] // 4), "Coca-Cola", fill=(255, 255, 255),
            font=ImageFont.load_default(size=font_size),
        )  # fmt: skip
        img = np.asarray(im).copy()
        assert bright_mask(img).mean() > 0.01  # the letters look like glare by colour ...
        assert glare_mask(img).mean() == 0.0  # ... but are too thin to be a glare blob
        assert np.array_equal(reduce_glare(img, clahe_clip=0), img)  # nothing inpainted


def test_glare_reduction_on_an_image_without_glare_keeps_shape():
    pytest.importorskip("cv2")
    img = image()
    out = reduce_glare(img, clahe_clip=0)
    assert np.array_equal(out, img)  # nothing to inpaint, contrast step off


# ---- engine comparison helpers ----------------------------------------------------------


def row(i, brand, split=Split.UNASSIGNED):
    return ManifestRow(
        item_id=f"it{i}", image_id=f"im{i}", image_path=f"images/{i}.jpg",
        brand=brand, split=split, source=Source.DEV,
    )  # fmt: skip


def test_select_rows_never_uses_test_or_calib():
    dev = [row(1, "pepsi"), row(2, "unknown")]
    assert select_rows(dev)[0] == dev
    mixed = [row(1, "pepsi", Split.VAL), row(2, "pepsi", Split.TEST), row(3, "pepsi", Split.CALIB)]
    chosen, partition = select_rows(mixed)
    assert [r.split for r in chosen] == [Split.VAL] and partition == "val"
    with pytest.raises(SelectionError):
        select_rows([row(1, "pepsi", Split.TEST), row(2, "pepsi", Split.TRAIN)])


class ScriptedStream:
    """Returns a prepared result per call, in order."""

    def __init__(self, catalog, token_lists):
        self.m = LexiconMatcher(catalog)
        self.token_lists = list(token_lists)

    def run(self, image):
        return self.m.match([OcrToken(text=t, confidence=0.8) for t in self.token_lists.pop(0)])


def test_evaluate_and_summarize(catalog):
    rows = [
        row(1, "coca_cola"),
        row(2, "pepsi"),
        row(3, "nestle"),
        row(4, "unknown"),
        row(5, "unknown"),
    ]
    tokens = [["C0ca-Cola"], ["Coca-Cola"], [], ["always"], ["pepsi"]]
    recs = evaluate(ScriptedStream(catalog, tokens), [(r, image()) for r in rows])
    m = summarize(recs, warmup=0)
    assert m["images"] == 5 and m["known_images"] == 3 and m["unknown_images"] == 2
    assert m["known_top1"] == pytest.approx(1 / 3)
    assert m["known_wrong"] == pytest.approx(1 / 3)  # pepsi image read as coca_cola
    assert m["unknown_false_brand"] == pytest.approx(1 / 2)
    assert m["no_text"] == pytest.approx(1 / 5)
    assert all(math.isfinite(v) for v in m.values())


def test_summarize_leaves_out_undefined_metrics(catalog):
    recs = evaluate(ScriptedStream(catalog, [["hello"]]), [(row(1, "unknown"), image())])
    m = summarize(recs)
    assert "known_top1" not in m and m["unknown_false_brand"] == 0.0
    assert summarize([]) == {"images": 0.0}


def test_evaluate_with_crop_function(catalog):
    def crop_fn(img):
        return img[:10, :10], True

    recs = evaluate(ScriptedStream(catalog, [["pepsi"]]), [(row(1, "pepsi"), image())], crop_fn)
    assert recs[0].used_fallback and summarize(recs)["detector_fallback"] == 1.0


def test_paddleocr_is_built_with_onednn_off(monkeypatch):
    # PaddlePaddle 3.3.x crashes in oneDNN on CPU (D036): the config default must reach PaddleOCR.
    import sys
    import types

    seen = {}

    class FakePaddleOCR:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCR=FakePaddleOCR))
    t = load_config("text.yaml")["text"]
    t["engine"] = "paddleocr"
    engine = build_ocr_engine(t, device="cpu")
    assert seen["enable_mkldnn"] is False and seen["device"] == "cpu"
    assert engine.describe()["enable_mkldnn"] is False


class FakeRapidOutput:
    def __init__(self, txts, scores, boxes):
        self.txts, self.scores, self.boxes = txts, scores, boxes


class FakeRapid:
    def __init__(self, out):
        self.out = out
        self.seen = None

    def __call__(self, img):
        self.seen = img
        return self.out


def test_rapidocr_adapter_reads_results_and_passes_bgr():
    boxes = np.array([[[2, 3], [40, 3], [40, 15], [2, 15]], [[0, 0], [5, 0], [5, 5], [0, 5]]])
    fake = FakeRapid(FakeRapidOutput(("Coca-Cola", " "), (0.97, 0.4), boxes))
    img = image()
    img[..., 0] = 210
    from plastisight.text.ocr import RapidOcrEngine

    toks = RapidOcrEngine(engine=fake).read(img)
    assert [t.text for t in toks] == ["Coca-Cola"]
    assert toks[0].box == (2, 3, 40, 15) and toks[0].confidence == pytest.approx(0.97)
    assert fake.seen[0, 0, 2] == 210  # BGR
    # No text: RapidOCR returns None fields.
    assert RapidOcrEngine(engine=FakeRapid(FakeRapidOutput(None, None, None))).read(img) == []


def test_rapidocr_config_reaches_rapidocr(monkeypatch, tmp_path):
    rapidocr = pytest.importorskip("rapidocr")
    seen = {}

    class FakeRapidOCR:
        def __init__(self, params):
            seen.update(params)

    monkeypatch.setattr(rapidocr, "RapidOCR", FakeRapidOCR, raising=False)
    t = load_config("text.yaml")["text"]
    t["engine"] = "rapidocr"
    engine = build_ocr_engine(t, models_root=tmp_path)
    assert seen["Det.model_type"].value == "small" and seen["Rec.ocr_version"].value == "PP-OCRv6"
    assert seen["Det.limit_type"] == "max" and seen["Det.limit_side_len"] == 960
    assert seen["Global.use_cls"] is True  # orientation step stays on (D039)
    assert seen["Global.text_score"] == pytest.approx(0.1)
    assert seen["Global.model_root_dir"] == str(tmp_path / "models/ocr/rapidocr")
    assert engine.describe()["model_type"] == "small"
    # Mixed sizes reach the right stage.
    t["rapidocr"]["model_type"] = "medium"
    t["rapidocr"]["det_model_type"] = "small"
    build_ocr_engine(t, models_root=tmp_path)
    assert seen["Det.model_type"].value == "small" and seen["Rec.model_type"].value == "medium"


def test_rapidocr_reports_stage_times_and_summary_uses_them(catalog):
    from plastisight.text.ocr import RapidOcrEngine

    out = FakeRapidOutput(("pepsi",), (0.9,), None)
    out.elapse_list = [0.2, None, 0.05]  # seconds: det, cls (skipped), rec
    engine = RapidOcrEngine(engine=FakeRapid(out))
    stream = TextStream(engine, LexiconMatcher(catalog))
    recs = evaluate(stream, [(row(i, "pepsi"), image()) for i in range(3)])
    assert engine.last_timings == pytest.approx({"det_ms": 200.0, "rec_ms": 50.0})
    m = summarize(recs)
    assert m["stage_det_ms_median"] == pytest.approx(200.0)
    assert m["stage_rec_ms_median"] == pytest.approx(50.0)
    assert "stage_cls_ms_median" not in m and "latency_ms_median" in m


def test_speed_grid_settings_are_valid_engine_arguments():
    import importlib.util

    from plastisight.config import REPO_ROOT
    from plastisight.text.ocr import RapidOcrEngine

    spec = importlib.util.spec_from_file_location(
        "ocr_speed_grid", REPO_ROOT / "scripts" / "ocr_speed_grid.py"
    )
    grid = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(grid)
    base = load_config("text.yaml")["text"]["rapidocr"]
    for settings in [*grid.SETTINGS.values(), *grid.EXTRA.values()]:
        assert set(settings) <= set(base)
        RapidOcrEngine(engine=object(), **settings)  # unknown keyword -> TypeError
    assert set(grid.DML_SETTINGS) <= set(grid.SETTINGS) | set(grid.EXTRA)


class OrientationEngine(OcrEngine):
    """Fake OCR that can only read the brand when the image is upright (tall side vertical and
    the marker pixel at the top-left)."""

    name = "orientation"

    def __init__(self):
        self.calls = 0

    def read(self, image):
        self.calls += 1
        upright = image[0, 0, 0] == 255
        return [OcrToken(text="Pringles" if upright else "sgnilgnirP", confidence=0.9)]


def _marked(k):
    img = image(120, 80)
    img[0, 0] = 255  # marker at the top-left of the upright image
    return np.ascontiguousarray(np.rot90(img, -k))  # turned k quarter-turns clockwise


def test_rotation_retry_finds_a_brand_on_a_turned_crop(catalog):
    engine = OrientationEngine()
    off = TextStream(engine, LexiconMatcher(catalog))
    on = TextStream(engine, LexiconMatcher(catalog), rotation_retry=True)
    for k in (1, 2, 3):
        assert off.run(_marked(k)).brand_scores == []
        res = on.run(_marked(k))
        assert res.brand_scores[0].brand == "pringles"
        assert all(t.box is None for t in res.tokens)


def test_rotation_retry_is_skipped_when_a_brand_was_found(catalog):
    engine = OrientationEngine()
    stream = TextStream(engine, LexiconMatcher(catalog), rotation_retry=True)
    assert stream.run(_marked(0)).brand_scores[0].brand == "pringles"
    assert engine.calls == 1  # no extra OCR passes
