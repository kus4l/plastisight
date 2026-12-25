"""End-to-end checks for the text stream (Step 5).

- detector -> text stream -> TextResult, for a photo with a brand, one with other text, and one
  with no text at all;
- the engine-comparison script on a small labelled set, including its refusal to use test rows;
- the real EasyOCR engine on rendered text. This one is skipped until the EasyOCR weights are in
  models/ocr/easyocr (the first run of compare_ocr.py or read_text.py downloads them), so the test
  suite never downloads anything.
"""

import json

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from plastisight.config import CONFIG_DIR, REPO_ROOT, load_config
from plastisight.contracts import ManifestRow, OcrToken, Source, Split
from plastisight.data.brands import load_brands
from plastisight.data.manifest import write_manifest
from plastisight.detector.base import WholeImageDetector
from plastisight.text.ocr import OcrEngine
from plastisight.text.stream import build_text_stream
from tests.helpers import run_script

pytestmark = pytest.mark.integration

EASYOCR_DIR = REPO_ROOT / "models" / "ocr" / "easyocr"


def render(text: str, size=(420, 140)) -> np.ndarray:
    im = Image.new("RGB", size, (200, 30, 30))
    if text:
        ImageDraw.Draw(im).text(
            (20, 35), text, fill=(255, 255, 255), font=ImageFont.load_default(size=56)
        )
    return np.asarray(im)


class LookupEngine(OcrEngine):
    """Fake OCR that 'reads' the text drawn into an image, looked up by the image's mean colour."""

    name = "lookup"

    def __init__(self, table):
        self.table = table

    def read(self, image):
        key = int(image.mean())
        return [OcrToken(text=t, confidence=0.8) for t in self.table.get(key, [])]


def test_detector_then_text_stream():
    catalog = load_brands(CONFIG_DIR / "brands.yaml")
    photos = {
        "brand": np.full((200, 300, 3), 90, np.uint8),
        "other_text": np.full((200, 300, 3), 120, np.uint8),
        "blank": np.full((200, 300, 3), 150, np.uint8),
    }
    engine = LookupEngine({90: ["NESTLF", "pure", "life"], 120: ["best", "before"]})
    stream = build_text_stream(load_config("text.yaml"), catalog, engine=engine)
    detector = WholeImageDetector()

    results = {k: stream.run_detection(detector.detect(img)[0]) for k, img in photos.items()}
    assert results["brand"].brand_scores[0].brand == "nestle"
    # Text found but no brand: the gate will see no text evidence for any brand.
    assert results["other_text"].brand_scores == [] and results["other_text"].tokens
    # No text at all: the empty result, not an error.
    assert results["blank"].is_empty and results["blank"].reliability.token_count == 0
    for r in results.values():
        r.model_dump_json()  # every result serializes for the audit log


def _manifest(tmp_path, splits):
    rows = []
    for i, split in enumerate(splits):
        rel = f"images/{i}.png"
        (tmp_path / "images").mkdir(exist_ok=True)
        Image.fromarray(render("")).save(tmp_path / rel)
        brand = "pepsi" if i % 2 else "unknown"
        rows.append(
            ManifestRow(
                item_id=f"it{i}",
                image_id=f"im{i}",
                image_path=rel,
                brand=brand,
                split=split,
                source=Source.DEV,
            )  # fmt: skip
        )
    path = tmp_path / "manifest.csv"
    write_manifest(rows, path)
    return path


def test_compare_script_logs_a_run(tmp_path):
    manifest = _manifest(tmp_path, [Split.UNASSIGNED] * 4)
    log = tmp_path / "log.jsonl"
    code, out = run_script(
        "compare_ocr.py", "--engine", "none", "--manifest", manifest,
        "--out-dir", tmp_path / "out", f"paths.experiment_log={log.as_posix()}",
    )  # fmt: skip
    assert code == 0, out
    run = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
    assert run["stage"] == "text_ocr_compare" and run["kind"] == "eval"
    assert run["metrics"]["images"] == 4 and run["metrics"]["no_text"] == 1.0
    assert run["dataset_version"].startswith("manifest-")
    data = json.loads((tmp_path / "out" / "none.json").read_text(encoding="utf-8"))
    assert len(data["records"]) == 4 and data["run_id"] == run["run_id"]
    code, out = run_script("compare_ocr.py", "--summary", "--out-dir", tmp_path / "out")
    assert code == 0 and "none" in out


def test_compare_script_refuses_without_val_rows(tmp_path):
    manifest = _manifest(tmp_path, [Split.TRAIN, Split.CALIB, Split.TEST, Split.TEST])
    log = tmp_path / "log.jsonl"
    code, out = run_script(
        "compare_ocr.py", "--engine", "none", "--manifest", manifest,
        "--out-dir", tmp_path / "out", f"paths.experiment_log={log.as_posix()}",
    )  # fmt: skip
    assert code == 1 and "Refusing" in out
    assert not log.exists()


@pytest.mark.slow
def test_real_easyocr_reads_brand_text():
    pytest.importorskip("easyocr")
    if not (EASYOCR_DIR / "craft_mlt_25k.pth").exists():
        pytest.skip("EasyOCR weights not downloaded yet (run scripts/read_text.py once)")
    cfg = load_config("text.yaml", overrides=["text.engine=easyocr"])
    stream = build_text_stream(cfg)
    assert stream.run(render("Coca-Cola")).brand_scores[0].brand == "coca_cola"
    assert stream.run(render("NESTLE")).brand_scores[0].brand == "nestle"
    assert stream.run(render("")).is_empty
