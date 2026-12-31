"""End-to-end test of the evaluation harness: manifest -> splits -> streams (fakes) -> baselines
-> log, results.json, figures; plus the cache, the leakage refusal and the script itself."""

from __future__ import annotations

import json

import numpy as np
import pytest

from plastisight.config import load_config
from plastisight.contracts import (
    UNKNOWN,
    BrandScore,
    LogoResult,
    ManifestRow,
    OcrToken,
    Source,
    Split,
    TextReliability,
    TextResult,
)
from plastisight.data.leakage import LeakageError
from plastisight.data.manifest import write_manifest
from plastisight.data.splits import assign_splits
from plastisight.eval.report import plot, report
from plastisight.eval.run import run_evaluation
from tests.helpers import run_script

BRANDS = ["coca_cola", "pepsi", "nestle"]


def make_rows(n_per_brand=16, n_unknown=16) -> list[ManifestRow]:
    rows = []
    labels = [b for b in BRANDS for _ in range(n_per_brand)] + [UNKNOWN] * n_unknown
    for i, lab in enumerate(labels):
        rows.append(ManifestRow(item_id=f"item{i}", image_id=f"img{i}", image_path=f"{i}.png",
                                brand=lab, source=Source.FIELD, damage_level=i % 4))  # fmt: skip
    return assign_splits(rows, {"train": 0.4, "val": 0.15, "calib": 0.2, "test": 0.25}, seed=1)


class FakeText:
    """Reads the right brand on even images; on images 3 mod 8 it reads a wrong brand."""

    calls = 0

    def run(self, row):
        FakeText.calls += 1
        i = int(row.image_id[3:])
        if row.brand == UNKNOWN or i % 2:
            return TextResult.empty()
        brand = BRANDS[(BRANDS.index(row.brand) + 1) % 3] if i % 8 == 3 else row.brand
        tok = [OcrToken(text=brand, confidence=0.9)]
        rel = TextReliability(mean_ocr_confidence=0.9, best_match_score=0.95, margin=0.95,
                              token_count=1)  # fmt: skip
        return TextResult(tokens=tok, brand_scores=[BrandScore(brand=brand, score=0.95)],
                          reliability=rel)  # fmt: skip

    def describe(self):
        return {"engine": "fake"}


class FakeLogo:
    """Right brand at 0.7 on most images, a near miss on every fifth; unknown images get a weak,
    random nearest brand."""

    calls = 0

    def run(self, row):
        FakeLogo.calls += 1
        i = int(row.image_id[3:])
        rng = np.random.default_rng(i)
        if row.brand == UNKNOWN:
            scores = sorted(((b, float(rng.uniform(0.1, 0.35))) for b in BRANDS),
                            key=lambda x: -x[1])  # fmt: skip
        else:
            other = BRANDS[(BRANDS.index(row.brand) + 1) % 3]
            if i % 5:
                scores = [(row.brand, 0.7), (other, 0.42)]
            else:  # every fifth logo is hard: another brand looks slightly closer
                scores = [(other, 0.5), (row.brand, 0.47)]
        return LogoResult.from_scores([BrandScore(brand=b, score=s) for b, s in scores], ["r1"])

    def describe(self):
        return {"model": "fake"}


def stages():
    return None, FakeText(), FakeLogo(), {"text": {"engine": "fake"}, "logo": {"model": "fake"}}


def eval_cfg(**changes):
    cfg = load_config("eval.yaml", overrides=[
        "eval.seeds=[0,1,2]", "eval.bootstrap.resamples=100", *[f"{k}={v}" for k, v in
                                                             changes.items()]])  # fmt: skip
    return cfg


def run(tmp_path, rows, cfg=None, **kw):
    return run_evaluation(
        cfg or eval_cfg(), rows, "test-manifest-abc", lambda r: r, stages, BRANDS,
        tmp_path / "eval", tmp_path / "cache", tmp_path / "log.jsonl", progress=lambda _: None,
        **kw,
    )  # fmt: skip


def test_all_baselines_end_to_end(tmp_path):
    rows = make_rows()
    out = run(tmp_path, rows)
    res = out["results"]
    assert list(res) == ["B1", "B2", "B3", "B4", "F"]
    assert out["label"] == "field_test" and "final" in out["note"]

    n_test = sum(r.split == Split.TEST for r in rows)
    n_val = sum(r.split == Split.VAL for r in rows)
    assert res["B3"]["eval_images"] == n_test and res["B3"]["tune_images"] == n_val
    assert 0.0 < res["B3"]["tuned"]["text_weight"] < 1.0  # both streams carry information
    # Defer branch: B4 accepts only part of the test images.
    assert 0.0 <= res["B4"]["overall"]["coverage"] < 1.0
    assert set(res["B1"]["by_damage"]) <= {"0", "1", "2", "3"}
    assert "top1" in res["B3"]["ci"] and len(res["B3"]["per_seed"]) == 3

    log = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert [r["extra"]["baseline"] for r in log] == ["B1", "B2", "B3", "B4", "F"]
    assert all(r["stage"] == "eval_baseline" and r["extra"]["split"] == "test" for r in log)
    assert all(r["dataset_version"] == "test-manifest-abc" for r in log)

    results = out["path"] / "results.json"
    payload = json.loads(results.read_text())
    assert payload["results"]["B4"]["run_id"] == out["run_ids"]["B4"]
    text = report(results)
    assert "B4" in text and "damage level" in text and "Settings chosen on val" in text
    figures = plot(results)
    pytest.importorskip("matplotlib")
    assert {f.name for f in figures} == {"reliability.png", "risk_coverage.png"}


def test_second_run_reuses_the_stream_cache(tmp_path):
    rows = make_rows()
    run(tmp_path, rows)
    FakeText.calls = FakeLogo.calls = 0
    out = run(tmp_path, rows, names=["B1"], label="again")
    assert FakeText.calls == 0 and FakeLogo.calls == 0
    assert list(out["results"]) == ["B1"]
    # A different stream setting gets its own cache file.
    cfg = eval_cfg(**{"eval.use_detector": "false"})
    run(tmp_path, rows, cfg=cfg, names=["B1"], label="nodet")
    assert FakeText.calls > 0
    assert len(list((tmp_path / "cache").glob("streams_*.jsonl"))) == 2


def test_val_split_is_labelled_optimistic(tmp_path):
    out = run(tmp_path, make_rows(), split="val", names=["B3"])
    assert "optimistic" in out["note"] and out["label"] == "field_val"


def test_leaky_manifest_is_refused(tmp_path):
    rows = make_rows()
    test_row = next(r for r in rows if r.split == Split.TEST)
    leak = test_row.model_copy(update={"image_id": "copy", "split": Split.VAL})
    with pytest.raises(LeakageError, match="item"):
        run(tmp_path, [*rows, leak])
    assert not (tmp_path / "log.jsonl").exists()


def test_calib_partition_is_refused(tmp_path):
    from plastisight.eval.run import EvaluationError

    with pytest.raises(EvaluationError, match="calib is reserved"):
        run(tmp_path, make_rows(), split="calib")


def test_script_runs_and_reports(tmp_path):
    """The command-line script on a real manifest, with every stage switched off (fast): all
    images then score unknown, but the whole path (manifest, leakage check, cache, log, files)
    runs."""
    from PIL import Image

    rows = make_rows(4, 4)
    for r in rows:
        Image.new("RGB", (32, 32), (int(r.image_id[3:]) * 7, 0, 0)).save(tmp_path / r.image_path)
    write_manifest(rows, tmp_path / "manifest_split.csv")
    out_dir, cache, log = tmp_path / "out", tmp_path / "cache", tmp_path / "log.jsonl"
    code, out = run_script(
        "evaluate.py", "--manifest", tmp_path / "manifest_split.csv", "--label", "smoke",
        "eval.use_detector=false", "text.enabled=false", "logo.enabled=false",
        "eval.bootstrap.resamples=20", f"eval.out_dir={out_dir}", f"eval.cache_dir={cache}",
        f"paths.experiment_log={log}",
    )  # fmt: skip
    assert code == 0, out
    assert "Logged B4 as run" in out and (out_dir / "smoke" / "results.json").is_file()
    code, again = run_script("evaluate.py", "--report", out_dir / "smoke")
    assert code == 0 and "Settings chosen on val" in again
    code, bad = run_script("evaluate.py", "--manifest", tmp_path / "missing.csv")
    assert code == 1 and "not found" in bad

    code, out = run_script(
        "fit_fusion.py", "--manifest", tmp_path / "manifest_split.csv",
        "eval.use_detector=false", "text.enabled=false", "logo.enabled=false",
        f"eval.cache_dir={cache}", f"paths.experiment_log={log}",
        f"fusion.model={tmp_path / 'fusion.json'}", "fusion.l2_grid=[0.1,1.0]",
    )  # fmt: skip
    assert code == 0, out
    assert "Chosen L2" in out and (tmp_path / "fusion.json").is_file()
    run = json.loads(log.read_text().splitlines()[-1])
    assert run["stage"] == "fusion" and run["kind"] == "train"
    from plastisight.fusion.learned import LearnedFusion

    assert LearnedFusion.load(tmp_path / "fusion.json").info["train_images"] > 0


def test_also_whole_image_keeps_the_better_of_crop_and_photo():
    """A crop that cut the logo off: with also_whole the whole photo's scores are kept too."""
    from plastisight.contracts import Detection
    from plastisight.eval.collect import stream_record

    photo = np.zeros((40, 40, 3), np.uint8)
    crop = np.ones((10, 10, 3), np.uint8)

    class Det:
        def detect(self, image):
            return [Detection(box=(0, 0, 10, 10), confidence=0.6, crop=crop)]

    class Logo:
        def run(self, image):
            score = 0.2 if image is crop else 0.7  # only the whole photo shows the logo
            return LogoResult.from_scores([BrandScore(brand="pepsi", score=score)], ["r"])

    class Text:
        def run(self, image):
            if image is crop:
                return TextResult.empty()
            rel = TextReliability(mean_ocr_confidence=0.9, best_match_score=1.0, margin=1.0,
                                  token_count=1)  # fmt: skip
            return TextResult(tokens=[OcrToken(text="pepsi", confidence=0.9)],
                              brand_scores=[BrandScore(brand="pepsi", score=1.0)],
                              reliability=rel)  # fmt: skip

    row = make_rows(1, 0)[0]
    only_crop = stream_record(row, photo, Det(), Text(), Logo())
    both = stream_record(row, photo, Det(), Text(), Logo(), also_whole=True)
    assert only_crop["logo_scores"] == {"pepsi": 0.2} and only_crop["text_scores"] == {}
    assert both["logo_scores"] == {"pepsi": 0.7} and both["text_scores"] == {"pepsi": 1.0}
    assert both["text_reliability"]["best_match_score"] == 1.0


def test_trial_script_on_new_photos(tmp_path):
    """--make-manifest, fill it in, run the trial with all three crop modes (fast stages)."""
    import csv

    from PIL import Image

    folder = tmp_path / "trial"
    (folder / "photos").mkdir(parents=True)
    for i in range(3):
        Image.new("RGB", (40, 40), (i * 50, 10, 10)).save(folder / "photos" / f"p{i}.jpg")
    code, out = run_script("trial_photos.py", "--make-manifest", folder)
    assert code == 0 and "3 photos" in out
    code, out = run_script("trial_photos.py", folder / "manifest.csv")
    assert code == 1  # brand and damage_level still empty

    path = folder / "manifest.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    for r, brand in zip(rows, ["pepsi", "coca_cola", "unknown"], strict=True):
        r["brand"], r["damage_level"] = brand, "1"
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log = tmp_path / "log.jsonl"
    code, out = run_script(
        "trial_photos.py", path, "--out-dir", tmp_path / "out", "detector.backend=whole_image",
        "text.enabled=false", "logo.enabled=false", f"eval.cache_dir={tmp_path / 'cache'}",
        f"paths.experiment_log={log}", "logo.train.crops_csv=missing.csv",
    )  # fmt: skip
    assert code == 0, out
    assert "Mode 'both'" in out and "Counts (photos, not scores)" in out
    run = json.loads(log.read_text().splitlines()[-1])
    assert run["stage"] == "field_trial" and set(run["metrics"]) == {"crop", "whole", "both"}
    assert (tmp_path / "out" / "trial_manifest.json").is_file()
