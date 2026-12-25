"""Tiny end-to-end detector run on CPU: train 1 epoch on a synthetic dataset with the real
script, check the logged run, then load the weights through the detector interface.
Skipped when Ultralytics/PyTorch are not installed. Uses a model built from scratch
(yolo11n.yaml), so nothing is downloaded."""

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from plastisight.config import load_config  # noqa: E402
from plastisight.contracts import Detection  # noqa: E402
from plastisight.detector import build_detector  # noqa: E402
from plastisight.runlog import read_runs  # noqa: E402
from tests.helpers import run_script  # noqa: E402
from tests.synthetic import make_yolo_dataset  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def run(script, *args):
    return run_script(script, *args)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("det")
    data = make_yolo_dataset(tmp / "ds")
    common = [
        f"detector.train.data={data.as_posix()}",
        "detector.imgsz=64",
        "detector.train.imgsz=64",
        f"paths.models_dir={(tmp / 'models').as_posix()}",
        f"paths.runs_dir={(tmp / 'runs').as_posix()}",
        f"paths.experiment_log={(tmp / 'log.jsonl').as_posix()}",
        "num_workers=0",
    ]
    code, out = run(
        "train_detector.py",
        "--notes",
        "pytest smoke",
        *common,
        "detector.train.model=yolo11n.yaml",
        "detector.train.epochs=1",
        "detector.train.batch=4",
        "detector.train.plots=false",
        "detector.train.amp=false",
    )
    assert code == 0, out[-3000:]
    return tmp, common


def test_run_is_logged_with_reproducibility_fields(trained):
    tmp, _ = trained
    runs = read_runs(tmp / "log.jsonl")
    assert len(runs) == 1
    r = runs[0]
    assert r["kind"] == "train" and r["stage"] == "detector"
    assert r["dataset_version"].startswith("taco-")
    assert set(r["metrics"]) >= {"map50", "map50_95", "precision", "recall"}
    assert "ultralytics" in r["packages"] and r["git"]["commit"]
    assert (tmp / "models" / "detector" / "best.pt").is_file()


def test_eval_script_logs_eval_run(trained):
    tmp, common = trained
    code, out = run(
        "eval_detector.py",
        *common,
        f"detector.weights={(tmp / 'models/detector/best.pt').as_posix()}",
    )
    assert code == 0, out[-3000:]
    kinds = [r["kind"] for r in read_runs(tmp / "log.jsonl")]
    assert kinds == ["train", "eval"]


def test_yolo_detector_through_interface(trained):
    tmp, _ = trained
    cfg = load_config(
        "detector.yaml",
        overrides=[
            f"detector.weights={(tmp / 'models/detector/best.pt').as_posix()}",
            "detector.imgsz=64",
            "device=cpu",
        ],
    )
    det = build_detector(cfg)
    image = np.random.default_rng(1).integers(0, 255, (96, 128, 3), dtype=np.uint8)
    dets = det.detect(image)
    assert dets and all(isinstance(d, Detection) for d in dets)
    assert all(d.crop is not None and d.crop.shape[2] == 3 for d in dets)


def test_detect_samples_script(trained, tmp_path):
    tmp, _ = trained
    code, out = run(
        "detect_samples.py",
        str(tmp / "ds" / "images" / "val"),
        f"detector.weights={(tmp / 'models/detector/best.pt').as_posix()}",
        "detector.imgsz=64",
        f"paths.runs_dir={tmp_path.as_posix()}",
    )
    assert code == 0, out[-3000:]
    assert "Latency per image" in out
    assert len(list((tmp_path / "detect_samples").glob("*.jpg"))) >= 4


def test_diagnose_script_logs_and_writes_summary(trained):
    tmp, common = trained
    code, out = run(
        "diagnose_detector.py",
        *common,
        f"detector.weights={(tmp / 'models/detector/best.pt').as_posix()}",
    )
    assert code == 0, out[-3000:]
    assert "main-item hit rate" in out
    assert (tmp / "runs" / "detector_diagnosis" / "summary.json").is_file()
    assert read_runs(tmp / "log.jsonl")[-1]["stage"] == "detector_diagnosis"
