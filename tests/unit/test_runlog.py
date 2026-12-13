import json

import pytest

from plastisight.runlog import git_info, hardware_info, log_run, read_runs

CFG = {"seed": 42, "device": "cpu"}


def _log(path, **kw):
    args = dict(
        kind="eval",
        stage="test",
        config=CFG,
        seed=42,
        dataset_version="dev-v0",
        metrics={"acc": 0.5},
        log_path=path,
    )
    args.update(kw)
    return log_run(**args)


def test_record_has_all_reproducibility_fields(tmp_log):
    rec = _log(tmp_log)
    for key in (
        "run_id",
        "timestamp",
        "kind",
        "stage",
        "seed",
        "dataset_version",
        "config",
        "config_hash",
        "metrics",
        "git",
        "hardware",
        "packages",
    ):
        assert key in rec
    assert rec["git"].keys() >= {"commit", "dirty"}
    assert rec["hardware"]["python"]


def test_log_is_append_only(tmp_log):
    first = _log(tmp_log, metrics={"acc": 0.1})
    raw_before = tmp_log.read_text()
    second = _log(tmp_log, metrics={"acc": 0.2})
    raw_after = tmp_log.read_text()
    assert raw_after.startswith(raw_before)  # earlier lines untouched
    runs = read_runs(tmp_log)
    assert [r["run_id"] for r in runs] == [first["run_id"], second["run_id"]]
    assert len(raw_after.strip().splitlines()) == 2


def test_each_line_is_valid_json(tmp_log):
    _log(tmp_log)
    _log(tmp_log)
    for line in tmp_log.read_text().splitlines():
        json.loads(line)


@pytest.mark.parametrize(
    "metrics",
    [
        {"acc": "TBD"},
        {"acc": float("nan")},
        {"acc": float("inf")},
        {"acc": True},
        {"nested": {"f1": None}},
        {"curve": [0.1, "x"]},
    ],
)
def test_non_numeric_or_invalid_metrics_rejected(tmp_log, metrics):
    with pytest.raises((TypeError, ValueError)):
        _log(tmp_log, metrics=metrics)
    assert read_runs(tmp_log) == []  # nothing written


def test_nested_numeric_metrics_allowed(tmp_log):
    rec = _log(tmp_log, metrics={"f1": {"brand_a": 0.7}, "curve": [0.1, 0.2]})
    assert rec["metrics"]["curve"] == [0.1, 0.2]


def test_kind_and_dataset_version_required(tmp_log):
    with pytest.raises(ValueError):
        _log(tmp_log, kind="tune")
    with pytest.raises(ValueError):
        _log(tmp_log, dataset_version="")


def test_read_runs_missing_file_is_empty(tmp_path):
    assert read_runs(tmp_path / "nope.jsonl") == []


def test_read_runs_reports_corrupt_line(tmp_log):
    tmp_log.write_text('{"ok": 1}\nnot json\n')
    with pytest.raises(ValueError, match="line 2"):
        read_runs(tmp_log)


def test_info_helpers_do_not_crash():
    assert isinstance(git_info(), dict)
    assert isinstance(hardware_info(), dict)
