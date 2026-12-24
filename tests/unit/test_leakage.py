"""Automated leakage test (data rule 5)."""

from pathlib import Path

import pytest

from plastisight.config import REPO_ROOT
from plastisight.contracts import ManifestRow, Split
from plastisight.data.leakage import (
    PURPOSES,
    LeakageError,
    assert_no_leakage,
    check_leakage,
    check_purposes,
    rows_for,
)
from plastisight.data.manifest import load_manifest


def r(item, image, split, path=None):
    return ManifestRow(
        item_id=item,
        image_id=image,
        image_path=path or f"{image}.jpg",
        brand="a",
        source="dev",
        split=split,
    )


CLEAN = [
    r("i1", "m1", "train"),
    r("i1", "m2", "train"),
    r("i2", "m3", "val"),
    r("i3", "m4", "calib"),
    r("i4", "m5", "test"),
]


def test_purposes_never_overlap():
    assert check_purposes() == []


def test_test_partition_only_for_final_evaluation():
    for purpose, splits in PURPOSES.items():
        assert (Split.TEST in splits) == (purpose == "evaluate")


def test_calibration_separate_from_fusion_fitting():
    fusion = PURPOSES["fit"] | PURPOSES["tune"]
    assert not fusion & PURPOSES["calibrate"]


def test_overlapping_purposes_detected():
    bad = {"fit": frozenset({Split.TRAIN}), "calibrate": frozenset({Split.TRAIN})}
    assert check_purposes(bad)


def test_rows_for():
    assert [x.image_id for x in rows_for(CLEAN, "fit")] == ["m1", "m2"]
    assert [x.image_id for x in rows_for(CLEAN, "calibrate")] == ["m4"]
    assert [x.image_id for x in rows_for(CLEAN, "evaluate")] == ["m5"]
    with pytest.raises(ValueError):
        rows_for(CLEAN, "train_on_test")


def test_clean_manifest_passes():
    assert check_leakage(CLEAN) == []
    assert_no_leakage(CLEAN)


def test_item_in_two_partitions_detected():
    rows = [*CLEAN, r("i1", "m9", "test")]
    issues = check_leakage(rows)
    assert any("item 'i1'" in i for i in issues)
    with pytest.raises(LeakageError):
        assert_no_leakage(rows)


def test_same_file_path_in_two_partitions_detected():
    rows = [r("i1", "m1", "train", "x.jpg"), r("i2", "m2", "test", "x.jpg")]
    assert any("image file" in i for i in check_leakage(rows))


def test_identical_content_under_different_names_detected(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"same photo")
    (tmp_path / "b.jpg").write_bytes(b"same photo")
    (tmp_path / "c.jpg").write_bytes(b"other photo")
    rows = [
        r("i1", "m1", "train", "a.jpg"),
        r("i2", "m2", "test", "b.jpg"),
        r("i3", "m3", "calib", "c.jpg"),
    ]
    issues = check_leakage(rows, image_root=tmp_path)
    assert len(issues) == 1 and "identical image content" in issues[0]
    assert check_leakage(rows) == []  # content check only runs with image_root


def test_unassigned_rows_ignored():
    assert check_leakage([r("i1", "m1", "train"), r("i1", "m2", "unassigned")]) == []


# Real manifests on this machine are checked automatically whenever pytest runs.
LOCAL = sorted(
    {
        *(REPO_ROOT / "data").glob("**/manifest_split.csv"),
        *(REPO_ROOT / "data" / "manifests").glob("*.csv"),
    }
)


@pytest.mark.parametrize("path", LOCAL or [None], ids=lambda p: str(p) if p else "none")
def test_local_manifests_have_no_leakage(path: Path | None):
    if path is None:
        pytest.skip("no local split manifests yet (data/**/manifest_split.csv)")
    assert_no_leakage(load_manifest(path), image_root=path.parent)
