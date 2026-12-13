import subprocess
import sys
from pathlib import Path

import pytest

from plastisight.config import REPO_ROOT
from plastisight.contracts import ManifestRow
from plastisight.data.manifest import (
    COLUMNS,
    ManifestError,
    check_dataset,
    dataset_version,
    load_manifest,
    validate_manifest,
    write_manifest,
)

FIXTURE = Path(__file__).parents[1] / "fixtures" / "manifest_valid.csv"
HEADER = ",".join(COLUMNS)


def write_csv(tmp_path, *lines, name="m.csv", header=HEADER, encoding="utf-8"):
    p = tmp_path / name
    # newline="\n": write the same bytes on every OS (Windows would otherwise turn \n into \r\n).
    p.write_text("\n".join([header, *lines]) + "\n", encoding=encoding, newline="\n")
    return p


def line(
    item="i1",
    image="m1",
    path="dev/a.jpg",
    brand="brand_a",
    split="train",
    source="dev",
    damage="",
    lat="",
    lon="",
):
    values = dict.fromkeys(COLUMNS, "")
    values.update(
        item_id=item,
        image_id=image,
        image_path=path,
        brand=brand,
        split=split,
        source=source,
        damage_level=damage,
        lat=lat,
        lon=lon,
    )
    return ",".join(values[c] for c in COLUMNS)


def test_fixture_is_valid():
    report = validate_manifest(FIXTURE)
    assert report.ok, report.summary()
    assert len(report.rows) == 4
    assert report.rows[0].lat == 6.927  # rounded on load


def test_excel_bom_accepted(tmp_path):
    p = write_csv(tmp_path, line(), encoding="utf-8-sig")
    assert validate_manifest(p).ok


def test_missing_file():
    report = validate_manifest("does/not/exist.csv")
    assert not report.ok and "not found" in report.summary()


def test_missing_and_unknown_columns(tmp_path):
    p = write_csv(tmp_path, "i1,m1", header="item_id,image_id")
    assert "missing required columns" in validate_manifest(p).summary()
    p = write_csv(tmp_path, line() + ",x", header=HEADER + ",colour")
    assert "unknown columns" in validate_manifest(p).summary()


def test_row_errors_report_line_and_field(tmp_path):
    p = write_csv(tmp_path, line(), line(image="m2", source="web"), line(image="m3", damage="9"))
    report = validate_manifest(p)
    text = report.summary()
    assert "line 3 [source]" in text
    assert "line 4 [damage_level]" in text
    assert len(report.rows) == 1


def test_too_many_cells(tmp_path):
    p = write_csv(tmp_path, line() + ",extra")
    assert "too many cells" in validate_manifest(p).summary()


def test_duplicate_image_id(tmp_path):
    p = write_csv(tmp_path, line(), line(item="i2"))
    assert "duplicate image_id" in validate_manifest(p).summary()


def test_item_split_across_partitions_is_rejected(tmp_path):
    # Data rule 5: all photos of one item must be in the same partition.
    p = write_csv(tmp_path, line(image="m1", split="train"), line(image="m2", split="test"))
    report = validate_manifest(p)
    assert not report.ok
    assert "several splits" in report.summary()


def test_item_with_two_brands_rejected(tmp_path):
    p = write_csv(tmp_path, line(image="m1"), line(image="m2", brand="brand_b"))
    assert "different brands" in validate_manifest(p).summary()


def test_known_brands_check(tmp_path):
    p = write_csv(
        tmp_path,
        line(brand="brand_a"),
        line(item="i2", image="m2", brand="unknown"),
        line(item="i3", image="m3", brand="mystery"),
    )
    report = validate_manifest(p, known_brands={"brand_a"})
    assert "'mystery' is not in brands.yaml" in report.summary()
    assert "unknown" not in report.summary().replace("'mystery'", "")


def test_image_root_check(tmp_path):
    (tmp_path / "dev").mkdir()
    (tmp_path / "dev" / "a.jpg").write_bytes(b"x")
    p = write_csv(tmp_path, line(), line(item="i2", image="m2", path="dev/missing.jpg"))
    report = validate_manifest(p, image_root=tmp_path)
    assert "image not found: dev/missing.jpg" in report.summary()
    assert "dev/a.jpg" not in report.summary()


def test_load_manifest_raises_with_report(tmp_path):
    p = write_csv(tmp_path, line(), line(item="i2"))
    with pytest.raises(ManifestError) as exc:
        load_manifest(p)
    assert not exc.value.report.ok


def test_write_then_read_round_trip(tmp_path):
    rows = load_manifest(FIXTURE)
    out = tmp_path / "copy.csv"
    write_manifest(rows, out)
    assert load_manifest(out) == rows


def test_dataset_version_changes_with_content_not_line_endings(tmp_path):
    # Write exact bytes so the test behaves the same on Windows and macOS/Linux.
    content = (HEADER + "\n" + line() + "\n").encode("utf-8")
    a = tmp_path / "m.csv"
    a.write_bytes(content)  # LF (Mac/Linux style)
    v1 = dataset_version(a)
    a.write_bytes(content.replace(b"\n", b"\r\n"))  # CRLF (Windows style)
    assert dataset_version(a) == v1
    a.write_bytes((HEADER + "\n" + line(brand="brand_b") + "\n").encode("utf-8"))
    assert dataset_version(a) != v1
    assert v1.startswith("m-")


def test_check_dataset_on_rows_directly():
    rows = [
        ManifestRow(
            item_id="i1", image_id="a", image_path="x.jpg", brand="b", source="dev", split="train"
        ),
        ManifestRow(
            item_id="i1", image_id="b", image_path="y.jpg", brand="b", source="dev", split="calib"
        ),
    ]
    issues = check_dataset(rows)
    assert len(issues) == 1 and issues[0].field == "split"


def test_cli_ok_and_fail(tmp_path):
    script = REPO_ROOT / "scripts" / "validate_manifest.py"
    ok = subprocess.run([sys.executable, str(script), str(FIXTURE)], capture_output=True, text=True)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "dataset_version" in ok.stdout and "By damage level" in ok.stdout
    bad = write_csv(tmp_path, line(), line(item="i2"))
    fail = subprocess.run([sys.executable, str(script), str(bad)], capture_output=True, text=True)
    assert fail.returncode == 1
    assert "duplicate image_id" in fail.stdout
