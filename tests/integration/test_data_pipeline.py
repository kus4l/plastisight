"""End-to-end Step 3 on synthetic data: LogoDet-3K -> crops + brand split -> dev set + gallery ->
item-level splits -> validator -> leakage check. Runs the real command-line scripts."""

import subprocess
import sys

import pytest

from plastisight.config import CONFIG_DIR, REPO_ROOT
from plastisight.data.brands import load_brands
from plastisight.data.logodet import read_crops_csv, slugify
from plastisight.data.manifest import load_manifest
from tests.synthetic import make_logodet, make_taco

pytestmark = pytest.mark.integration


def run(script, *args):
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / script), *map(str, args)],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    return res.returncode, res.stdout + res.stderr


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("data")
    make_logodet(tmp / "LogoDet-3K", images_per_brand=20)
    return tmp


def overrides(ws):
    return [
        f"data.logodet.root={ws.as_posix()}/LogoDet-3K",
        f"data.logodet.crops_dir={ws.as_posix()}/crops",
        f"data.devset.out_dir={ws.as_posix()}/dev",
        f"data.gallery_dir={ws.as_posix()}/gallery",
        "data.devset.unknown_images=10",
    ]


def test_logodet_then_devset_then_leakage(workspace):
    code, out = run("prepare_logodet.py", *overrides(workspace))
    assert code == 0, out
    crops = read_crops_csv(workspace / "crops" / "crops.csv")
    catalog = load_brands(CONFIG_DIR / "brands.yaml")
    reserved = {slugify(n) for b in catalog.brands for n in b.logodet_names}
    # Brands in brands.yaml are never used to train the logo model.
    assert all(c.brand_split == "test" for c in crops if c.brand in reserved)
    assert {c.brand_split for c in crops} >= {"train", "test"}

    code, out = run("build_devset.py", *overrides(workspace))
    assert code == 0, out
    assert "Leakage check: passed" in out
    dev = workspace / "dev"
    rows = load_manifest(dev / "manifest_split.csv", image_root=dev)
    assert {r.source.value for r in rows} == {"dev"}
    assert sum(r.brand == "unknown" for r in rows) == 10
    assert {r.split.value for r in rows} == {"train", "val", "calib", "test"}

    # Gallery and dev query images come from different LogoDet-3K images.
    gallery = workspace / "gallery"
    with_logos = [b.name for b in catalog.brands if b.logodet_names]
    assert with_logos
    for brand in with_logos:
        refs = {p.stem.rsplit("_", 1)[0] for p in (gallery / brand).glob("*.jpg")}
        queries = {p.stem for p in (dev / "images" / brand).glob("*")}
        assert refs and queries and not refs & queries

    code, out = run("check_leakage.py", dev / "manifest_split.csv", "--image-root", dev)
    assert code == 0, out

    code, out = run(
        "validate_manifest.py",
        dev / "manifest_split.csv",
        "--image-root",
        dev,
        "--brands",
        CONFIG_DIR / "brands.yaml",
    )
    assert code == 0, out


def test_make_splits_refuses_to_resplit(workspace):
    dev = workspace / "dev"
    code, out = run("make_splits.py", dev / "manifest_split.csv", workspace / "again.csv")
    assert code == 1 and "already has splits" in out
    code, out = run("make_splits.py", dev / "manifest.csv", workspace / "fresh.csv", "seed=7")
    assert code == 0, out
    assert "Leakage check: passed" in out


def test_prepare_taco_convert_only(tmp_path):
    make_taco(tmp_path / "repo")
    code, out = run(
        "prepare_taco.py",
        "--skip-download",
        "--preview",
        "2",
        f"data.taco.repo_dir={tmp_path.as_posix()}/repo",
        f"data.taco.out_dir={tmp_path.as_posix()}/yolo",
    )
    assert code == 0, out
    assert "images_train" in out
    assert (tmp_path / "yolo" / "taco.yaml").is_file()
