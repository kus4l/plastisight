import pytest

from plastisight.data.logodet import (
    brand_ids,
    check_folder,
    crop_logos,
    crop_statistics,
    find_samples,
    parse_voc,
    read_crops_csv,
    slugify,
    split_brands,
    write_crops_csv,
)
from tests.synthetic import LOGODET_BRANDS, make_logodet


@pytest.fixture(scope="module")
def logodet(tmp_path_factory):
    return make_logodet(tmp_path_factory.mktemp("logodet"), images_per_brand=5)


@pytest.mark.parametrize(
    "name,slug", [("Coca-Cola", "coca-cola"), ("Lay's", "lays"), ("Ben & Jerry", "ben_jerry")]
)
def test_slugify(name, slug):
    assert slugify(name) == slug


def test_check_folder(logodet):
    s = check_folder(logodet)
    assert s["brands"] == len(LOGODET_BRANDS)
    assert s["images"] == len(LOGODET_BRANDS) * 5
    assert s["boxes"] == len(LOGODET_BRANDS) * 6  # image 5 has an extra tiny box
    assert s["categories"] == 3


def test_check_folder_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="LogoDet-3K"):
        check_folder(tmp_path / "nope")


def test_problems_counted(tmp_path):
    root = make_logodet(tmp_path / "ld", images_per_brand=1)
    (root / "Drinks" / "Pepsi" / "1.jpg").unlink()
    (root / "stray.xml").write_text("<annotation/>")
    (root / "Food" / "Nestle" / "1.xml").write_text("<not xml")
    samples, problems = find_samples(root)
    assert problems["xml_without_image"] == 1
    assert problems["unexpected_folder_depth"] == 1
    assert check_folder(root)["bad_xml"] == 1


def test_parse_voc(logodet):
    boxes = parse_voc(logodet / "Drinks" / "Pepsi" / "5.xml")
    assert boxes[0] == ("Pepsi", 10.0, 10.0, 60.0, 50.0)
    assert len(boxes) == 2


def test_crop_logos_and_resume(tmp_path, logodet):
    crops, problems = crop_logos(logodet, tmp_path, min_side=16, pad_fraction=0.1)
    assert len(crops) == len(LOGODET_BRANDS) * 5
    assert problems["box_too_small"] == len(LOGODET_BRANDS)
    c = crops[0]
    assert (tmp_path / c.crop_path).is_file()
    assert (c.x1, c.y1, c.x2, c.y2) == (5, 6, 65, 54)  # 10% padding, clipped to image
    again, _ = crop_logos(logodet, tmp_path)
    assert [x.crop_id for x in again] == [x.crop_id for x in crops]


def test_brand_ids_disambiguate_same_name(tmp_path):
    root = make_logodet(tmp_path / "ld", images_per_brand=1)
    (root / "Food" / "Pepsi").mkdir()
    for f in (root / "Drinks" / "Pepsi").iterdir():
        (root / "Food" / "Pepsi" / f.name).write_bytes(f.read_bytes())
    samples, _ = find_samples(root)
    ids = brand_ids(samples)
    assert ids[("Food", "Pepsi")] != ids[("Drinks", "Pepsi")]
    assert ids[("Drinks", "Coca-Cola")] == "coca-cola"


def _brand_cats(n_per_cat=20):
    return {f"{c}_{i}": c for c in ("a", "b", "c") for i in range(n_per_cat)}


def test_split_brands_deterministic_complete_and_stratified():
    bc = _brand_cats()
    s1 = split_brands(bc, 0.1, 0.2, seed=3)
    assert s1 == split_brands(bc, 0.1, 0.2, seed=3)
    assert s1 != split_brands(bc, 0.1, 0.2, seed=4)
    assert set(s1) == set(bc)
    for cat in ("a", "b", "c"):
        in_cat = [s1[b] for b in bc if bc[b] == cat]
        assert in_cat.count("test") == 4 and in_cat.count("val") == 2


def test_reserved_brands_always_test():
    bc = _brand_cats()
    reserved = {"a_0", "a_1", "b_5"}
    s = split_brands(bc, 0.1, 0.2, seed=0, reserved_test=reserved)
    assert all(s[b] == "test" for b in reserved)
    assert sum(1 for b in bc if bc[b] == "a" and s[b] == "test") == 4  # reserved count toward share


@pytest.mark.parametrize("val,test", [(-0.1, 0.1), (0.5, 0.5)])
def test_split_brands_bad_fractions(val, test):
    with pytest.raises(ValueError):
        split_brands({"x": "a"}, val, test, seed=0)


def test_csv_round_trip_and_stats(tmp_path, logodet):
    crops, _ = crop_logos(logodet, tmp_path)
    split = split_brands({c.brand: c.category for c in crops}, 0.2, 0.2, seed=0)
    for c in crops:
        c.brand_split = split[c.brand]
    write_crops_csv(crops, tmp_path / "crops.csv")
    assert read_crops_csv(tmp_path / "crops.csv") == crops
    stats = crop_statistics(crops)
    assert stats["brands"] == len(LOGODET_BRANDS)
    assert stats["brands_train"] + stats["brands_val"] + stats["brands_test"] == stats["brands"]


def test_nested_unzip_folder_is_accepted(tmp_path):
    # Common unzip result on Windows: data/LogoDet-3K/LogoDet-3K/<Category>/...
    make_logodet(tmp_path / "LogoDet-3K" / "LogoDet-3K", images_per_brand=1)
    s = check_folder(tmp_path / "LogoDet-3K")
    assert s["images"] == len(LOGODET_BRANDS)
    assert s["root"].endswith("LogoDet-3K")
    crops, _ = crop_logos(tmp_path / "LogoDet-3K", tmp_path / "out")
    assert crops and not crops[0].source_image.startswith("LogoDet-3K/")


def test_uppercase_image_extension_found(tmp_path):
    root = make_logodet(tmp_path / "ld", images_per_brand=1)
    img = root / "Drinks" / "Pepsi" / "1.jpg"
    img.rename(img.with_name("1.JPG"))
    samples, problems = find_samples(root)
    assert problems["xml_without_image"] == 0
    assert any(s.image_path.name == "1.JPG" for s in samples)


def test_empty_folder_gives_hint(tmp_path):
    (tmp_path / "ld" / "readme_only").mkdir(parents=True)
    (tmp_path / "ld" / "notes.txt").write_text("x")
    s = check_folder(tmp_path / "ld")
    assert s["images"] == 0 and "hint" in s


def test_progress_output(tmp_path, capsys):
    root = make_logodet(tmp_path / "ld", images_per_brand=1)
    check_folder(root, verbose=True)
    out = capsys.readouterr().out
    assert "scanning annotation files" in out and "(done)" in out


def test_suggest_brand_folders():
    from plastisight.data.logodet import suggest_brand_folders

    folders = ["Pepsi Max", "PEPSICO", "Pringle", "Lay's Classic", "Sprit", "Acme"]
    assert suggest_brand_folders("pepsi", folders)[:2] == ["PEPSICO", "Pepsi Max"]
    assert "Pringle" in suggest_brand_folders("Pringles", folders)
    assert "Lay's Classic" in suggest_brand_folders("lays", folders)
    assert suggest_brand_folders("zzz", folders) == []


def test_reserved_name_report(tmp_path):
    from plastisight.data.logodet import reserved_name_report

    root = make_logodet(tmp_path / "ld", images_per_brand=1)
    (root / "Drinks" / "Pepsi").rename(root / "Drinks" / "Pepsi Cola")
    rep = reserved_name_report(root, {"pepsi": ["Pepsi"], "coca_cola": ["Coca-Cola"]})
    assert rep["coca_cola"]["found"] == ["Coca-Cola"]
    assert rep["pepsi"]["found"] == [] and "Pepsi Cola" in rep["pepsi"]["suggestions"]
