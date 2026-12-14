import pytest
from pydantic import ValidationError

from plastisight.config import CONFIG_DIR
from plastisight.data.brands import BrandCatalog, load_brands, normalize_text


def entry(name="brand_a", aliases=("brand a",), **kw):
    return {"name": name, "display_name": name.title(), "aliases": list(aliases), **kw}


def test_real_brands_yaml_loads():
    cat = load_brands(CONFIG_DIR / "brands.yaml")
    assert len(cat.names) >= 1
    assert all(n == n.lower() for n in cat.names)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Nestlé", "nestle"),
        ("Coca-Cola", "coca cola"),
        ("Lay's", "lays"),
        ("Lay’s", "lays"),
        ("  MAGGI  noodles!! ", "maggi noodles"),
        ("C0ca-Cola", "c0ca cola"),
    ],
)
def test_normalize_text(raw, expected):
    assert normalize_text(raw) == expected


def test_lexicon_maps_aliases_to_brand():
    cat = BrandCatalog(
        brands=[entry("coca_cola", ["Coca-Cola", "Coke"]), entry("pepsi", ["Pepsi"])]
    )
    assert cat.lexicon() == {"coca cola": "coca_cola", "coke": "coca_cola", "pepsi": "pepsi"}
    assert cat.get("pepsi").display_name == "Pepsi"
    with pytest.raises(KeyError):
        cat.get("fanta")


@pytest.mark.parametrize("name", ["Coca Cola", "unknown", "", "_x", "café"])
def test_invalid_brand_names(name):
    with pytest.raises(ValidationError):
        BrandCatalog(brands=[entry(name)])


def test_duplicate_names_rejected():
    with pytest.raises(ValidationError, match="duplicate"):
        BrandCatalog(brands=[entry("a", ["x"]), entry("a", ["y"])])


def test_alias_shared_by_two_brands_rejected():
    # "Coke" and "coke" normalize to the same key, so OCR could not tell the brands apart.
    with pytest.raises(ValidationError, match="alias"):
        BrandCatalog(brands=[entry("a", ["Coke"]), entry("b", ["coke"])])


def test_empty_alias_rejected():
    with pytest.raises(ValidationError):
        BrandCatalog(brands=[entry("a", ["!!!"])])
    with pytest.raises(ValidationError):
        BrandCatalog(brands=[entry("a", [])])


def test_reference_logo_paths(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "1.jpg").write_bytes(b"x")
    (tmp_path / "a" / "notes.txt").write_text("x")
    cat = BrandCatalog(
        brands=[entry("a", ["a"], reference_logos=["extra/a2.png"]), entry("b", ["b"])]
    )
    paths = cat.reference_logo_paths(tmp_path)
    assert [p.name for p in paths["a"]] == ["1.jpg", "a2.png"]
    assert paths["b"] == []
