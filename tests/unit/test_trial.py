"""Unit tests for the new-photo trial helpers."""

from __future__ import annotations

import csv

import pytest

from plastisight.contracts import UNKNOWN
from plastisight.data.brands import BrandCatalog, BrandEntry
from plastisight.data.logodet import LogoCrop
from plastisight.eval.trial import name_key, summarize_mode, training_overlap, write_template


def test_write_template_lists_photos_and_refuses_to_overwrite(tmp_path):
    (tmp_path / "img").mkdir()
    for n in ("b.jpg", "a.PNG", "notes.txt"):
        (tmp_path / "img" / n).write_bytes(b"x")
    out = tmp_path / "manifest.csv"
    assert write_template(tmp_path, out) == 2
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert [r["image_path"] for r in rows] == ["img/a.PNG", "img/b.jpg"]
    assert rows[0]["item_id"] == "a" and rows[0]["brand"] == "" and rows[0]["source"] == "field"
    with pytest.raises(FileExistsError):
        write_template(tmp_path, out)


def rec(label, text, logo):
    return {"label": label, "text_scores": text, "logo_scores": logo}


def test_summarize_mode_counts():
    records = [
        rec("pepsi", {"pepsi": 1.0}, {"pepsi": 0.6}),
        rec("pepsi", {}, {"coca_cola": 0.5}),
        rec("munchee", {"munchee": 0.9}, {"pepsi": 0.3}),  # no reference logos
        rec(UNKNOWN, {}, {"pepsi": 0.2}),
    ]
    s = summarize_mode(records, {"pepsi", "coca_cola"})
    assert s == {"photos": 4.0, "brand_photos": 3.0, "text_found_any": 2.0, "text_right": 2.0,
                 "logo_photos": 2.0, "logo_right": 1.0}  # fmt: skip


def test_name_key_ignores_spelling_and_accents():
    assert name_key("Nestlé") == name_key("nestle") == "nestle"
    assert name_key("Coca-Cola") == name_key("coca_cola")


def crop(name, split):
    return LogoCrop(crop_id=f"{name}0", brand=name.lower(), brand_name=name, category="Food",
                    source_image="x.jpg", x1=0, y1=0, x2=1, y2=1, crop_path=f"{name}/0.jpg",
                    brand_split=split)  # fmt: skip


def test_training_overlap_flags_brands_the_logo_model_has_seen():
    catalog = BrandCatalog(brands=[
        BrandEntry(name="nestle", display_name="Nestlé", aliases=["nestle"]),
        BrandEntry(name="munchee", display_name="Munchee", aliases=["munchee"]),
        BrandEntry(name="maliban", display_name="Maliban", aliases=["maliban"]),
    ])  # fmt: skip
    crops = [crop("Nestle", "test"), crop("Munchee", "train"), crop("Other", "val")]
    warnings = training_overlap(catalog, crops)
    assert len(warnings) == 1 and warnings[0].startswith("munchee") and "train" in warnings[0]
