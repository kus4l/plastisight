import pytest

from plastisight.contracts import ManifestRow, Split
from plastisight.data.leakage import check_leakage
from plastisight.data.splits import allocate, assign_splits, check_fractions, split_summary

FR = {"train": 0.4, "val": 0.15, "calib": 0.2, "test": 0.25}


def make_rows(n_items=200, photos=3, brands=("a", "b", "c", "d"), damages=(0, 1, 2, 3)):
    rows = []
    for i in range(n_items):
        for k in range(photos):
            rows.append(
                ManifestRow(
                    item_id=f"it{i}",
                    image_id=f"it{i}_{k}",
                    image_path=f"x/{i}_{k}.jpg",
                    brand=brands[i % len(brands)],
                    damage_level=damages[(i // 4) % len(damages)],
                    source="field",
                )
            )
    return rows


@pytest.mark.parametrize("n", [0, 1, 3, 7, 10, 101])
def test_allocate_sums_to_n(n):
    counts = allocate(n, check_fractions(FR))
    assert sum(counts.values()) == n


def test_allocate_follows_fractions():
    counts = allocate(100, check_fractions(FR))
    assert [counts[s] for s in (Split.TRAIN, Split.VAL, Split.CALIB, Split.TEST)] == [
        40,
        15,
        20,
        25,
    ]


@pytest.mark.parametrize(
    "bad",
    [
        {"train": 0.5, "test": 0.4},
        {"train": 1.2, "test": -0.2},
        {"unassigned": 1.0},
        {"train": 0.5, "holdout": 0.5},
    ],
)
def test_bad_fractions(bad):
    with pytest.raises(ValueError):
        check_fractions(bad)


def test_item_level_and_no_leakage():
    out = assign_splits(make_rows(), FR, seed=1)
    per_item = {}
    for r in out:
        per_item.setdefault(r.item_id, set()).add(r.split)
    assert all(len(s) == 1 for s in per_item.values())
    assert all(r.split != Split.UNASSIGNED for r in out)
    assert check_leakage(out) == []


def test_deterministic_and_seed_dependent():
    rows = make_rows()
    a = [r.split for r in assign_splits(rows, FR, seed=1)]
    assert a == [r.split for r in assign_splits(rows, FR, seed=1)]
    assert a != [r.split for r in assign_splits(rows, FR, seed=2)]


def test_input_rows_not_modified():
    rows = make_rows(n_items=8)
    assign_splits(rows, FR, seed=0)
    assert all(r.split == Split.UNASSIGNED for r in rows)


def test_proportions_and_stratification():
    out = assign_splits(make_rows(n_items=400), FR, seed=0)
    summary = split_summary(out)
    items = {s: summary[s]["items"] for s in ("train", "val", "calib", "test")}
    assert items == {"train": 160, "val": 60, "calib": 80, "test": 100}
    for s in ("train", "val", "calib", "test"):
        assert set(summary[s]["brands"]) == {"a", "b", "c", "d"}  # every brand in every split
        assert set(summary[s]["damage"]) == {"intact", "light", "moderate", "severe"}


def test_tiny_dataset_falls_back_but_stays_item_level():
    rows = make_rows(n_items=5, brands=("a", "b", "c", "d", "e"))
    out = assign_splits(rows, FR, seed=0)
    assert len({r.item_id for r in out}) == 5
    assert check_leakage(out) == []
