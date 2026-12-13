"""Leakage checks and the rule for which partition may be used for what (data rule 5).

Every later step that needs labelled data asks for it through ``rows_for(rows, purpose)``:

    purpose      partitions   used for
    ---------    ----------   -------------------------------------------------------------
    fit          train        fitting learned parts on our data (e.g. the fusion weight model)
    tune         val          choosing settings: fusion temperature, B3 weight, B4 threshold
    calibrate    calib        the conformal threshold, nothing else
    evaluate     test         final reported results only

The four partitions never overlap, so the test partition cannot be used for training, tuning,
fusion fitting, threshold selection or calibration, and fusion data never overlaps calibration
data. ``check_leakage`` verifies the manifest itself: no item, photo or identical image file
appears in more than one partition.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path

from plastisight.contracts import ManifestRow, Split

PURPOSES: dict[str, frozenset[Split]] = {
    "fit": frozenset({Split.TRAIN}),
    "tune": frozenset({Split.VAL}),
    "calibrate": frozenset({Split.CALIB}),
    "evaluate": frozenset({Split.TEST}),
}


class LeakageError(RuntimeError):
    pass


def check_purposes(purposes: dict[str, frozenset[Split]] = PURPOSES) -> list[str]:
    """The partitions used by different purposes must not overlap."""
    issues = []
    names = sorted(purposes)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            shared = purposes[a] & purposes[b]
            if shared:
                issues.append(f"purposes {a!r} and {b!r} share {sorted(s.value for s in shared)}")
    return issues


def rows_for(rows: list[ManifestRow], purpose: str) -> list[ManifestRow]:
    """The only allowed way for pipeline code to select labelled rows."""
    if purpose not in PURPOSES:
        raise ValueError(f"unknown purpose {purpose!r}; use one of {sorted(PURPOSES)}")
    allowed = PURPOSES[purpose]
    return [r for r in rows if r.split in allowed]


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_leakage(rows: list[ManifestRow], image_root: str | Path | None = None) -> list[str]:
    """Return a list of leakage problems (empty list = no leakage found).

    Checks: an item in more than one partition; the same image_id or image_path in more than one
    partition; and, if ``image_root`` is given, byte-identical image files in different partitions
    (catches the same photo copied under two names).
    """
    issues = check_purposes()
    assigned = [r for r in rows if r.split != Split.UNASSIGNED]

    for key, label in (("item_id", "item"), ("image_id", "image_id"), ("image_path", "image file")):
        where: dict[str, set[str]] = defaultdict(set)
        for r in assigned:
            where[getattr(r, key)].add(r.split.value)
        for value, splits in sorted(where.items()):
            if len(splits) > 1:
                issues.append(f"{label} {value!r} appears in {sorted(splits)}")

    if image_root is not None:
        root = Path(image_root)
        by_hash: dict[str, set[str]] = defaultdict(set)
        names: dict[str, list[str]] = defaultdict(list)
        for r in assigned:
            p = root / r.image_path
            if p.is_file():
                digest = _file_hash(p)
                by_hash[digest].add(r.split.value)
                names[digest].append(r.image_path)
        for digest, splits in by_hash.items():
            if len(splits) > 1:
                issues.append(
                    f"identical image content in {sorted(splits)}: {sorted(names[digest])}"
                )
    return issues


def assert_no_leakage(rows: list[ManifestRow], image_root: str | Path | None = None) -> None:
    issues = check_leakage(rows, image_root)
    if issues:
        raise LeakageError("Data leakage found:\n  - " + "\n  - ".join(issues))
