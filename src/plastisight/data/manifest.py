"""Read, write and validate dataset manifests.

A manifest is a CSV file with one row per photo (columns = ``ManifestRow`` fields). Any dataset,
including your own field photos later, enters the pipeline through a manifest, so new data needs
no code changes.

Validation happens at two levels:

1. **Row level:** each row must be a valid ``ManifestRow`` (types, ranges, required fields).
2. **Dataset level:** rules that need all rows at once:
   - ``image_id`` is unique;
   - each ``image_id`` belongs to exactly one item (follows from uniqueness);
   - all photos of one item have the same split (item-level splits, data rule 5);
   - all photos of one item have the same brand;
   - optionally: brands are in ``brands.yaml`` and image files exist on disk.

All problems are collected and reported together, so you can fix a manifest in one pass.
"""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from plastisight.contracts import UNKNOWN, ManifestRow

COLUMNS = list(ManifestRow.model_fields.keys())
REQUIRED_COLUMNS = [n for n, f in ManifestRow.model_fields.items() if f.is_required()]


@dataclass
class ManifestIssue:
    """One problem found in a manifest. ``line`` is the CSV line number (header = line 1)."""

    line: int | None
    field: str | None
    message: str

    def __str__(self) -> str:
        where = f"line {self.line}" if self.line is not None else "manifest"
        col = f" [{self.field}]" if self.field else ""
        return f"{where}{col}: {self.message}"


@dataclass
class ManifestReport:
    """Result of validating a manifest."""

    rows: list[ManifestRow] = field(default_factory=list)
    issues: list[ManifestIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    def summary(self) -> str:
        if self.ok:
            return f"OK: {len(self.rows)} rows, {len({r.item_id for r in self.rows})} items"
        lines = [f"{len(self.issues)} problem(s) found:"]
        lines += [f"  - {i}" for i in self.issues]
        return "\n".join(lines)


class ManifestError(ValueError):
    """Raised by ``load_manifest`` when a manifest is invalid."""

    def __init__(self, report: ManifestReport):
        super().__init__(report.summary())
        self.report = report


def _clean_cell(value: str | None) -> str | None:
    """Empty CSV cells become None (= field not given)."""
    if value is None:
        return None
    value = value.strip()
    return value or None


def read_rows(path: str | Path) -> ManifestReport:
    """Parse a manifest CSV and validate each row (row-level checks only)."""
    path = Path(path)
    report = ManifestReport()
    if not path.is_file():
        report.issues.append(ManifestIssue(None, None, f"file not found: {path}"))
        return report

    # utf-8-sig also accepts the invisible "BOM" marker Excel adds when saving CSV on Windows.
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = [h.strip() for h in (reader.fieldnames or [])]
        missing = [c for c in REQUIRED_COLUMNS if c not in header]
        unknown = [c for c in header if c not in COLUMNS]
        if missing:
            report.issues.append(ManifestIssue(1, None, f"missing required columns: {missing}"))
        if unknown:
            report.issues.append(ManifestIssue(1, None, f"unknown columns: {unknown}"))
        if missing or unknown:
            return report

        for line_no, raw in enumerate(reader, start=2):
            data = {k.strip(): _clean_cell(v) for k, v in raw.items() if k is not None}
            if None in raw:  # more cells than header columns
                report.issues.append(ManifestIssue(line_no, None, "too many cells in this row"))
                continue
            data = {k: v for k, v in data.items() if v is not None}
            try:
                report.rows.append(ManifestRow(**data))
            except ValidationError as e:
                for err in e.errors():
                    loc = ".".join(str(x) for x in err["loc"]) or None
                    report.issues.append(ManifestIssue(line_no, loc, err["msg"]))
    return report


def check_dataset(
    rows: list[ManifestRow],
    known_brands: set[str] | None = None,
    image_root: str | Path | None = None,
) -> list[ManifestIssue]:
    """Dataset-level checks that need all rows together."""
    issues: list[ManifestIssue] = []

    seen: dict[str, int] = {}
    for i, r in enumerate(rows):
        if r.image_id in seen:
            issues.append(ManifestIssue(None, "image_id", f"duplicate image_id {r.image_id!r}"))
        seen[r.image_id] = i

    splits_per_item: dict[str, set[str]] = defaultdict(set)
    brands_per_item: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        splits_per_item[r.item_id].add(r.split.value)
        brands_per_item[r.item_id].add(r.brand)
    for item, splits in sorted(splits_per_item.items()):
        if len(splits) > 1:
            issues.append(
                ManifestIssue(
                    None,
                    "split",
                    f"item {item!r} has photos in several splits {sorted(splits)}; "
                    "all photos of one item must be in the same split",
                )
            )
    for item, brands in sorted(brands_per_item.items()):
        if len(brands) > 1:
            issues.append(
                ManifestIssue(None, "brand", f"item {item!r} has different brands {sorted(brands)}")
            )

    if known_brands is not None:
        allowed = set(known_brands) | {UNKNOWN}
        for b in sorted({r.brand for r in rows} - allowed):
            issues.append(ManifestIssue(None, "brand", f"brand {b!r} is not in brands.yaml"))

    if image_root is not None:
        root = Path(image_root)
        missing = [r.image_path for r in rows if not (root / r.image_path).is_file()]
        for p in missing[:20]:
            issues.append(ManifestIssue(None, "image_path", f"image not found: {p}"))
        if len(missing) > 20:
            issues.append(
                ManifestIssue(None, "image_path", f"... and {len(missing) - 20} more missing")
            )
    return issues


def validate_manifest(
    path: str | Path,
    known_brands: set[str] | None = None,
    image_root: str | Path | None = None,
) -> ManifestReport:
    """Run row-level and dataset-level checks and return a report (never raises on bad data)."""
    report = read_rows(path)
    if report.rows and not any(i.line == 1 for i in report.issues):
        report.issues += check_dataset(report.rows, known_brands, image_root)
    return report


def load_manifest(
    path: str | Path,
    known_brands: set[str] | None = None,
    image_root: str | Path | None = None,
) -> list[ManifestRow]:
    """Load a manifest for use in the pipeline. Raises ``ManifestError`` if anything is wrong."""
    report = validate_manifest(path, known_brands, image_root)
    if not report.ok:
        raise ManifestError(report)
    return report.rows


def write_manifest(rows: list[ManifestRow], path: str | Path) -> None:
    """Write rows to CSV with a fixed column order. Empty values become empty cells."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for r in rows:
            d = r.model_dump(mode="json")
            writer.writerow({k: ("" if d[k] is None else d[k]) for k in COLUMNS})


def dataset_version(path: str | Path) -> str:
    """Fingerprint of a manifest file, used as ``dataset_version`` in the experiment log.

    Line endings are normalized first, so the same manifest gives the same version on Windows and
    on the Mac. Any change to any row gives a different version.
    """
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return f"{Path(path).stem}-{hashlib.sha256(data).hexdigest()[:12]}"
