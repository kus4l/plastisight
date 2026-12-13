"""Brand catalog loaded from ``configs/brands.yaml``.

The catalog is the single source of truth for which brands exist. It provides:
- the OCR lexicon (alias -> brand) for the text stream,
- the parent company for audits,
- reference logo locations for the logo gallery,
- LogoDet-3K names used to build the temporary dev set.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from plastisight.contracts import UNKNOWN

NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_]*$")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def normalize_text(text: str) -> str:
    """Lowercase, strip accents and punctuation, collapse spaces.

    ``"Nestlé"`` -> ``"nestle"``, ``"Coca-Cola"`` -> ``"coca cola"``, ``"Lay's"`` -> ``"lays"``.
    The text stream (Step 5) applies the same normalization to OCR output before matching.
    """
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().replace("'", "").replace("’", "")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


class BrandEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    display_name: str = Field(min_length=1)
    aliases: list[str] = Field(min_length=1)
    parent_company: str | None = None
    reference_logos: list[str] = []
    logodet_names: list[str] = []

    @field_validator("name")
    @classmethod
    def _valid_name(cls, v: str) -> str:
        if not NAME_PATTERN.match(v):
            raise ValueError(f"brand name {v!r} must be lowercase letters, digits and _")
        if v == UNKNOWN:
            raise ValueError(f"'{UNKNOWN}' is reserved and cannot be a brand name")
        return v

    @field_validator("aliases")
    @classmethod
    def _valid_aliases(cls, v: list[str]) -> list[str]:
        for a in v:
            if not normalize_text(a):
                raise ValueError(f"alias {a!r} is empty after normalization")
        return v


class BrandCatalog(BaseModel):
    model_config = ConfigDict(extra="forbid")

    brands: list[BrandEntry] = Field(min_length=1)

    @model_validator(mode="after")
    def _no_conflicts(self) -> BrandCatalog:
        names = [b.name for b in self.brands]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"duplicate brand names: {dupes}")
        owner: dict[str, str] = {}
        for b in self.brands:
            for a in b.aliases:
                key = normalize_text(a)
                if key in owner and owner[key] != b.name:
                    raise ValueError(
                        f"alias {a!r} is used by both {owner[key]!r} and {b.name!r}; "
                        "an alias must point to one brand"
                    )
                owner[key] = b.name
        return self

    @property
    def names(self) -> list[str]:
        return [b.name for b in self.brands]

    def get(self, name: str) -> BrandEntry:
        for b in self.brands:
            if b.name == name:
                return b
        raise KeyError(f"brand {name!r} is not in the catalog")

    def lexicon(self) -> dict[str, str]:
        """Normalized alias -> brand name. Used by the text stream."""
        return {normalize_text(a): b.name for b in self.brands for a in b.aliases}

    def reference_logo_paths(self, gallery_dir: str | Path) -> dict[str, list[Path]]:
        """All reference logo images per brand: everything in ``gallery_dir/<name>/`` plus any
        extra paths listed in ``reference_logos``."""
        gallery_dir = Path(gallery_dir)
        result: dict[str, list[Path]] = {}
        for b in self.brands:
            folder = gallery_dir / b.name
            paths = (
                sorted(p for p in folder.glob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
                if folder.is_dir()
                else []
            )
            paths += [gallery_dir / p for p in b.reference_logos]
            result[b.name] = sorted(set(paths))
        return result


def load_brands(path: str | Path) -> BrandCatalog:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return BrandCatalog(**data)
