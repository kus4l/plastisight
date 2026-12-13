"""Load YAML configs.

All settings live in YAML files under ``configs/`` (reproducibility rule 4). A run loads
``configs/base.yaml`` first, then any stage-specific files, then optional command-line
overrides such as ``seed=7`` or ``detector.imgsz=960``. Later sources win.

We use plain YAML + a small merge function instead of a framework like Hydra, because it is
easy to read and explain, and our needs are simple.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

# Repository root = two levels above src/plastisight/
REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"


def deep_merge(base: dict, override: dict) -> dict:
    """Return a new dict where ``override`` is merged into ``base``.

    Nested dicts are merged key by key; any other value in ``override`` replaces the base value.
    Neither input is modified.
    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_yaml(path: str | Path) -> dict:
    """Read one YAML file. An empty file gives an empty dict."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Top level of {path} must be a mapping (key: value), got {type(data)}")
    return data


def parse_override(text: str) -> dict:
    """Turn ``"a.b.c=value"`` into ``{"a": {"b": {"c": value}}}``.

    The value is parsed as YAML, so ``seed=7`` gives an int, ``flag=true`` a bool and
    ``name=abc`` a string.
    """
    if "=" not in text:
        raise ValueError(f"Override must look like key=value, got: {text!r}")
    dotted_key, raw_value = text.split("=", 1)
    keys = [k for k in dotted_key.strip().split(".") if k]
    if not keys:
        raise ValueError(f"Override has an empty key: {text!r}")
    value: Any = yaml.safe_load(raw_value) if raw_value.strip() != "" else ""
    for key in reversed(keys):
        value = {key: value}
    return value


def load_config(
    *files: str | Path,
    overrides: list[str] | None = None,
    base: str | Path | None = None,
) -> dict:
    """Load ``base.yaml``, then each file in ``files``, then the overrides.

    Relative file names are looked up in ``configs/``.
    """
    base_path = Path(base) if base is not None else CONFIG_DIR / "base.yaml"
    config = load_yaml(base_path)
    for f in files:
        p = Path(f)
        if not p.is_absolute() and not p.exists():
            p = CONFIG_DIR / p
        config = deep_merge(config, load_yaml(p))
    for text in overrides or []:
        config = deep_merge(config, parse_override(text))
    return config


def config_hash(config: dict) -> str:
    """Short, stable fingerprint of a config (same settings -> same hash).

    Keys are sorted before hashing so the order in the YAML file does not matter.
    """
    canonical = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def resolve_path(config: dict, key: str) -> Path:
    """Return ``config["paths"][key]`` as an absolute path (relative to the repo root)."""
    p = Path(config["paths"][key])
    return p if p.is_absolute() else REPO_ROOT / p
