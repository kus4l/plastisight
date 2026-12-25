"""Append-only experiment log (reproducibility rule 4, honesty rule 7).

Every training or evaluation run appends ONE line of JSON to ``runs/experiments.jsonl`` with:
config, config hash, git commit (and whether there were uncommitted changes), seed, dataset
version, metrics, hardware and library versions. Any number that appears in the report must be
traceable to a line in this file.

Why JSONL instead of MLflow: one plain text file, readable in any editor, committed to git, and
nothing to install or run. MLflow could be added later as a viewer.

The file is only ever opened in append mode. Nothing in this module rewrites or deletes lines.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import platform
import subprocess
import uuid
from importlib import metadata
from pathlib import Path
from typing import Any

from plastisight.config import REPO_ROOT, config_hash

DEFAULT_LOG = REPO_ROOT / "runs" / "experiments.jsonl"

# Libraries whose versions can change results; recorded with every run.
TRACKED_PACKAGES = [
    "numpy",
    "torch",
    "torchvision",
    "ultralytics",
    "timm",
    "pytorch-metric-learning",
    "faiss-cpu",
    "easyocr",
    "paddleocr",
    "paddlepaddle",
    "rapidocr",
    "onnxruntime",
    "rapidfuzz",
    "scikit-learn",
    "albumentations",
]

REQUIRED_FIELDS = {"kind", "stage", "config", "seed", "dataset_version", "metrics"}


def git_info(repo: Path = REPO_ROOT) -> dict:
    """Current commit and whether the working tree has uncommitted changes."""

    def _run(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args],
                cwd=repo,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    commit = _run("rev-parse", "HEAD")
    status = _run("status", "--porcelain")
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def hardware_info() -> dict:
    """OS, Python, CPU and (if available) GPU name and memory."""
    info: dict[str, Any] = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "gpu": None,
    }
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu"] = {"name": props.name, "memory_gb": round(props.total_memory / 1e9, 1)}
            info["cuda"] = torch.version.cuda
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            info["gpu"] = {"name": "Apple MPS"}
    except ImportError:
        pass
    return info


def package_versions(packages: list[str] = TRACKED_PACKAGES) -> dict:
    """Installed versions of the tracked libraries (missing ones are skipped)."""
    versions = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def _check_metrics(metrics: dict) -> None:
    """Metrics must be plain numbers (or nested dicts / lists of numbers), never NaN or text.
    This stops placeholder text such as "TBD" from being logged as a result."""

    def _walk(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                _walk(v, f"{path}.{k}")
        elif isinstance(value, list):
            for i, v in enumerate(value):
                _walk(v, f"{path}[{i}]")
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"metric {path} must be a number, got {value!r}")
        elif math.isnan(value) or math.isinf(value):
            raise ValueError(f"metric {path} is {value}; log only finite values")

    _walk(metrics, "metrics")


def log_run(
    *,
    kind: str,
    stage: str,
    config: dict,
    seed: int,
    dataset_version: str,
    metrics: dict,
    notes: str = "",
    log_path: Path | str = DEFAULT_LOG,
    extra: dict | None = None,
) -> dict:
    """Append one run record and return it.

    kind:   "train" or "eval"
    stage:  "detector", "text", "logo", "fusion", "gate", "pipeline", ...
    dataset_version: an identifier for the exact data used (later: a hash of the manifest).
    """
    if kind not in {"train", "eval"}:
        raise ValueError(f"kind must be 'train' or 'eval', got {kind!r}")
    if not dataset_version:
        raise ValueError("dataset_version is required so results can be traced to data")
    _check_metrics(metrics)

    record = {
        "run_id": uuid.uuid4().hex[:12],
        "timestamp": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "kind": kind,
        "stage": stage,
        "seed": seed,
        "dataset_version": dataset_version,
        "config_hash": config_hash(config),
        "config": config,
        "metrics": metrics,
        "git": git_info(),
        "hardware": hardware_info(),
        "packages": package_versions(),
        "notes": notes,
    }
    if extra:
        record["extra"] = extra

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, default=str)
    # "a" = append only. We never open this file for writing from the start.
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    return record


def read_runs(log_path: Path | str = DEFAULT_LOG) -> list[dict]:
    """Read all run records (oldest first). A missing or empty log gives an empty list."""
    log_path = Path(log_path)
    if not log_path.is_file():
        return []
    runs = []
    with log_path.open("r", encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                runs.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{log_path} line {n} is not valid JSON: {e}") from e
    return runs
