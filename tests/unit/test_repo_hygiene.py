"""Guards for data rule 8: datasets, weights and logo images must never be committed."""

import subprocess
from pathlib import Path

import pytest

from plastisight.config import REPO_ROOT

FORBIDDEN_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".safetensors",
    ".faiss",
    ".db",
    ".sqlite",
}


def _tracked_files() -> list[str]:
    try:
        out = subprocess.run(
            ["git", "ls-files"],
            cwd=REPO_ROOT,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not inside a git checkout")
    return out.stdout.splitlines()


def test_no_images_or_weights_tracked():
    bad = [f for f in _tracked_files() if Path(f).suffix.lower() in FORBIDDEN_SUFFIXES]
    assert bad == [], f"These files must not be in git: {bad}"


@pytest.mark.parametrize(
    "path",
    [
        "data/taco/img.jpg",
        "models/yolo.pt",
        "runs/abc/plot.png",
        "gallery/brand/logo.png",
        "app.db",
    ],
)
def test_gitignore_blocks_sensitive_paths(path):
    result = subprocess.run(["git", "check-ignore", "-q", path], cwd=REPO_ROOT, capture_output=True)
    if result.returncode == 128:
        pytest.skip("not inside a git checkout")
    assert result.returncode == 0, f"{path} is not ignored by .gitignore"


def test_experiment_log_is_not_ignored():
    result = subprocess.run(
        ["git", "check-ignore", "-q", "runs/experiments.jsonl"], cwd=REPO_ROOT, capture_output=True
    )
    if result.returncode == 128:
        pytest.skip("not inside a git checkout")
    assert result.returncode == 1, "runs/experiments.jsonl must be committed"


def test_torch_constraints_match_the_setup_instructions():
    # The constraints file (D032) must pin the same torch / torchvision as docs/setup.md installs,
    # or pip would refuse every install on the PC.
    pins = {}
    for line in (
        (REPO_ROOT / "constraints" / "torch-cu121.txt").read_text(encoding="utf-8").splitlines()
    ):
        line = line.split("#")[0].strip()
        if line:
            name, version = line.split("==")
            pins[name] = version
    assert set(pins) == {"torch", "torchvision"}
    setup = (REPO_ROOT / "docs" / "setup.md").read_text(encoding="utf-8")
    assert f"torch=={pins['torch']} torchvision=={pins['torchvision']}" in setup
