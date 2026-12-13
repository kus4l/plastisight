"""Checks that keep the code working on the native Windows training PC (decision D011)."""

import ast
from pathlib import Path

import pytest

from plastisight.config import REPO_ROOT, load_config, parse_override, resolve_path

SCRIPTS = sorted((REPO_ROOT / "scripts").glob("*.py"))


def _has_main_guard(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.If) and "__main__" in ast.unparse(node.test):
            return True
    return False


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_scripts_have_main_guard(script):
    # On Windows, data-loader worker processes re-import the script. Without this guard
    # the script would start again inside every worker.
    assert _has_main_guard(script), f"{script.name} needs: if __name__ == '__main__':"


@pytest.mark.parametrize(
    "override,expected",
    [
        ("paths.data_dir=D:/plastisight-data", "D:/plastisight-data"),
        (r"paths.data_dir=D:\plastisight-data", r"D:\plastisight-data"),
        ("paths.data_dir=C:/fyp/data=v2", "C:/fyp/data=v2"),  # '=' inside the value is kept
    ],
)
def test_windows_path_overrides_stay_strings(override, expected):
    assert parse_override(override) == {"paths": {"data_dir": expected}}


def test_num_workers_is_small_int():
    cfg = load_config()
    assert isinstance(cfg["num_workers"], int)
    assert 0 <= cfg["num_workers"] <= 8


def test_relative_paths_resolve_under_repo():
    cfg = load_config()
    assert resolve_path(cfg, "data_dir") == REPO_ROOT / "data"
