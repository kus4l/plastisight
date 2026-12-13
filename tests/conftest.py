"""Shared pytest fixtures."""

import pytest


@pytest.fixture
def tmp_log(tmp_path):
    """A throwaway experiment log so tests never touch runs/experiments.jsonl."""
    return tmp_path / "experiments.jsonl"
