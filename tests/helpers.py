"""Helpers shared by tests."""

from __future__ import annotations

import os
import subprocess
import sys

from plastisight.config import REPO_ROOT


def run_script(script: str, *args, timeout: int = 900) -> tuple[int, str]:
    """Run ``scripts/<script>`` in a fresh Python process; return (exit code, stdout + stderr).

    Output is decoded as UTF-8 (errors replaced). Without this, Windows decodes child output with
    its legacy code page (cp1252), fails on bytes such as 0x81 from library progress bars, and
    the output comes back as None, which hides the real exit code.
    """
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / script), *map(str, args)],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        cwd=REPO_ROOT,
        env=env,
        timeout=timeout,
    )
    return res.returncode, (res.stdout or "") + (res.stderr or "")
