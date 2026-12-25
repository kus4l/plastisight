"""Regions of an item crop to compare with the logo gallery (decision D041).

The gallery holds tight logo crops, but the detector gives the whole item (a bottle, a wrapper),
on which the logo may cover a small part. So the crop is looked at whole and through a grid of
overlapping square windows at a few sizes. Each window is embedded and each brand keeps its best
match over all windows. A dedicated logo detector could replace this later.
"""

from __future__ import annotations

import numpy as np


def _starts(length: int, win: int, stride: int) -> list[int]:
    if win >= length:
        return [0]
    starts = list(range(0, length - win + 1, max(1, stride)))
    if starts[-1] != length - win:
        starts.append(length - win)  # cover the far edge too
    return starts


def window_boxes(
    height: int,
    width: int,
    scales: list[float] | tuple[float, ...] = (0.75, 0.5),
    overlap: float = 0.5,
    max_windows: int = 24,
    include_whole: bool = True,
) -> list[tuple[int, int, int, int]]:
    """(x1, y1, x2, y2) boxes: the whole crop first, then square windows whose side is
    ``scale`` x the crop's shorter side, on a grid with the given overlap. When there are more
    than ``max_windows``, an evenly spread subset is kept (always the same for the same size)."""
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    boxes: list[tuple[int, int, int, int]] = []
    if include_whole:
        boxes.append((0, 0, width, height))
    windows: list[tuple[int, int, int, int]] = []
    short = min(height, width)
    for s in scales:
        win = max(1, int(round(s * short)))
        stride = max(1, int(round(win * (1 - overlap))))
        for y in _starts(height, win, stride):
            for x in _starts(width, win, stride):
                b = (x, y, min(width, x + win), min(height, y + win))
                if b not in windows and b not in boxes:
                    windows.append(b)
    if len(windows) > max_windows:
        keep = np.linspace(0, len(windows) - 1, max_windows).round().astype(int)
        windows = [windows[i] for i in sorted(set(keep.tolist()))]
    return boxes + windows


def propose(image: np.ndarray, proposals_cfg: dict) -> tuple[list[np.ndarray], list[tuple]]:
    """Crops (and their boxes) to embed for one item crop, from ``logo.proposals``."""
    h, w = image.shape[:2]
    if proposals_cfg.get("mode", "windows") == "whole":
        boxes = [(0, 0, w, h)]
    else:
        boxes = window_boxes(
            h, w,
            scales=proposals_cfg.get("scales", (0.75, 0.5)),
            overlap=proposals_cfg.get("overlap", 0.5),
            max_windows=proposals_cfg.get("max_windows", 24),
        )  # fmt: skip
    return [image[y1:y2, x1:x2] for x1, y1, x2, y2 in boxes], boxes
