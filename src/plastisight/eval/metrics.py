"""Evaluation metrics on predicted probabilities. Plain numpy, so every formula is visible.

Inputs everywhere: ``y`` = true class index per image (shape [N]); ``probs`` = predicted
probabilities (shape [N, C], rows sum to 1), with the same class order as ``classes``.

- top-k accuracy: the true class is among the k most probable.
- per-class F1 from the most probable class. Macro-F1 averages over the classes that occur in the
  true labels, so a brand with no images (e.g. one only in the OCR lexicon) does not count as an
  F1 of 0 (D051).
- ECE (expected calibration error): images are put into equal-width bins by their top
  probability; ECE = sum over bins of (bin share) * |accuracy - mean confidence|. 0 = calibrated.
- Brier score: mean over images of sum_c (p_c - [c is true])^2. 0 = perfect, lower is better.
- NLL: mean of -log p(true class). Used to choose settings on val (a proper scoring rule).
- risk-coverage: accept the most confident images first; risk = error rate among the accepted.
  AURC = the mean risk over all coverage levels (lower is better).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

EPS = 1e-12


def _check(y: np.ndarray, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y, probs = np.asarray(y, dtype=int), np.asarray(probs, dtype=float)
    if probs.ndim != 2 or len(y) != len(probs):
        raise ValueError("probs must be [N, C] with one label per row")
    return y, probs


def topk_accuracy(y, probs, k: int) -> float:
    y, probs = _check(y, probs)
    if not len(y):
        return float("nan")
    top = np.argsort(-probs, axis=1, kind="stable")[:, :k]
    return float(np.mean([yi in row for yi, row in zip(y, top, strict=True)]))


def per_class_f1(y, probs, classes: list[str]) -> dict[str, dict[str, float]]:
    """{class: {precision, recall, f1, support}} for every class that is true or predicted."""
    y, probs = _check(y, probs)
    pred = probs.argmax(axis=1)
    out = {}
    for c, name in enumerate(classes):
        tp = int(np.sum((pred == c) & (y == c)))
        fp = int(np.sum((pred == c) & (y != c)))
        fn = int(np.sum((pred != c) & (y == c)))
        if tp + fp + fn == 0:
            continue
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[name] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
    return out


def macro_f1(y, probs, classes: list[str]) -> float:
    per = per_class_f1(y, probs, classes)
    present = [v["f1"] for v in per.values() if v["support"] > 0]
    return float(np.mean(present)) if present else float("nan")


def reliability_bins(y, probs, bins: int = 15) -> list[dict[str, float]]:
    """Equal-width bins of top probability: count, mean confidence and accuracy per bin."""
    y, probs = _check(y, probs)
    conf, correct = probs.max(axis=1), probs.argmax(axis=1) == y
    edges = np.linspace(0.0, 1.0, bins + 1)
    # A confidence of exactly 1.0 goes in the last bin.
    which = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, bins - 1)
    out = []
    for b in range(bins):
        m = which == b
        out.append(
            {
                "lo": float(edges[b]),
                "hi": float(edges[b + 1]),
                "count": int(m.sum()),
                "confidence": float(conf[m].mean()) if m.any() else 0.0,
                "accuracy": float(correct[m].mean()) if m.any() else 0.0,
            }
        )
    return out


def ece(y, probs, bins: int = 15) -> float:
    y, probs = _check(y, probs)
    if not len(y):
        return float("nan")
    table = reliability_bins(y, probs, bins)
    return float(sum(b["count"] * abs(b["accuracy"] - b["confidence"]) for b in table) / len(y))


def brier(y, probs) -> float:
    y, probs = _check(y, probs)
    if not len(y):
        return float("nan")
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def nll(y, probs) -> float:
    y, probs = _check(y, probs)
    if not len(y):
        return float("nan")
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], EPS, 1.0))))


def risk_coverage(confidence, correct) -> tuple[np.ndarray, np.ndarray]:
    """Coverage k/N and risk (errors / k) when the k most confident images are accepted."""
    conf, correct = np.asarray(confidence, float), np.asarray(correct, bool)
    order = np.argsort(-conf, kind="stable")
    errors = np.cumsum(~correct[order])
    k = np.arange(1, len(conf) + 1)
    return k / len(conf), errors / k


def aurc(confidence, correct) -> float:
    if not len(confidence):
        return float("nan")
    return float(np.mean(risk_coverage(confidence, correct)[1]))


def selective(confidence, correct, threshold: float) -> dict[str, float]:
    """Accept images whose top probability is >= ``threshold`` (the B4 rule)."""
    conf, correct = np.asarray(confidence, float), np.asarray(correct, bool)
    accepted = conf >= threshold
    n = int(accepted.sum())
    return {
        "coverage": float(accepted.mean()) if len(conf) else float("nan"),
        "selective_risk": float(np.mean(~correct[accepted])) if n else 0.0,
        "accepted": float(n),
    }


def summarize(y, probs, classes: list[str], bins: int = 15) -> dict[str, float]:
    """The scalar metrics reported for every configuration."""
    y, probs = _check(y, probs)
    conf, correct = probs.max(axis=1), probs.argmax(axis=1) == y
    return {
        "images": float(len(y)),
        "top1": topk_accuracy(y, probs, 1),
        "top3": topk_accuracy(y, probs, 3),
        "macro_f1": macro_f1(y, probs, classes),
        "ece": ece(y, probs, bins),
        "brier": brier(y, probs),
        "nll": nll(y, probs),
        "aurc": aurc(conf, correct),
    }


def bootstrap_ci(
    stat: Callable[[np.ndarray], float],
    groups: list[str],
    resamples: int,
    seed: int,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile confidence interval of ``stat(indices)``, resampling whole ITEMS with
    replacement (all photos of an item stay together, like the splits). ``groups`` is the item ID
    of each image. Resamples where the statistic is undefined (NaN) are skipped."""
    if resamples <= 0 or not groups:
        return float("nan"), float("nan")
    by_item: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        by_item.setdefault(g, []).append(i)
    items = list(by_item.values())
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(resamples):
        pick = rng.integers(0, len(items), size=len(items))
        idx = np.fromiter((i for p in pick for i in items[p]), dtype=int)
        v = stat(idx)
        if not np.isnan(v):
            values.append(v)
    if not values:
        return float("nan"), float("nan")
    tail = (1.0 - level) / 2 * 100
    lo, hi = np.percentile(values, [tail, 100 - tail])
    return float(lo), float(hi)
