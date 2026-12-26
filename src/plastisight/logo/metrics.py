"""Retrieval metrics for the logo embedding (numpy only)."""

from __future__ import annotations

import numpy as np


def brand_ranking(q_emb: np.ndarray, g_emb: np.ndarray, g_labels: list) -> tuple[list, np.ndarray]:
    """Each query's best cosine similarity to each gallery brand.
    Returns (sorted brand list, (Q, B) array of similarities)."""
    brands = sorted(set(g_labels))
    idx = {b: i for i, b in enumerate(brands)}
    sim = q_emb @ g_emb.T  # (Q, G), embeddings are unit length
    per_brand = np.full((len(q_emb), len(brands)), -np.inf, dtype=np.float32)
    for j, b in enumerate(g_labels):
        np.maximum(per_brand[:, idx[b]], sim[:, j], out=per_brand[:, idx[b]])
    return brands, per_brand


def retrieval_metrics(
    q_emb: np.ndarray, q_labels: list, g_emb: np.ndarray, g_labels: list, ks=(1, 5)
) -> dict[str, float]:
    """recall@k: share of queries whose own brand is among the k best-matching gallery brands
    (each brand scored by its best reference). Also the mean similarity margin between the right
    brand and the best wrong brand."""
    if len(q_emb) == 0 or len(g_emb) == 0:
        return {}
    brands, per_brand = brand_ranking(q_emb, g_emb, g_labels)
    idx = {b: i for i, b in enumerate(brands)}
    order = np.argsort(-per_brand, axis=1)
    out = {}
    target = np.array([idx.get(lab, -1) for lab in q_labels])
    for k in ks:
        hit = (order[:, :k] == target[:, None]).any(axis=1)
        out[f"recall_at_{k}"] = float(hit.mean())
    rows = np.arange(len(q_emb))
    valid = target >= 0
    own = per_brand[rows[valid], target[valid]]
    other = per_brand[valid].copy()
    other[np.arange(valid.sum()), target[valid]] = -np.inf
    out["mean_margin"] = float(np.mean(own - other.max(axis=1))) if len(brands) > 1 else 0.0
    out["queries"] = float(len(q_emb))
    out["gallery_brands"] = float(len(brands))
    return out


def auroc(positive: list[float], negative: list[float]) -> float | None:
    """Area under the ROC curve: the chance that a random positive scores above a random
    negative (ties count half). None when either list is empty."""
    if not positive or not negative:
        return None
    pos, neg = np.asarray(positive, float), np.asarray(negative, float)
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))
