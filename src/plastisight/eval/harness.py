"""One evaluation harness for every configuration (Step 7).

Input: stream records from ``collect.py`` for two partitions:
- ``tune`` records (the val partition, via ``rows_for(rows, "tune")``): used to choose each
  baseline's settings (fusion weight, temperature, unknown score, B4 threshold);
- ``eval`` records (the partition being measured, normally test): never used to choose anything.
``evaluate_baselines`` only ever passes the tune records to the tuning functions; a test checks
that changing the eval records cannot change the tuned settings.

Baselines (configs/eval.yaml):
  B1  OCR only                fixed fusion with w = 1
  B2  logo only               fixed fusion with w = 0
  B3  fixed global weight     one w for all images, chosen on val
  B4  B3 + softmax threshold  accept when the top probability >= t, t chosen on val so that the
                              error rate among accepted val images is <= alpha; otherwise defer
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np

from plastisight.contracts import UNKNOWN
from plastisight.eval import metrics as M
from plastisight.fusion.learned import feature_matrix, fit_and_select
from plastisight.fusion.scores import FixedWeightFusion, score_vector

NOT_GIVEN = "not given"


@dataclass(frozen=True)
class Arrays:
    """Stream records as arrays over the class list (last class = unknown)."""

    y: np.ndarray  # true class index per image
    text: np.ndarray  # [N, C] text scores in [0, 1]
    logo: np.ndarray  # [N, C] logo scores in [0, 1]
    items: list[str]
    damage: list[str]
    latency: dict[str, np.ndarray]
    X: np.ndarray  # [N, F] reliability features (fusion/learned.py)


def to_arrays(records: list[dict], classes: list[str]) -> Arrays:
    index = {c: i for i, c in enumerate(classes)}
    unknown = index[UNKNOWN]
    # A label outside the class list (a brand with no catalogue entry) counts as unknown.
    y = np.array([index.get(r["label"], unknown) for r in records], dtype=int)
    c = len(classes)
    text = np.array([score_vector(r["text_scores"], classes) for r in records]).reshape(-1, c)
    logo = np.array([score_vector(r["logo_scores"], classes) for r in records]).reshape(-1, c)
    damage = [NOT_GIVEN if r["damage_level"] is None else str(r["damage_level"]) for r in records]
    stages = ("detector", "text", "logo")
    latency = {s: np.array([r["latency_ms"].get(s, 0.0) for r in records]) for s in stages}
    X = feature_matrix(records)
    return Arrays(y, text, logo, [r["item_id"] for r in records], damage, latency, X)


# ---------------------------------------------------------------- tuning (val partition only) --


@dataclass(frozen=True)
class Tuned:
    text_weight: float
    unknown_score: float
    temperature: float
    val_nll: float
    threshold: float | None = None  # B4 only
    val_coverage: float | None = None
    val_selective_risk: float | None = None
    at_grid_edge: tuple[str, ...] = ()  # settings that hit the end of their search grid

    def fusion(self) -> FixedWeightFusion:
        return FixedWeightFusion(self.text_weight, self.unknown_score, self.temperature)


def tune_fusion(tune: Arrays, weights, unknown_scores, temperatures) -> Tuned:
    """Grid search for the settings with the lowest NLL on the val images. Ties keep the first
    setting in grid order, so the search is deterministic."""
    if not len(tune.y):
        raise ValueError("no val images to tune on")
    best = None
    for w in weights:
        for u in unknown_scores:
            for t in temperatures:
                f = FixedWeightFusion(float(w), float(u), float(t))
                loss = M.nll(tune.y, f.probs(tune.text, tune.logo))
                if best is None or loss < best[0] - 1e-12:
                    best = (loss, f)
    loss, f = best
    # A setting at the end of its grid (other than a weight of exactly 0 or 1, which are real
    # answers) usually means the val images cannot pin it down, e.g. every val image is already
    # right, so a smaller temperature always lowers the NLL. Reported as a warning.
    edge = []
    if len(temperatures) > 1 and f.temperature in (min(temperatures), max(temperatures)):
        edge.append("temperature")
    if len(unknown_scores) > 1 and f.unknown_score in (min(unknown_scores), max(unknown_scores)):
        edge.append("unknown_score")
    return Tuned(f.text_weight, f.unknown_score, f.temperature, loss, at_grid_edge=tuple(edge))


def tune_threshold(confidence, correct, alpha: float) -> tuple[float, float, float]:
    """The lowest threshold t (most coverage) whose selective risk on val is <= alpha.
    Returns (t, val coverage, val risk). If no threshold works, t is just above 1 (defer all)."""
    conf, correct = np.asarray(confidence, float), np.asarray(correct, bool)
    for t in np.unique(conf):  # ascending: the first that works keeps the most images
        s = M.selective(conf, correct, float(t))
        if s["accepted"] > 0 and s["selective_risk"] <= alpha:
            return float(t), s["coverage"], s["selective_risk"]
    return 1.0 + 1e-9, 0.0, 0.0


def tune_baseline(spec: dict, tune: Arrays, grid: dict, alpha: float) -> Tuned:
    w = spec.get("text_weight", "tune")
    weights = grid["weights"] if w == "tune" else [float(w)]
    tuned = tune_fusion(tune, weights, grid["unknown_scores"], grid["temperatures"])
    if spec.get("threshold"):
        p = tuned.fusion().probs(tune.text, tune.logo)
        t, cov, risk = tune_threshold(p.max(axis=1), p.argmax(axis=1) == tune.y, alpha)
        tuned = Tuned(**{**asdict(tuned), "threshold": t, "val_coverage": cov,
                         "val_selective_risk": risk})  # fmt: skip
    return tuned


# ----------------------------------------------------------- measuring (eval partition only) --


def _scalar_metrics(y, probs, classes, bins, threshold) -> dict[str, float]:
    m = M.summarize(y, probs, classes, bins)
    if threshold is not None:
        conf, correct = probs.max(axis=1), probs.argmax(axis=1) == y
        s = M.selective(conf, correct, threshold)
        m["coverage"], m["selective_risk"] = s["coverage"], s["selective_risk"]
    return m


def measure(predict, threshold, ev: Arrays, classes: list[str], cfg: dict, seed: int) -> dict:
    """All metrics of one configuration on the eval images, with bootstrap CIs.
    ``predict(arrays)`` returns the probabilities; ``threshold`` is B4's (or None)."""
    bins = cfg["ece_bins"]
    t0 = time.perf_counter()
    probs = predict(ev)
    fusion_ms = (time.perf_counter() - t0) * 1000.0 / max(len(ev.y), 1)
    overall = _scalar_metrics(ev.y, probs, classes, bins, threshold)

    boot = cfg["bootstrap"]
    ci = {}
    for key in boot["metrics"]:
        if key not in overall:
            continue

        def stat(idx, key=key):
            return _scalar_metrics(ev.y[idx], probs[idx], classes, bins, threshold)[key]

        lo, hi = M.bootstrap_ci(stat, ev.items, boot["resamples"], seed, boot["level"])
        if not (math.isnan(lo) or math.isnan(hi)):
            ci[key] = [lo, hi]

    by_damage = {}
    for level in sorted(set(ev.damage)):
        m = np.array([d == level for d in ev.damage])
        by_damage[level] = _scalar_metrics(ev.y[m], probs[m], classes, bins, threshold)

    conf, correct = probs.max(axis=1), probs.argmax(axis=1) == ev.y
    cov, risk = M.risk_coverage(conf, correct)
    return {
        "overall": overall,
        "ci": ci,
        "per_class": M.per_class_f1(ev.y, probs, classes),
        "by_damage": by_damage,
        "reliability": M.reliability_bins(ev.y, probs, bins),
        "risk_coverage": {"coverage": cov.tolist(), "risk": risk.tolist()},
        "fusion_ms": fusion_ms,
        "predictions": [classes[i] for i in probs.argmax(axis=1)],
        "confidence": conf.tolist(),
        "probs": probs,
    }


def latency_summary(ev: Arrays) -> dict[str, dict[str, float]]:
    """Median and 90th percentile per stage, in ms (stages that were switched off are left out).
    The first image is skipped: it includes model warm-up."""
    out = {}
    for stage, v in ev.latency.items():
        v = v[1:] if len(v) > 1 else v
        if len(v) and v.max() > 0:
            out[stage] = {"median": float(np.median(v)), "p90": float(np.percentile(v, 90))}
    return out


def _tune_fixed(spec: dict, tune: Arrays, cfg: dict):
    """B1-B4: grid search on val (above)."""
    t = tune_baseline(spec, tune, cfg["tune"], cfg["alpha"])
    f = t.fusion()
    return (lambda a: f.probs(a.text, a.logo)), t.threshold, asdict(t)


def _fit_learned(spec: dict, fit: Arrays | None, tune: Arrays, cfg: dict, seed: int):
    """Per-instance weight model: fit on train, L2 strength chosen on val (fusion/learned.py).
    ``fusion.mode: fixed`` in configs/fusion.yaml swaps it for the B3 fixed weight (ablation A3).
    """
    fcfg = cfg.get("fusion", {})
    if fcfg.get("mode", "learned") == "fixed":
        predict, _, tuned = _tune_fixed({"text_weight": "tune"}, tune, cfg)
        return predict, None, {**tuned, "fusion": "fixed"}
    if fit is None or not len(fit.y):
        raise ValueError("the learned fusion needs train images to fit on")
    model, table = fit_and_select(
        (fit.X, fit.y, fit.text, fit.logo), (tune.X, tune.y, tune.text, tune.logo),
        fcfg.get("l2_grid", [0.01, 0.1, 1.0]), seed,
    )  # fmt: skip
    tuned = {
        "fusion": "learned", "l2": model.l2, "unknown_score": model.unknown_score,
        "temperature": model.temperature, "val_nll": model.info["val_nll"],
        "train_nll": model.info["train_nll"], "val_nll_by_l2": {str(k): v for k, v in
                                                               table.items()},
        "theta": dict(zip(model.features, model.theta, strict=True)), "bias": model.bias,
        "_weights": model.weights,
        "at_grid_edge": ["temperature"] if model.info.get("temperature_at_grid_edge") else [],
    }  # fmt: skip
    return (lambda a: model.probs(a.X, a.text, a.logo)), None, tuned


def _mean_over_seeds(per_seed: list[dict]) -> dict:
    """Mean (and standard deviation) of each overall metric across seeds; CI bounds averaged."""
    keys = per_seed[0]["overall"].keys()
    out = {"overall": {}, "seed_sd": {}, "ci": {}}
    for k in keys:
        vals = [s["overall"][k] for s in per_seed]
        out["overall"][k] = float(np.mean(vals))
        out["seed_sd"][k] = float(np.std(vals))
    for k in set.intersection(*(set(s["ci"]) for s in per_seed)):
        out["ci"][k] = [float(np.mean([s["ci"][k][j] for s in per_seed])) for j in (0, 1)]
    return out


def evaluate_baselines(
    tune_records: list[dict],
    eval_records: list[dict],
    classes: list[str],
    cfg: dict,
    names: list[str] | None = None,
    fit_records: list[dict] | None = None,
) -> dict[str, dict]:
    """Tune every configuration on ``tune_records`` and measure it on ``eval_records``, once per
    seed. A configuration with ``fusion: learned`` (Step 8) is also fitted on ``fit_records``
    (the train partition).

    The B1-B4 settings come from a deterministic grid search, so all seeds give the same numbers;
    the seeds change the learned fusion model's starting point and the bootstrap (D053).
    """
    from plastisight.seeds import set_seed

    tune, ev = to_arrays(tune_records, classes), to_arrays(eval_records, classes)
    fit_arrays = to_arrays(fit_records, classes) if fit_records else None
    specs = cfg["baselines"]
    names = names or list(specs)
    unknown = [n for n in names if n not in specs]
    if unknown:
        raise ValueError(f"unknown baseline(s) {unknown}; configs/eval.yaml has {list(specs)}")
    results = {}
    for name in names:
        spec = specs[name]
        per_seed = []
        for seed in cfg["seeds"]:
            set_seed(int(seed))
            if spec.get("fusion") == "learned":
                predict, threshold, tuned = _fit_learned(spec, fit_arrays, tune, cfg, int(seed))
            else:
                predict, threshold, tuned = _tune_fixed(spec, tune, cfg)
            res = measure(predict, threshold, ev, classes, cfg, int(seed))
            res.pop("probs")
            weights = tuned.pop("_weights", None)
            if weights is not None:  # mean per-image text weight on the measured images
                tuned["mean_text_weight_eval"] = float(np.mean(weights(ev.X)))
            res["seed"], res["tuned"] = int(seed), tuned
            per_seed.append(res)
        agg = _mean_over_seeds(per_seed)
        first = per_seed[0]
        results[name] = {
            "description": spec.get("description", name),
            **agg,
            "tuned": first["tuned"],
            "per_class": first["per_class"],
            "by_damage": first["by_damage"],
            "reliability": first["reliability"],
            "risk_coverage": first["risk_coverage"],
            "latency_ms": {**latency_summary(ev), "fusion": {"median": first["fusion_ms"]}},
            "predictions": first["predictions"],
            "confidence": first["confidence"],
            "per_seed": [
                {"seed": s["seed"], "overall": s["overall"], "tuned": s["tuned"]} for s in per_seed
            ],  # fmt: skip
            "tune_images": len(tune.y),
            "eval_images": len(ev.y),
        }
    return results


def finite(value):
    """Copy of nested metrics without NaN, infinite or None values (the run log only takes
    finite numbers; an undefined metric is left out, never written as a placeholder)."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            v = finite(v)
            if v is not None and v != {}:
                out[k] = v
        return out
    if isinstance(value, list):
        items = [finite(v) for v in value]
        return [v for v in items if v is not None]
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return None if math.isnan(value) or math.isinf(value) else value
    return None
