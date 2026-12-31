"""Per-instance fusion weight (Step 8).

For each image, a small logistic model predicts the text weight w from the two streams'
reliability signals:

    w = sigmoid(theta . standardized(features) + b)
    fused_c = w * text_c + (1 - w) * logo_c          for every brand c
    p = softmax([fused_1 .. fused_K, u] / T)          u = the unknown score

theta, b, u and T are fitted together by minimizing the negative log-likelihood of the true class
on the TRAIN partition, plus an L2 penalty on theta. Two settings are then chosen on VAL (lowest
val NLL): the penalty strength, and the temperature T, re-chosen on val because a model is always
over-confident on the images it was fitted on (temperature scaling, Guo et al. 2017). Calib and
test are never seen (data rule 5). There is no separate "right weight" label: the weight that best
explains the training labels is learned directly (D057).

The fixed-weight fusion of B3 is the special case theta = 0; ablation A3 compares the two.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from plastisight.contracts import UNKNOWN, FusedResult
from plastisight.eval.metrics import nll
from plastisight.fusion.scores import score_vector, softmax

# Reliability signals per image. All come from the stream outputs, never from the label.
FEATURES = [
    "text_best_match",  # best fuzzy-match score of a lexicon alias (0 if no text)
    "text_ocr_confidence",  # mean OCR confidence of the tokens read
    "text_margin",  # text top-1 minus top-2 brand score
    "text_log_tokens",  # log(1 + number of tokens read)
    "logo_top",  # best cosine similarity to a reference logo
    "logo_margin",  # logo top-1 minus top-2 brand score
    "agree",  # 1 if both streams name the same top brand
]


def _top(scores: dict) -> str | None:
    return max(scores, key=scores.get) if scores else None


def features_from_record(rec: dict) -> np.ndarray:
    """Feature vector from a stream record (eval/collect.py)."""
    rel = rec.get("text_reliability") or {}
    logo = rec.get("logo_scores") or {}
    text = rec.get("text_scores") or {}
    ranked = sorted(logo.values(), reverse=True)
    top_t, top_l = _top(text), _top(logo)
    return np.array(
        [
            rel.get("best_match_score", 0.0),
            rel.get("mean_ocr_confidence", 0.0),
            rel.get("margin", 0.0),
            float(np.log1p(rel.get("token_count", 0))),
            max(ranked[0], 0.0) if ranked else 0.0,
            rec.get("logo_margin", 0.0) if ranked else 0.0,
            float(top_t is not None and top_t == top_l),
        ],
        dtype=float,
    )


def features_from_results(text_result, logo_result) -> np.ndarray:
    """Same features straight from a TextResult and a LogoResult (used by the app)."""
    rec = {
        "text_reliability": text_result.reliability.model_dump(),
        "text_scores": {s.brand: s.score for s in text_result.brand_scores},
        "logo_scores": {s.brand: s.score for s in logo_result.brand_scores},
        "logo_margin": logo_result.margin,
    }
    return features_from_record(rec)


def _sigmoid(a):
    return 1.0 / (1.0 + np.exp(-np.clip(a, -30, 30)))


@dataclass
class LearnedFusion:
    """Fitted parameters. ``mean``/``std`` standardize the features (from the train partition)."""

    theta: list[float]
    bias: float
    unknown_score: float
    temperature: float
    mean: list[float]
    std: list[float]
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    l2: float = 0.0
    info: dict = field(default_factory=dict)

    def weights(self, X: np.ndarray) -> np.ndarray:
        Z = (np.atleast_2d(X) - np.array(self.mean)) / np.array(self.std)
        return _sigmoid(Z @ np.array(self.theta) + self.bias)

    def probs(self, X, text, logo) -> np.ndarray:
        w = self.weights(X)[:, None]
        z = w * np.atleast_2d(text) + (1.0 - w) * np.atleast_2d(logo)
        z[:, -1] = self.unknown_score
        return softmax(z, self.temperature)

    def fuse(self, text_result, logo_result, classes: list[str]) -> FusedResult:
        """Fuse one image's TextResult and LogoResult into a FusedResult."""
        x = features_from_results(text_result, logo_result)
        t = score_vector(text_result.brand_scores, classes)
        lg = score_vector(logo_result.brand_scores, classes)
        p = self.probs(x, t, lg)[0]
        p = p / p.sum()
        w = float(self.weights(x)[0])
        return FusedResult(
            probs={c: float(v) for c, v in zip(classes, p, strict=True)},
            text_weight=min(max(w, 0.0), 1.0),
            text_scores={c: float(v) for c, v in zip(classes[:-1], t[:-1], strict=True) if v > 0},
            logo_scores={c: float(v) for c, v in zip(classes[:-1], lg[:-1], strict=True) if v > 0},
        )

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> LearnedFusion:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("features") != FEATURES:
            raise ValueError(f"{path} was fitted with other features; fit it again")
        return cls(**data)


# --------------------------------------------------------------------------------- fitting --


def _unpack(params: np.ndarray, d: int):
    return params[:d], params[d], params[d + 1], params[d + 2]  # theta, b, u, log T


def loss_and_grad(params, Z, y, text, logo, l2):
    """Mean NLL + l2 * |theta|^2 and its exact gradient (checked against finite differences in
    the tests). Z: standardized features [N, D]; text, logo: [N, C] with unknown last."""
    n, d = Z.shape
    theta, b, u, s = _unpack(params, d)
    T = np.exp(s)
    w = _sigmoid(Z @ theta + b)  # [N]
    diff = text - logo  # [N, C]
    fused = logo + w[:, None] * diff
    fused[:, -1] = u
    z = fused / T
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    idx = np.arange(n)
    loss = -np.mean(np.log(np.clip(p[idx, y], 1e-12, 1.0))) + l2 * float(theta @ theta)

    g = p.copy()
    g[idx, y] -= 1.0  # dL/dz, per image
    g /= n
    g_fused = g / T  # dL/dfused
    g_w = np.sum(g_fused[:, :-1] * diff[:, :-1], axis=1)  # unknown slot does not depend on w
    g_a = g_w * w * (1.0 - w)
    grad_theta = Z.T @ g_a + 2.0 * l2 * theta
    grad_b = g_a.sum()
    grad_u = g_fused[:, -1].sum()
    grad_s = -np.sum(g * (fused / T))  # d z / d log T = -z (z before the shift)
    return loss, np.concatenate([grad_theta, [grad_b, grad_u, grad_s]])


def fit(X, y, text, logo, l2: float, seed: int, init: dict | None = None,
        max_iter: int = 500) -> LearnedFusion:  # fmt: skip
    """Fit theta, b, u and T on the training images. ``seed`` sets the random starting theta,
    so different seeds show how stable the fit is (D053)."""
    from scipy.optimize import minimize

    X = np.atleast_2d(np.asarray(X, dtype=float))
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-8] = 1.0  # a constant feature (e.g. every image has text) carries no signal
    Z = (X - mean) / std
    d = Z.shape[1]
    init = init or {}
    rng = np.random.default_rng(seed)
    w0 = float(np.clip(init.get("text_weight", 0.5), 0.01, 0.99))
    p0 = np.concatenate([
        rng.normal(0.0, 0.1, size=d),
        [np.log(w0 / (1 - w0)), init.get("unknown_score", 0.4),
         np.log(init.get("temperature", 0.1))],
    ])  # fmt: skip
    y = np.asarray(y, dtype=int)
    res = minimize(loss_and_grad, p0, args=(Z, y, np.asarray(text), np.asarray(logo), l2),
                   jac=True, method="L-BFGS-B", options={"maxiter": max_iter},
                   bounds=[(None, None)] * (d + 2) + [(np.log(1e-3), np.log(10.0))])  # fmt: skip
    theta, b, u, s = _unpack(res.x, d)
    return LearnedFusion(
        theta=theta.tolist(), bias=float(b), unknown_score=float(u),
        temperature=float(np.exp(s)), mean=mean.tolist(), std=std.tolist(), l2=float(l2),
        info={"train_nll": float(res.fun), "converged": bool(res.success),
              "iterations": int(res.nit), "seed": int(seed), "train_images": int(len(y))},
    )  # fmt: skip


TEMPERATURES = np.geomspace(0.005, 2.0, 40)


def calibrate_temperature(model: LearnedFusion, val, grid=TEMPERATURES) -> float:
    """Set ``model.temperature`` to the grid value with the lowest val NLL; return that NLL.
    Records in ``model.info`` whether it landed on the end of the grid (val cannot pin it down,
    e.g. every val image is already right)."""
    X, y, t, lg = val
    best = None
    for T in grid:
        model.temperature = float(T)
        v = nll(y, model.probs(X, t, lg))
        if best is None or v < best[0] - 1e-12:
            best = (v, float(T))
    model.temperature = best[1]
    model.info["temperature_at_grid_edge"] = best[1] in (float(grid[0]), float(grid[-1]))
    return best[0]


def fit_and_select(train, val, l2_grid, seed: int, init: dict | None = None):
    """Fit once per L2 strength on train, re-choose the temperature on val, and keep the L2
    strength with the lowest val NLL. ``train`` and ``val`` are (X, y, text, logo) tuples.
    Returns (model, {l2: val NLL})."""
    best, table = None, {}
    for l2 in l2_grid:
        m = fit(*train, l2=float(l2), seed=seed, init=init)
        m.info["train_temperature"] = m.temperature
        v = calibrate_temperature(m, val)
        table[float(l2)] = v
        if best is None or v < best[0] - 1e-12:
            best = (v, m)
    model = best[1]
    model.info["val_nll"] = best[0]
    return model, table


def feature_matrix(records: list[dict]) -> np.ndarray:
    return np.array([features_from_record(r) for r in records]).reshape(-1, len(FEATURES))


def unknown_index(classes: list[str]) -> int:
    return classes.index(UNKNOWN)
