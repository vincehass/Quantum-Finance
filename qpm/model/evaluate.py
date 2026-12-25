"""Test metrics and the edge-shrinkage calibration."""
from __future__ import annotations

import numpy as np

from ..data.features import WindowSet, sigmoid
from .trainer import energy_score, predict_paths, shuffle_markets
from .world_model import WorldModel

_flat = lambda a: a.reshape(*a.shape[:-2], -1)


def variogram_score(s: np.ndarray, y: np.ndarray, p: float = 0.5) -> np.ndarray:
    """s (N, K, M), y (N, M). A proper score that reacts to dependence."""
    i, j = np.triu_indices(y.shape[1], 1)
    model = (np.abs(s[:, :, i] - s[:, :, j]) ** p).mean(1)
    return ((np.abs(y[:, i] - y[:, j]) ** p - model) ** 2).sum(1)


def sign_log_loss(s: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bits to encode the joint up/down pattern of all markets (Laplace smoothed)."""
    w = 2 ** np.arange(y.shape[1])
    a, b = ((s > 0) * w).sum(-1), ((y > 0) * w).sum(-1)
    cells = 2 ** y.shape[1]
    return -np.log2(((a == b[:, None]).sum(1) + 0.5) / (s.shape[1] + 0.5 * cells))


def drift(s: np.ndarray, data: WindowSet) -> tuple[np.ndarray, np.ndarray]:
    """Predicted and realised change in probability at the horizon, (N, M)."""
    p0 = sigmoid(data.anchor)
    pred = sigmoid(data.anchor[:, None] + s[..., -1]).mean(1) - p0
    real = sigmoid(data.anchor + data.path[..., -1]) - p0
    return pred, real


def edge_shrinkage(pred: np.ndarray, real: np.ndarray, episode: np.ndarray,
                   z: float = 2.0) -> dict:
    """How much of the predicted drift to believe.

    Regress realised on predicted change through the origin and take a lower
    confidence bound, with errors clustered by event because windows overlap.
    On an efficient market the bound is zero, so nothing trades.
    """
    den = float((pred**2).sum())
    if den == 0:
        return {"slope": 0.0, "se": 0.0, "shrink": 0.0}
    b = float((pred * real).sum() / den)
    g = (pred * (real - b * pred)).sum(1)
    _, inv = np.unique(episode, return_inverse=True)
    se = float(np.sqrt((np.bincount(inv, g) ** 2).sum()) / den)
    return {"slope": b, "se": se, "shrink": float(np.clip(b - z * se, 0, 1))}


def evaluate(model: WorldModel, data: WindowSet, K: int = 256, seed: int = 0) -> dict:
    s = predict_paths(model, data, K, seed)
    rng = np.random.default_rng(seed)
    sh = shuffle_markets(s, rng)
    y, e, near = data.path, data.path[..., -1], data.near
    es, es_sh = energy_score(_flat(s), _flat(y)), energy_score(_flat(sh), _flat(y))
    pred, real = drift(s, data)
    out = {
        "energy_score": es.mean(), "energy_score_shuffled": es_sh.mean(),
        "energy_score_no_change": np.linalg.norm(_flat(y), axis=-1).mean(),
        "variogram": variogram_score(s[..., -1], e)[near].mean(),
        "variogram_shuffled": variogram_score(sh[..., -1], e)[near].mean(),
        "joint_bits": sign_log_loss(s[..., -1], e)[near].mean(),
        "joint_bits_shuffled": sign_log_loss(sh[..., -1], e)[near].mean(),
        "spread_ratio": s[..., -1].std(1).mean() / np.abs(e).mean(),
        "drift_mse_ratio": ((pred - real) ** 2).mean() / (real**2).mean(),
        "drift_corr": np.corrcoef(pred.ravel(), real.ravel())[0, 1] if pred.std() > 0 else 0.0,
    }
    # Correlation of final moves on catalyst windows, by category.
    d = s[near][..., -1] - s[near][..., -1].mean(1, keepdims=True)
    r = e[near] - s[near][..., -1].mean(1)
    err = []
    cats = data.x[near][:, 0, -4:].argmax(-1)
    iu = np.triu_indices(y.shape[1], 1)
    for c in np.unique(cats):
        k = cats == c
        A = np.einsum("nki,nkj->ij", d[k], d[k])
        B = r[k].T @ r[k]
        norm = lambda X: (X / np.sqrt(np.outer(np.diag(X), np.diag(X)) + 1e-12))[iu]
        err.append(np.abs(norm(A) - norm(B)))
    out["corr_error"] = np.mean(err)
    return {k: float(v) for k, v in out.items()}
