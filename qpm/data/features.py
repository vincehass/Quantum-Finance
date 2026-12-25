"""Window features. Observation and target views use the same map, as the
paper's shared encoder requires.

Both views are anchored at the last observed logit, so the encoded target
carries the *change* directly and the readout does not need the observation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .schema import CATEGORIES
from .synthetic import Episode

W = 16           # steps per view
KNOTS = 8        # two-step averages of the logit path
F_S = len(CATEGORIES)
DYN = KNOTS + 3  # market state, encoded by the JEPA encoder
SIDE = 4 + F_S   # known in advance: price level, clocks, category
IN_DIM = DYN + SIDE
SCALE = 0.5      # logit units per feature unit


def logit(p):
    p = np.clip(p, 0.005, 0.995)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def view_features(lg, spread, imb, vol, ttr, ttc, anchor, cat: str) -> np.ndarray:
    """Inputs are (W, M) windows plus (W,) clocks; returns (M, IN_DIM).

    The first DYN columns describe market state and go through the encoder. The
    last SIDE columns are known ahead of time (level at the anchor, time to
    resolution, scheduled catalysts, category) and condition the prior and the
    predictor directly.

    Book features enter as window means. VISReg whitens the latent space, so
    any per-step noise given to the encoder is amplified until it hides the
    cross-market signal the prior has to learn from.
    """
    M = lg.shape[1]
    rel = ((lg - anchor) / SCALE).reshape(KNOTS, W // KNOTS, M).mean(1)            # (KNOTS, M)
    one = np.ones(M)
    extra = np.stack([spread.mean(0) * 25, imb.mean(0), np.log1p(vol).mean(0) / 4 - 1.7,
                      np.asarray(anchor, float) / 2,
                      one * (np.log1p(float(ttr[-1])) / 3 - 1),
                      one * np.exp(-float(ttc[-1]) / W),
                      one * (float(ttc[-1]) <= W)])
    static = np.eye(F_S)[CATEGORIES.index(cat)] if cat in CATEGORIES else np.zeros(F_S)
    return np.concatenate([rel, extra, np.tile(static[:, None], (1, M))]).T.astype(np.float32)


def episode_view(ep: Episode, start: int, anchor: np.ndarray) -> np.ndarray:
    s = slice(start, start + W)
    return view_features(logit(ep.mid[s]), ep.spread[s], ep.imbalance[s], ep.volume[s],
                         ep.ttr[s], ep.ttc[s], anchor, ep.category)


@dataclass
class WindowSet:
    x: np.ndarray        # (N, M, IN_DIM)
    y: np.ndarray        # (N, M, IN_DIM)
    path: np.ndarray     # (N, M, W) future logit change
    near: np.ndarray     # (N,) a scheduled catalyst falls inside the target view
    anchor: np.ndarray   # (N, M)
    episode: np.ndarray  # (N,)
    t: np.ndarray        # (N,) index of the last observed step

    def __len__(self):
        return len(self.x)


def windows(episodes: list[Episode], stride: int = 4) -> WindowSet:
    xs, ys, ps, nr, an, ei, ti = [], [], [], [], [], [], []
    for e, ep in enumerate(episodes):
        lg = logit(ep.mid)
        for t in range(W - 1, ep.T - W, stride):
            a = lg[t]
            xs.append(episode_view(ep, t - W + 1, a))
            ys.append(episode_view(ep, t + 1, a))
            ps.append((lg[t + 1:t + 1 + W] - a).T)
            nr.append(ep.ttc[t] <= W)
            an.append(a); ei.append(e); ti.append(t)
    if not xs:
        raise ValueError(f"No episode is longer than {2 * W} steps")
    return WindowSet(np.stack(xs), np.stack(ys), np.stack(ps).astype(np.float32), np.array(nr),
                     np.stack(an).astype(np.float32), np.array(ei), np.array(ti))


REAL_SPLIT = (0.70, 0.15)      # train and validation shares for real events, the rest is the test set


def split_episodes(episodes: list[Episode], train=0.7, val=0.15):
    """Chronological and event-disjoint. Training events that end after the
    first validation event starts are purged, and likewise for validation."""
    eps = sorted(episodes, key=lambda e: e.start_ts)
    n = len(eps)
    a, b = int(n * train), int(n * (train + val))
    tr, va, te = eps[:a], eps[a:b], eps[b:]
    end = lambda e: e.start_ts + e.T * e.dt
    if va:
        tr = [e for e in tr if end(e) <= va[0].start_ts]
    if te:
        va = [e for e in va if end(e) <= te[0].start_ts]
    return tr, va, te
