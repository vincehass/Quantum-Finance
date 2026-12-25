"""Synthetic clusters of linked prediction markets with a known ground truth.

Each episode is one event with four linked markets. A four-dimensional latent
score follows a correlated Brownian motion plus scheduled catalysts. At a
catalyst one of several *joint* scenarios fires, so futures are multimodal and
coordinated across markets. Market i resolves YES when its latent finishes
above a strike, and the true probability is computed in closed form. True
probabilities are therefore exact martingales.

Quoted mids come in two regimes:

* ``efficiency="null"``  - every mid tracks the true probability. No strategy
  can earn money after costs. This is the control: a backtest that profits here
  is broken.
* ``efficiency="lagged"`` - one or two markets per cluster react slowly to
  news that the leaders have already priced. This plants a known edge.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np
from scipy.special import ndtr

from .schema import CATEGORIES, DEFAULT_TAKER_RATE, Book, MarketMeta

M = 4

# (probability, joint latent jump for the four markets). Rows sum to zero drift
# after centring, which keeps the true probabilities martingales.
SCENARIOS: dict[str, tuple[np.ndarray, np.ndarray]] = {
    # home win, home covers, total over, star prop: scoring runs either way
    "sports": (np.array([.25, .25, .25, .25]),
               np.array([[1, 1, 1, 1], [-1, -1, 1, -.4], [.7, .3, -1, .3], [-.7, -.3, -1, -.9]], float)),
    # three states and chamber control: national swing or a regional split
    "politics": (np.array([.3, .3, .2, .2]),
                 np.array([[1, 1, .8, 1.2], [-1, -1, -.8, -1.2], [1, -1, .3, 0], [-1, 1, -.3, 0]], float)),
    # cut, CPI below, recession, unemployment: soft landing, hot print, slump
    "macro": (np.array([.4, .35, .25]),
              np.array([[.8, 1, -.9, -.4], [-1.2, -1, .1, -.3], [.6, .2, 1.2, 1.1]], float)),
    # leading candidates of one race: one gains and the others lose
    "multi": (np.array([.3, .3, .2, .2]),
              np.array([[1.2, -.8, -.3, -.3], [-.8, 1.2, -.3, -.3], [-.4, -.4, 1.2, -.3], [-.4, -.4, -.3, 1.2]], float)),
}
CORR: dict[str, np.ndarray] = {
    "sports": np.array([[1, .85, .1, .45], [.85, 1, .15, .45], [.1, .15, 1, .4], [.45, .45, .4, 1]]),
    "politics": np.array([[1, .6, .55, .75], [.6, 1, .5, .75], [.55, .5, 1, .7], [.75, .75, .7, 1]]),
    "macro": np.array([[1, .5, .3, .35], [.5, 1, .1, .1], [.3, .1, 1, .7], [.35, .1, .7, 1]]),
    "multi": np.array([[1, -.45, -.25, -.2], [-.45, 1, -.25, -.2], [-.25, -.25, 1, -.1], [-.2, -.2, -.1, 1]]),
}
NAMES = {
    "sports": ("Home win", "Home covers", "Total over", "Star over"),
    "politics": ("State A", "State B", "State C", "Control"),
    "macro": ("Rate cut", "CPI below", "Recession", "Unemp up"),
    "multi": ("Cand 1", "Cand 2", "Cand 3", "Cand 4"),
}
# Ticker stems: cluster prefix, then one code per market (GAME-0004.HOME).
STEMS = {"sports": "GAME", "politics": "SENATE", "macro": "FED", "multi": "RACE"}
CODES = {"sports": ("HOME", "SPRD", "OVER", "STAR"), "politics": ("STA", "STB", "STC", "CTRL"),
         "macro": ("CUT", "CPI", "RECES", "UNEMP"), "multi": ("C1", "C2", "C3", "C4")}


@dataclass
class Episode:
    cluster_id: str
    category: str
    start_ts: float
    dt: float
    true_p: np.ndarray           # (T, M)
    mid: np.ndarray              # (T, M)
    spread: np.ndarray
    depth: np.ndarray            # top-of-book size in shares
    imbalance: np.ndarray
    volume: np.ndarray
    ttr: np.ndarray              # (T,) steps to resolution
    ttc: np.ndarray              # (T,) steps to next scheduled catalyst, inf if none
    catalysts: list[int]
    outcome: np.ndarray          # (M,) 0/1
    speed: np.ndarray            # (M,) reaction speed, 1 = efficient
    has_book: bool = True
    metas: list[MarketMeta] = field(default_factory=list)
    title: str = ""

    @property
    def T(self) -> int:
        return len(self.ttr)

    def ts(self, t: int) -> float:
        return self.start_ts + t * self.dt

    def book(self, t: int, m: int, levels: int = 8) -> Book:
        return make_book(self.mid[t, m], self.spread[t, m], self.depth[t, m],
                         self.imbalance[t, m], self.ts(t), levels)


def make_book(mid: float, spread: float, depth: float, imb: float, ts: float,
              levels: int = 8, tick: float = 0.01) -> Book:
    half = max(spread / 2, tick / 2)
    bid = np.floor((mid - half) / tick + 1e-6) * tick
    ask = np.ceil((mid + half) / tick - 1e-6) * tick
    grow = 1.0 + 0.55 * np.arange(levels)
    bids = [(round(bid - k * tick, 4), float(depth * (1 + imb) * grow[k])) for k in range(levels)]
    asks = [(round(ask + k * tick, 4), float(depth * (1 - imb) * grow[k])) for k in range(levels)]
    return Book(bids=[(p, s) for p, s in bids if p > 0 and s > 0],
                asks=[(p, s) for p, s in asks if p < 1 and s > 0], ts=ts, last_trade=float(mid))


def _true_probability(z, var_left, ahead, probs, jumps, strike):
    """P(latent finishes above strike | z), summing over unfired catalysts."""
    sd = np.sqrt(max(var_left, 1e-9))
    p = np.zeros(M)
    for combo in product(range(len(probs)), repeat=ahead):
        w, shift = 1.0, np.zeros(M)
        for s in combo:
            w *= probs[s]
            shift = shift + jumps[s]
        p += w * ndtr((z + shift - strike) / sd)
    return p


def make_episode(rng: np.random.Generator, index: int, efficiency: str = "lagged",
                 T: int = 160, start_ts: float = 1_760_000_000.0, dt: float = 60.0,
                 category: str | None = None) -> Episode:
    cat = category or CATEGORIES[index % len(CATEGORIES)]
    probs, raw = SCENARIOS[cat]
    size = rng.uniform(0.7, 1.2)
    jumps = size * (raw - probs @ raw)
    chol = np.linalg.cholesky(CORR[cat])
    n_cat = int(rng.integers(1, 3))
    lo, hi = 24, T - 24
    cats = sorted(rng.choice(np.arange(lo, hi, 4), size=n_cat, replace=False).tolist())
    sig = 1.0 / np.sqrt(T)  # diffusion variance sums to one over the episode
    strike = rng.uniform(-0.9, 0.9, M)
    if cat == "multi":
        strike = np.abs(strike) + 0.4

    z = np.zeros(M)
    true_p = np.zeros((T, M))
    fired = 0
    for t in range(T):
        if t > 0:
            z = z + sig * (chol @ rng.standard_normal(M))
            if fired < n_cat and t == cats[fired]:
                z = z + jumps[rng.choice(len(probs), p=probs)]
                fired += 1
        true_p[t] = _true_probability(z, (T - 1 - t) * sig**2 + sig**2, n_cat - fired, probs, jumps, strike)
    outcome = (z + sig * (chol @ rng.standard_normal(M)) > strike).astype(int)

    speed = np.ones(M)
    if efficiency == "lagged":
        for m in rng.choice(M, size=int(rng.integers(1, 3)), replace=False):
            speed[m] = rng.uniform(0.08, 0.2)
    elif efficiency != "null":
        raise ValueError(f"unknown efficiency regime {efficiency!r}")

    ref, noise = true_p[0].copy(), np.zeros(M)
    mid = np.zeros((T, M))
    since = np.full(T, 99.0)
    for t in range(T):
        ref = ref + speed * (true_p[t] - ref)
        noise = 0.6 * noise + 0.0025 * rng.standard_normal(M)
        mid[t] = np.clip(ref + noise, 0.01, 0.99)
        past = [t - c for c in cats if c <= t]
        since[t] = min(past) if past else 99
    heat = np.exp(-since / 6)[:, None]
    liq = np.exp(rng.normal(0, 0.4, M))
    spread = 0.01 + 0.01 * (rng.random((T, M)) < 0.35) + 0.02 * (heat > 0.5)
    depth = 400 * liq * np.exp(rng.normal(0, 0.25, (T, M))) * (1 - 0.6 * heat)
    imbalance = np.clip(rng.normal(0, 0.25, (T, M)), -0.8, 0.8)
    volume = 900 * liq * np.exp(rng.normal(0, 0.5, (T, M))) * (1 + 6 * heat)
    t_idx = np.arange(T)
    ttc = np.array([min([c - t for c in cats if c > t], default=np.inf) for t in t_idx], float)

    cid = f"{STEMS[cat]}-{index:04d}"
    start = start_ts + index * 900.0
    metas = [MarketMeta(market_id=f"{cid}-{m}", ticker=f"{cid}.{CODES[cat][m]}",
                        question=f"[Synthetic] {NAMES[cat][m]} ({cid})", category=cat, cluster_id=cid,
                        yes_asset=f"{cid}-{m}-Y", no_asset=f"{cid}-{m}-N", protocol="synthetic",
                        end_ts=start + T * dt, fee_rate=DEFAULT_TAKER_RATE[cat],
                        neg_risk=False, resolution_status="active",
                        rules="Synthetic market. Resolves YES if the simulated score finishes above its strike.",
                        volume=float(volume[:, m].sum()), open_interest=float(volume[:, m].sum() * 0.4))
             for m in range(M)]
    return Episode(cid, cat, start, dt, true_p, mid, spread, depth, imbalance, volume,
                   (T - t_idx).astype(float), ttc, cats, outcome, speed, metas=metas)


def make_dataset(n: int, seed: int = 0, efficiency: str = "lagged", **kw) -> list[Episode]:
    rng = np.random.default_rng(seed)
    return [make_episode(rng, i, efficiency, **kw) for i in range(n)]
