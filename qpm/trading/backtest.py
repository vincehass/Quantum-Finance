"""Event-driven replay. At time t the strategy sees only steps up to t."""
from __future__ import annotations

import numpy as np

from ..data.features import W
from ..data.synthetic import Episode
from .metrics import account_report, forecast_report, graduation
from .paper import MockPaperAdapter, RiskLimits
from .strategy import StrategyConfig, View, exits, plan


def context(ep: Episode, t: int) -> dict:
    s = slice(t - W + 1, t + 1)
    return {"mid": ep.mid[s], "spread": ep.spread[s], "imbalance": ep.imbalance[s], "volume": ep.volume[s],
            "ttr": ep.ttr[s], "ttc": ep.ttc[s], "category": ep.category}


class ModelForecaster:
    def __init__(self, model, K: int = 128, shrink: float | None = None):
        self.model, self.K = model, K
        self.shrink = float(model.edge_shrink) if shrink is None else shrink

    def __call__(self, ep: Episode, t: int) -> tuple[np.ndarray, float]:
        paths, _ = self.model.rollout(context(ep, t), self.K, 1)
        return paths[..., -1], self.shrink


class OracleForecaster:
    """Knows the simulator's true probability. An upper bound, not a strategy."""

    def __init__(self, K: int = 128, sd: float = 0.15):
        self.K, self.sd = K, sd

    def __call__(self, ep, t):
        rng = np.random.default_rng(t)
        p = ep.true_p[t]
        z = rng.normal(0, 1, (self.K, len(p)))
        # Spread shrinks near 0 and 1 so that clipping does not move the mean.
        return np.clip(p + self.sd * 4 * p * (1 - p) * np.clip(z - z.mean(0), -1.6, 1.6), 0, 1), 1.0


def run_backtest(episodes: list[Episode], forecaster, cfg: StrategyConfig | None = None,
                 cash: float = 10_000.0, every: int = 8, limits: RiskLimits | None = None) -> dict:
    cfg = cfg or StrategyConfig()
    eps = sorted(episodes, key=lambda e: e.start_ts)
    dt = eps[0].dt
    t0 = eps[0].start_ts
    offs = [int(round((e.start_ts - t0) / dt)) for e in eps]
    where = {m.market_id: (e, o, i) for e, o in zip(eps, offs) for i, m in enumerate(e.metas)}
    now = {"k": 0}

    def book_of(mid):
        e, o, i = where[mid]
        t = now["k"] - o
        return e.book(t, i) if 0 <= t < e.T else None

    acct = MockPaperAdapter({m.market_id: m for e in eps for m in e.metas}, book_of,
                            lambda: t0 + now["k"] * dt, cash, limits)
    rec: dict[str, list] = {"fair": [], "mid": [], "y": [], "cluster": []}
    solve_ms, active, nxt = [], [], 0
    for k in range(max(o + e.T for e, o in zip(eps, offs)) + 1):
        now["k"] = k
        while nxt < len(eps) and offs[nxt] <= k:
            active.append((eps[nxt], offs[nxt])); nxt += 1
        for e, o in list(active):
            if k - o >= e.T:
                for i, m in enumerate(e.metas):
                    acct.resolve(m.market_id, float(e.outcome[i]))
                active.remove((e, o))
        views = []
        for e, o in active:
            t = k - o
            if t >= W - 1 and (t - W + 1) % every == 0 and t < e.T - 1:
                sc, shrink = forecaster(e, t)
                v = View(e.cluster_id, [m.market_id for m in e.metas], e.mid[t], sc, shrink)
                views.append(v)
                rec["fair"] += v.fair.tolist(); rec["mid"] += e.mid[t].tolist()
                rec["y"] += e.outcome.tolist(); rec["cluster"] += [e.cluster_id] * len(e.outcome)
        if views:
            for order in exits(views, acct, cfg):
                acct.submit(order)
            pl = plan(views, acct, cfg)
            if pl.solution:
                solve_ms.append(pl.solution.ms)
            for order in pl.orders:
                acct.submit(order)
        acct.tick()
    f = forecast_report(rec["fair"], rec["mid"], rec["y"], rec["cluster"])
    a = account_report(acct, len(eps))
    return {"forecast": f, "account": a, "graduation": graduation(f, a),
            "solver": {"method": cfg.solver, "calls": len(solve_ms), "mean_ms": float(np.mean(solve_ms)) if solve_ms else 0},
            "equity_curve": acct.equity_curve[::10], "fills": acct.fills}
