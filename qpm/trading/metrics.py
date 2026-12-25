"""Forecast quality and account performance."""
from __future__ import annotations

import numpy as np


def brier(p, y) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def log_loss(p, y) -> float:
    p, y = np.clip(p, 1e-4, 1 - 1e-4), np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece(p, y, bins: int = 10) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in np.unique(b)))


def forecast_report(fair, mid, outcome, cluster, seed: int = 0) -> dict:
    """Model versus market. The interval resamples whole events."""
    fair, mid, y = map(np.asarray, (fair, mid, outcome))
    diff = (mid - y) ** 2 - (fair - y) ** 2
    _, inv = np.unique(cluster, return_inverse=True)
    num, cnt = np.bincount(inv, diff), np.bincount(inv)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(cnt), (2000, len(cnt)))
    boot = num[i].sum(1) / cnt[i].sum(1)
    return {"n": len(y), "events": len(cnt), "brier_model": brier(fair, y), "brier_market": brier(mid, y),
            "brier_gain": float(diff.mean()), "brier_gain_ci": np.quantile(boot, [.025, .975]).tolist(),
            "log_loss_model": log_loss(fair, y), "log_loss_market": log_loss(mid, y),
            "ece_model": ece(fair, y), "ece_market": ece(mid, y)}


def account_report(acct, n_events: int, seed: int = 0) -> dict:
    ts, eq = np.array(acct.equity_curve).T if acct.equity_curve else (np.zeros(1), np.array([acct.start_cash]))
    peak = np.maximum.accumulate(eq)
    # Hourly returns, annualised with 24 x 365 hours.
    hourly = eq[np.r_[0, np.flatnonzero(np.diff(ts // 3600)) + 1]]
    r = np.diff(hourly) / hourly[:-1] if len(hourly) > 2 else np.zeros(1)
    ann = np.sqrt(24 * 365)
    down = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
    by_event: dict[str, float] = {}
    cats: dict[str, list[float]] = {}
    for c in acct.closed:
        by_event[c["cluster_id"]] = by_event.get(c["cluster_id"], 0.0) + c["pnl"]
        cats.setdefault(c["category"], []).append(c["pnl"])
    pnl = np.array(list(by_event.values()) + [0.0] * max(n_events - len(by_event), 0))
    rng = np.random.default_rng(seed)
    boot = pnl[rng.integers(0, len(pnl), (4000, len(pnl)))].sum(1) if len(pnl) else np.zeros(1)
    return {"start": acct.start_cash, "final": float(eq[-1]), "return": float(eq[-1] / acct.start_cash - 1),
            "pnl": float(eq[-1] - acct.start_cash), "pnl_ci": np.quantile(boot, [.025, .975]).tolist(),
            "pnl_t": float(pnl.mean() / (pnl.std(ddof=1) / np.sqrt(len(pnl)))) if pnl.std() > 0 else 0.0,
            "sharpe": float(r.mean() / r.std() * ann) if r.std() > 0 else 0.0,
            "sortino": float(r.mean() / down * ann) if down > 0 else 0.0,
            "max_drawdown": float((1 - eq / peak).max()), "fees": acct.fees_paid, "turnover": acct.turnover,
            "trades": len(acct.fills), "events_traded": len(by_event), "events": n_events,
            "win_rate": float(np.mean([c["pnl"] > 0 for c in acct.closed])) if acct.closed else 0.0,
            "by_category": {k: {"pnl": float(np.sum(v)), "win_rate": float(np.mean(np.array(v) > 0)), "n": len(v)}
                            for k, v in sorted(cats.items())}}


GATES = {
    "events": ("At least 200 resolved events", lambda f, a: f["events"] >= 200),
    "brier": ("Brier gain over the market price, 95% interval above zero", lambda f, a: f["brier_gain_ci"][0] > 0),
    "pnl": ("Mock PnL, 95% interval above zero", lambda f, a: a["pnl_ci"][0] > 0),
    "drawdown": ("Max drawdown below 20%", lambda f, a: a["max_drawdown"] < 0.20),
    "ece": ("Calibration error below 5 points", lambda f, a: f["ece_model"] < 0.05),
}


def graduation(forecast: dict, account: dict) -> dict:
    """Checks to pass on *real* resolved markets before live trading is discussed."""
    checks = {k: {"label": t, "pass": bool(fn(forecast, account))} for k, (t, fn) in GATES.items()}
    return {"checks": checks, "pass": all(c["pass"] for c in checks.values())}
