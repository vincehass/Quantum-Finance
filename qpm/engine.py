"""Feed + models + mock account. Used by the paper trader and by the terminal."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np

from .alloc.walks import JumpWalk
from .data.hub import Hub
from .model.inference import Forecast, forecast
from .model.world_model import WorldModel
from .trading.metrics import account_report, forecast_report, graduation
from .trading.paper import MockPaperAdapter, RiskLimits
from .trading.strategy import Plan, StrategyConfig, exits, plan


class ModelBank:
    """Loaded checkpoints by prior name."""

    def __init__(self, folder: str | Path = "runs", regime: str = "lagged", seed: int = 0):
        self.models: dict[str, WorldModel] = {}
        self.meta: dict[str, dict] = {}
        for f in sorted(Path(folder).glob(f"{regime}_*_s{seed}.pt")):
            name = f.stem[len(regime) + 1:-len(f"_s{seed}")]
            self.models[name], self.meta[name] = WorldModel.load(f)

    @property
    def bar_seconds(self) -> float:
        """Bar length the checkpoints were trained on."""
        return float(next(iter(self.meta.values()), {}).get("bar_seconds", 60.0))

    @property
    def names(self) -> list[str]:
        return list(self.models)

    def default(self) -> str | None:
        return next((n for n in ("entangled-qcbm", "mixture-4", *self.names) if n in self.models), None)


class Engine:
    def __init__(self, hub: Hub, bank: ModelBank, cash: float = 10_000.0, cfg: StrategyConfig | None = None,
                 limits: RiskLimits | None = None, K: int = 256, steps: int = 2, every: int = 4):
        self.hub, self.bank, self.K, self.steps, self.every = hub, bank, K, steps, every
        self.cfg = cfg or StrategyConfig()
        self.active = bank.default()
        self.auto = False
        self.acct = MockPaperAdapter(hub.metas, hub.books.get, lambda: hub.clock(), cash, limits)
        self.latest: dict[str, Forecast] = {}
        self.baseline: dict[str, Forecast] = {}
        self._pending: dict[str, list[tuple[float, float]]] = {}
        self.scored: deque = deque(maxlen=50_000)
        self.settled = 0
        self.infer_ms: deque = deque(maxlen=200)
        self._seen: dict[str, float] = {}
        self._due: dict[str, float] = {}
        self.log: deque[dict] = deque(maxlen=300)
        self.last_plan: Plan | None = None

    def note(self, text: str, level: str = "info") -> None:
        self.log.append({"ts": self.hub.clock(), "level": level, "text": text})

    # ------------------------------------------------------------- forecasts
    def trust(self, name: str, category: str | None = None) -> float:
        """Edge shrinkage measured on synthetic data says nothing about real
        markets, so a synthetic checkpoint may forecast live but not trade. The
        same goes for a kind of market the checkpoint was never trained on."""
        meta = self.bank.meta.get(name, {})
        feed = self.hub.status.get("feed", "")
        if "polymarket" in feed and meta.get("source", "synthetic") != "polymarket":
            return 0.0
        if category and meta.get("categories") and category not in meta["categories"]:
            return 0.0
        return float(self.bank.models[name].edge_shrink)

    def forecast(self, cid: str, name: str | None = None, K: int | None = None, steps: int | None = None) -> Forecast | None:
        name = name or self.active
        ctx = self.hub.context(cid)
        if ctx is None or name not in self.bank.models:
            return None
        t0 = time.perf_counter()
        f = forecast(self.bank.models[name], name, cid, self.hub.clusters[cid].markets, ctx, K or self.K,
                     steps or self.steps, self.trust(name, self.hub.clusters[cid].category))
        self.infer_ms.append((time.perf_counter() - t0) * 1000)
        return f

    def set_model(self, name: str) -> None:
        if name not in self.bank.models:
            raise ValueError(f"no checkpoint for {name}")
        self.active = name
        self.latest.clear(); self._due.clear()

    # ------------------------------------------------------------- main loop
    def settle(self) -> None:
        while self.hub.resolved:
            mid, pay = self.hub.resolved.pop(0)
            self.acct.resolve(mid, pay)
            meta = self.hub.metas.get(mid)
            self.settled += 1
            for fair, mkt in self._pending.pop(mid, []):
                self.scored.append((fair, mkt, pay, meta.cluster_id if meta else mid))
            if meta:
                self.note(f"{meta.ticker} resolved {'YES' if pay == 1 else 'NO' if pay == 0 else pay}")
        for cid, c in list(self.hub.clusters.items()):
            if all(self.hub.metas[m].resolution_status == "resolved" for m in c.markets):
                self.latest.pop(cid, None)
                self.hub.drop_cluster(cid)

    def step(self, limit: int | None = None) -> list[str]:
        """Settle, refresh forecasts whose bar has closed, and trade if AUTO is on.
        Returns the clusters that got a new forecast, at most `limit` per call."""
        self.settle()
        fresh = []
        for cid in list(self.hub.clusters):
            if limit is not None and len(fresh) >= limit:
                break
            bars = self.hub.bars.get(cid)
            if not bars or bars[-1][0] == self._seen.get(cid):
                continue
            self._seen[cid] = ts = bars[-1][0]
            if ts < self._due.get(cid, 0):
                continue
            f = self.forecast(cid)
            if f is None:
                continue
            self._due[cid] = ts + (self.every - 0.5) * self.hub.bar_seconds
            self.latest[cid] = f
            fresh.append(cid)
            for m, fair, mid in zip(f.markets, f.view.fair, f.mid):
                self._pending.setdefault(m, []).append((float(fair), float(mid)))
        for m in list(self.acct.open_orders.values()):
            self.acct.on_book(m.market_id)
        if self.auto and fresh:
            self.trade([self.latest[c].view for c in fresh])
        self.acct.tick()
        return fresh

    def trade(self, views) -> None:
        for o in exits(views, self.acct, self.cfg):
            self._log_order(self.acct.submit(o))
        self.last_plan = plan(views, self.acct, self.cfg)
        for o in self.last_plan.orders:
            self._log_order(self.acct.submit(o))

    def _log_order(self, o) -> None:
        t = self.hub.metas[o.market_id].ticker
        size = f"${o.dollars:.2f}" if o.action == "BUY" else f"{o.shares:.0f} sh"
        self.note(f"{o.action} {o.side} {t} {size} {o.status}{': ' + o.reason if o.reason else ''}",
                  "warn" if o.status == "rejected" else "info")

    def propose(self, clusters: list[str] | None = None, solver: str | None = None, risk_aversion: float | None = None,
                ticket_fraction: float | None = None, max_market_fraction: float | None = None, trust: float | None = None) -> Plan:
        """Solve an allocation without sending anything. `trust` replaces the
        calibrated edge shrinkage, to explore what the raw model would do."""
        cfg = replace(self.cfg, solver=solver or self.cfg.solver,
                      risk_aversion=self.cfg.risk_aversion if risk_aversion is None else risk_aversion,
                      ticket_fraction=self.cfg.ticket_fraction if ticket_fraction is None else ticket_fraction)
        if max_market_fraction is not None:
            self.acct.limits.max_market_fraction = max_market_fraction
        # Forecast again: a stale fair price against a moved book looks like an edge.
        fresh = [self.forecast(c, steps=1) for c in list(self.latest) if not clusters or c in clusters]
        views = [f.view for f in fresh if f is not None]
        if trust is not None:
            views = [replace(v, shrink=float(np.clip(trust, 0, 1))) for v in views]
        return plan(views, self.acct, cfg)

    def tail(self, cid: str, market: str) -> dict | None:
        """Quantum-walk fit to the forecast move of one market: skew and tails."""
        f = self.latest.get(cid)
        if f is None or market not in f.markets:
            return None
        s = f.view.scenarios[:, f.markets.index(market)]
        lg = lambda p: np.log(np.clip(p, .005, .995) / (1 - np.clip(p, .005, .995)))
        w = JumpWalk.fit(lg(s) - lg(f.mid[f.markets.index(market)]), restarts=2)
        return {**w.summary(), "x": w.centers.tolist(), "target": w.target.tolist(), "fitted": w.fitted.tolist()}

    # -------------------------------------------------------------- reports
    def scorecard(self) -> dict:
        a = account_report(self.acct, max(self.settled // 4, 1))
        if len(self.scored) < 8:
            return {"account": a, "forecast": None, "graduation": None, "calibration": []}
        fair, mid, y, cl = zip(*self.scored)
        f = forecast_report(fair, mid, y, cl)
        p, o = np.array(fair), np.array(y)
        k = np.minimum((p * 10).astype(int), 9)
        cal = [{"p": float(p[k == b].mean()), "freq": float(o[k == b].mean()), "n": int((k == b).sum())}
               for b in range(10) if (k == b).any()]
        g = graduation(f, a)
        if "synthetic" in self.hub.status.get("feed", ""):
            g["pass"] = False
            g["note"] = "Synthetic results never count toward live trading."
        return {"account": a, "forecast": f, "graduation": g, "calibration": cal}
