"""From sampled scenarios to orders. Used unchanged by replay and live paper."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..alloc.problem import SIZES, Candidate, Problem, build_problem, payoff_covariance
from ..alloc.solvers import Solution, solve
from ..alloc.walks import qsw_weights
from .execution import Order, walk_buy
from .paper import MockPaperAdapter


@dataclass
class StrategyConfig:
    ticket_fraction: float = 0.01     # one ticket, as a share of equity
    min_edge: float = 0.01            # dollars per share after spread and fees
    exit_margin: float = 0.01
    risk_aversion: float = 2.0        # 1 = full Kelly, 2 = half Kelly
    max_candidates: int = 4           # 4 candidates x 3 sizes = 12 qubits
    solver: str = "exact"
    solver_kw: dict = field(default_factory=dict)


@dataclass
class View:
    """The model's opinion on one cluster at one moment."""
    cluster_id: str
    markets: list[str]
    mid: np.ndarray          # (M,)
    scenarios: np.ndarray    # (K, M) YES probabilities at the horizon, raw
    shrink: float

    @property
    def fair(self) -> np.ndarray:
        """Market price plus the believable part of the predicted drift."""
        return np.clip(self.mid + self.shrink * (self.scenarios.mean(0) - self.mid), 0.001, 0.999)

    @property
    def believed(self) -> np.ndarray:
        """Scenarios re-centred on `fair`, keeping their shape and correlation."""
        return np.clip(self.scenarios - self.scenarios.mean(0) + self.fair, 0, 1)


def candidates(views: list[View], acct: MockPaperAdapter, cfg: StrategyConfig) -> list[Candidate]:
    ticket = cfg.ticket_fraction * acct.equity()
    out = []
    for v in views:
        fair, sc = v.fair, v.believed
        for m, mid in enumerate(v.markets):
            for side in ("YES", "NO"):
                f = fair[m] if side == "YES" else 1 - fair[m]
                book = acct.ladder(mid, side)
                if book is None or not book.asks:
                    continue
                if not acct.limits.min_price <= book.best_ask <= acct.limits.max_price:
                    continue
                meta = acct.metas[mid]
                fills = [walk_buy(book.asks, s * ticket, meta.fee_rate, None, meta.fee_exponent) for s in SIZES]
                if not fills[0].complete:
                    continue
                costs = [x.cost / x.shares if x.complete else 1e3 for x in fills]
                edge = f - costs[0]
                if edge < cfg.min_edge or acct.headroom(mid) < ticket:
                    continue
                out.append(Candidate(mid, side, costs, f, sc[:, m] if side == "YES" else 1 - sc[:, m],
                                     {"edge": edge, "cluster": v.cluster_id, "ask": book.best_ask}))
    out.sort(key=lambda c: -c.meta["edge"] / c.unit_cost[0])
    return out[:cfg.max_candidates]


@dataclass
class Plan:
    candidates: list[Candidate]
    problem: Problem | None
    solution: Solution | None
    qsw: np.ndarray | None
    orders: list[Order]

    def to_dict(self) -> dict:
        rows = []
        for i, c in enumerate(self.candidates):
            rows.append({"market_id": c.market, "side": c.side, "fair": c.fair, "cost": c.unit_cost[0],
                         "edge": c.meta["edge"], "tickets": self.solution.tickets[i],
                         "qsw_weight": float(self.qsw[i])})
        s = self.solution
        return {"rows": rows, "orders": [o.to_dict() for o in self.orders],
                "solution": None if s is None else {"method": s.method, "objective": s.objective, "ms": s.ms,
                                                    "bits": s.bits, "info": s.info}}


def plan(views: list[View], acct: MockPaperAdapter, cfg: StrategyConfig) -> Plan:
    """Build the QUBO, solve it, and clamp the result to the risk limits."""
    cands = candidates(views, acct, cfg)
    if not cands:
        return Plan([], None, None, None, [])
    prob = build_problem(cands, cfg.risk_aversion, cfg.ticket_fraction)
    kw = dict(cfg.solver_kw)
    if cfg.solver == "qsw":
        sol = solve(prob, "exact")
    else:
        sol = solve(prob, cfg.solver, **kw)
    unit = np.array([1 / c.unit_cost[0] for c in cands])
    mean = np.array([c.fair / c.unit_cost[0] - 1 for c in cands])
    qsw = qsw_weights(mean, payoff_covariance(cands) * np.outer(unit, unit))
    tickets = np.asarray(sol.tickets, float)
    if cfg.solver == "qsw":     # same capital as the QUBO optimum, spread by the walk
        tickets = qsw * tickets.sum()
    ticket = cfg.ticket_fraction * acct.equity()
    spent: dict[str, float] = {}
    orders = []
    for c, t in zip(cands, tickets):
        cl = c.meta["cluster"]
        L, eq = acct.limits, acct.equity()
        room = min(acct.headroom(c.market), L.max_cluster_fraction * eq - acct.exposure(cluster=cl) - spent.get(cl, 0.0),
                   L.max_gross_fraction * eq - acct.exposure() - sum(spent.values()))
        d = min(t * ticket, room)
        if d < min(1.0, ticket):
            continue
        spent[cl] = spent.get(cl, 0.0) + d
        # Never pay more than fair value, whatever the book does meanwhile.
        limit = np.floor((c.fair - 1e-9) * 100) / 100
        orders.append(Order(c.market, c.side, "BUY", "LIMIT", "FAK", dollars=float(d), limit=float(limit), tag="model"))
    return Plan(cands, prob, sol, qsw, orders)


def exits(views: list[View], acct: MockPaperAdapter, cfg: StrategyConfig) -> list[Order]:
    """Sell when the bid, net of fees, pays more than fair value."""
    fair = {m: v.fair[i] for v in views for i, m in enumerate(v.markets)}
    out = []
    for p in acct.positions.values():
        if p.market_id not in fair:
            continue
        b, meta = acct.ladder(p.market_id, p.side), acct.metas[p.market_id]
        if b is None or b.best_bid is None:
            continue
        f = fair[p.market_id] if p.side == "YES" else 1 - fair[p.market_id]
        net = b.best_bid - meta.fee_rate * (b.best_bid * (1 - b.best_bid)) ** meta.fee_exponent
        if net > f + cfg.exit_margin:
            out.append(Order(p.market_id, p.side, "SELL", "LIMIT", "FAK", shares=p.shares,
                             limit=b.best_bid, tag="model"))
    return out
