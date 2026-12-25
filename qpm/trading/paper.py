"""Mock-money account: cash, positions, resting orders, risk checks."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Callable

from ..data.schema import Book, MarketMeta
from .execution import (ExecutionAdapter, Order, OrderRejected, next_id, taker_fee, validate, walk_buy, walk_sell)


@dataclass
class RiskLimits:
    max_market_fraction: float = 0.08     # cost basis in one market / equity
    max_cluster_fraction: float = 0.20    # cost basis in one linked group / equity
    max_gross_fraction: float = 0.60
    max_drawdown: float = 0.25            # breaker: stop opening positions
    max_daily_loss: float = 0.10
    min_price: float = 0.02               # no lottery tickets either way
    max_price: float = 0.98


@dataclass
class Position:
    market_id: str
    side: str
    shares: float = 0.0
    cost: float = 0.0          # dollars paid including fees
    opened: float = 0.0
    entry_fair: float | None = None

    @property
    def avg(self) -> float:
        return self.cost / self.shares if self.shares else 0.0


class MockPaperAdapter(ExecutionAdapter):
    """Matches against the book returned by `book_of`, never against a mid.

    Displayed size consumed by our own takers stays consumed until that
    market's book timestamp changes, so orders cannot refill the same quote.
    Resting orders fill only when the opposite quote trades through the limit,
    which is conservative because queue position is unknown.
    """

    name, live = "mock-paper", False

    def __init__(self, metas: dict[str, MarketMeta], book_of: Callable[[str], Book | None],
                 clock: Callable[[], float], cash: float = 10_000.0, limits: RiskLimits | None = None):
        self.metas, self.book_of, self.clock = metas, book_of, clock
        self.start_cash = self.cash = float(cash)
        self.limits = limits or RiskLimits()
        self.positions: dict[tuple[str, str], Position] = {}
        self.open_orders: dict[str, Order] = {}
        self.fills: list[dict] = []
        self.closed: list[dict] = []
        self.killed = False
        self.realized = 0.0
        self.fees_paid = 0.0
        self.turnover = 0.0
        self.peak = self.day_start = float(cash)
        self.day = int(clock() // 86400)
        self.equity_curve: list[tuple[float, float]] = []
        self._used: dict[tuple[str, str, str], tuple[float, dict[float, float]]] = {}

    # ------------------------------------------------------------- valuation
    def ladder(self, market_id: str, side: str) -> Book | None:
        b = self.book_of(market_id)
        return None if b is None else (b if side == "YES" else b.no_side())

    def mark(self, pos: Position) -> float:
        """Value at the best bid: what the position could be sold for now."""
        b = self.ladder(pos.market_id, pos.side)
        return pos.shares * ((b.best_bid or 0.0) if b else pos.avg)

    def reserved(self) -> float:
        return sum(o.dollars - o.filled for o in self.open_orders.values() if o.action == "BUY")

    def equity(self) -> float:
        return self.cash + sum(self.mark(p) for p in self.positions.values())

    def exposure(self, cluster: str | None = None, market: str | None = None) -> float:
        tot = 0.0
        for p in self.positions.values():
            if (cluster is None or self.metas[p.market_id].cluster_id == cluster) and (market is None or p.market_id == market):
                tot += p.cost
        for o in self.open_orders.values():
            if o.action == "BUY" and (cluster is None or self.metas[o.market_id].cluster_id == cluster) and (market is None or o.market_id == market):
                tot += o.dollars - o.filled
        return tot

    def breaker(self) -> str | None:
        eq = self.equity()
        if self.killed:
            return "kill switch is on"
        if eq < self.peak * (1 - self.limits.max_drawdown):
            return "max drawdown reached"
        if eq < self.day_start * (1 - self.limits.max_daily_loss):
            return "daily loss limit reached"
        return None

    def headroom(self, market_id: str) -> float:
        """Dollars that may still be spent on a market under every limit."""
        if self.breaker():
            return 0.0
        eq, L, m = self.equity(), self.limits, self.metas[market_id]
        return max(0.0, min(L.max_market_fraction * eq - self.exposure(market=market_id),
                            L.max_cluster_fraction * eq - self.exposure(cluster=m.cluster_id),
                            L.max_gross_fraction * eq - self.exposure(),
                            self.cash - self.reserved()))

    # ---------------------------------------------------------------- orders
    def _levels(self, market_id: str, side: str, which: str):
        b = self.ladder(market_id, side)
        if b is None:
            return []
        ts, used = self._used.get((market_id, side, which), (None, {}))
        lv = b.asks if which == "asks" else b.bids
        if ts != b.ts:
            return lv
        return [(p, s - used.get(p, 0.0)) for p, s in lv if s - used.get(p, 0.0) > 1e-9]

    def _consume(self, market_id, side, which, shares):
        b = self.ladder(market_id, side)
        key = (market_id, side, which)
        ts, used = self._used.get(key, (None, {}))
        if ts != b.ts:
            used = {}
        for p, s in (b.asks if which == "asks" else b.bids):
            take = min(shares, s - used.get(p, 0.0))
            if take > 0:
                used[p] = used.get(p, 0.0) + take
                shares -= take
            if shares <= 1e-9:
                break
        self._used[key] = (b.ts, used)

    def submit(self, o: Order) -> Order:
        o.order_id, o.ts = next_id(), self.clock()
        try:
            validate(o)
            meta = self.metas.get(o.market_id)
            if meta is None:
                raise OrderRejected("unknown market")
            if self.ladder(o.market_id, o.side) is None:
                raise OrderRejected("no order book")
            if o.action == "BUY":
                why = self.breaker()
                if why:
                    raise OrderRejected(why)
                room = self.headroom(o.market_id)
                if o.dollars > room + 1e-6:
                    raise OrderRejected(f"risk limit: at most ${room:.2f} more in this market")
                if o.limit is not None and not self.limits.min_price <= o.limit <= self.limits.max_price:
                    raise OrderRejected("price outside the allowed range")
            else:
                pos = self.positions.get((o.market_id, o.side))
                resting = sum(x.shares - x.filled for x in self.open_orders.values()
                              if x.action == "SELL" and (x.market_id, x.side) == (o.market_id, o.side))
                if pos is None or o.shares > pos.shares - resting + 1e-6:
                    raise OrderRejected("not enough shares to sell")
            self._execute(o, meta)
        except OrderRejected as exc:
            o.status, o.reason = "rejected", str(exc)
        return o

    def _execute(self, o: Order, meta: MarketMeta) -> None:
        limit = o.limit if o.kind == "LIMIT" else None
        buy = o.action == "BUY"
        which = "asks" if buy else "bids"
        lv = self._levels(o.market_id, o.side, which)
        if buy:
            if lv and not self.limits.min_price <= lv[0][0] <= self.limits.max_price:
                raise OrderRejected("price outside the allowed range")
            f = walk_buy(lv, o.dollars, meta.fee_rate, limit, meta.fee_exponent)
        else:
            f = walk_sell(lv, o.shares, meta.fee_rate, limit, meta.fee_exponent)
        if o.post_only:
            if f.shares > 0:
                raise OrderRejected("post-only order would cross the book")
            o.status = "open"
            self.open_orders[o.order_id] = o
            return
        if o.tif == "FOK" and not f.complete:
            raise OrderRejected("not enough depth to fill completely (FOK)")
        if f.shares <= 0 and o.tif != "GTC":
            raise OrderRejected("no liquidity at an acceptable price")
        if f.shares > 0:
            self._consume(o.market_id, o.side, which, f.shares)
            self._book_fill(o, f.shares, f.vwap, f.fee, "taker")
        if f.complete:
            o.status = "filled"
        elif o.tif == "GTC":
            o.status = "open"
            self.open_orders[o.order_id] = o
        else:
            o.status = "partial"

    def _book_fill(self, o: Order, shares: float, price: float, fee: float, liquidity: str) -> None:
        key = (o.market_id, o.side)
        now = self.clock()
        if o.action == "BUY":
            spent = shares * price + fee
            p = self.positions.setdefault(key, Position(o.market_id, o.side, opened=now))
            p.shares += shares; p.cost += spent
            self.cash -= spent
            o.filled += spent
            pnl = 0.0
        else:
            p = self.positions[key]
            basis = p.avg * shares
            got = shares * price - fee
            pnl = got - basis
            self.realized += pnl; self.cash += got
            p.shares -= shares; p.cost -= basis
            o.filled += shares
            self._closed(p, shares, basis, got, now, "sold")
            if p.shares <= 1e-6:
                del self.positions[key]
        self.fees_paid += fee
        self.turnover += shares * price
        self.fills.append({"ts": now, "order_id": o.order_id, "market_id": o.market_id, "side": o.side,
                           "action": o.action, "shares": shares, "price": price, "fee": fee,
                           "liquidity": liquidity, "pnl": pnl, "tag": o.tag})

    def _closed(self, p: Position, shares, basis, got, now, how):
        m = self.metas[p.market_id]
        self.closed.append({"ts": now, "market_id": p.market_id, "cluster_id": m.cluster_id, "side": p.side,
                            "category": m.category, "shares": shares, "cost": basis, "proceeds": got,
                            "pnl": got - basis, "how": how})

    def cancel(self, order_id: str) -> bool:
        o = self.open_orders.pop(order_id, None)
        if o:
            o.status = "cancelled"
        return o is not None

    def cancel_all(self) -> int:
        n = len(self.open_orders)
        for i in list(self.open_orders):
            self.cancel(i)
        return n

    def kill(self) -> int:
        """Cancel everything and block new buys. Positions are left alone."""
        self.killed = True
        return self.cancel_all()

    def rearm(self) -> None:
        self.killed = False

    # ---------------------------------------------------------------- events
    def on_book(self, market_id: str) -> None:
        """Fill resting orders whose limit the market has traded through."""
        for o in [x for x in self.open_orders.values() if x.market_id == market_id]:
            b = self.ladder(market_id, o.side)
            if b is None:
                continue
            if o.action == "BUY" and b.best_ask is not None and b.best_ask < o.limit - 1e-9:
                self._book_fill(o, (o.dollars - o.filled) / o.limit, o.limit, 0.0, "maker")
            elif o.action == "SELL" and b.best_bid is not None and b.best_bid > o.limit + 1e-9:
                self._book_fill(o, o.shares - o.filled, o.limit, 0.0, "maker")
            else:
                continue
            o.status = "filled"
            self.open_orders.pop(o.order_id, None)

    def resolve(self, market_id: str, yes_payout: float) -> None:
        """Settle at $1 per winning share. Fractional payouts are allowed."""
        for o in [x for x in self.open_orders.values() if x.market_id == market_id]:
            self.cancel(o.order_id)
        for side, pay in (("YES", yes_payout), ("NO", 1 - yes_payout)):
            p = self.positions.pop((market_id, side), None)
            if p:
                got = p.shares * pay
                self.cash += got
                self.realized += got - p.cost
                self._closed(p, p.shares, p.cost, got, self.clock(), "resolved")

    def tick(self) -> float:
        """Record equity. Call once per step after books and resolutions."""
        now, eq = self.clock(), self.equity()
        day = int(now // 86400)
        if day != self.day:
            self.day, self.day_start = day, eq
        self.peak = max(self.peak, eq)
        self.equity_curve.append((now, eq))
        return eq

    def snapshot(self) -> dict:
        rows = []
        for p in self.positions.values():
            m, v = self.metas[p.market_id], self.mark(p)
            rows.append(asdict(p) | {"avg": p.avg, "ticker": m.ticker, "question": m.question, "cluster_id": m.cluster_id,
                                     "value": v, "unrealized": v - p.cost, "mark": v / p.shares if p.shares else 0})
        eq = self.equity()
        return {"cash": self.cash, "equity": eq, "start": self.start_cash, "realized": self.realized,
                "unrealized": sum(r["unrealized"] for r in rows), "fees": self.fees_paid, "turnover": self.turnover,
                "drawdown": 1 - eq / self.peak if self.peak else 0, "gross": self.exposure(), "breaker": self.breaker(),
                "killed": self.killed, "limits": asdict(self.limits), "positions": rows,
                "orders": [o.to_dict() for o in self.open_orders.values()]}
