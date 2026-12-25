"""Order types, book walking and the ExecutionAdapter boundary.

Strategy code only ever sees `ExecutionAdapter`. The mock adapter is the only
one that works. The live adapter refuses every call.
"""
from __future__ import annotations

import itertools
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict

from ..data.schema import Book, MarketMeta


def taker_fee(shares: float, price: float, rate: float, exponent: float = 1.0) -> float:
    """Polymarket taker fee in dollars, rounded to 5 decimals. Makers pay nothing."""
    return round(shares * rate * (price * (1 - price)) ** exponent, 5)


@dataclass
class Fill:
    shares: float
    vwap: float
    fee: float
    levels: int
    complete: bool

    @property
    def cost(self) -> float:
        return self.shares * self.vwap + self.fee


def walk_buy(asks, dollars: float, rate: float, limit: float | None = None, exponent: float = 1.0) -> Fill:
    """Spend up to `dollars`, fees included, against the ask ladder."""
    left, shares, notional, fee, used = dollars, 0.0, 0.0, 0.0, 0
    for p, size in asks:
        if (limit is not None and p > limit + 1e-9) or left <= 1e-9:
            break
        per = p + rate * (p * (1 - p)) ** exponent
        q = min(size, left / per)
        shares += q; notional += q * p; fee += taker_fee(q, p, rate, exponent)
        left -= q * per; used += 1
    return Fill(shares, notional / shares if shares else 0.0, fee, used, left <= 1e-6)


def walk_sell(bids, shares: float, rate: float, limit: float | None = None, exponent: float = 1.0) -> Fill:
    left, notional, fee, used = shares, 0.0, 0.0, 0
    for p, size in bids:
        if (limit is not None and p < limit - 1e-9) or left <= 1e-9:
            break
        q = min(size, left)
        notional += q * p; fee += taker_fee(q, p, rate, exponent)
        left -= q; used += 1
    done = shares - left
    return Fill(done, notional / done if done else 0.0, fee, used, left <= 1e-6)


@dataclass
class Order:
    market_id: str
    side: str                       # outcome: YES or NO
    action: str                     # BUY or SELL
    kind: str = "MARKET"            # MARKET or LIMIT
    tif: str = "FAK"                # GTC, FOK, FAK
    dollars: float = 0.0            # for BUY
    shares: float = 0.0             # for SELL
    limit: float | None = None
    post_only: bool = False
    order_id: str = ""
    status: str = "new"
    filled: float = 0.0
    ts: float = 0.0
    tag: str = "manual"
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class OrderRejected(ValueError):
    pass


def validate(o: Order) -> None:
    if o.side not in ("YES", "NO") or o.action not in ("BUY", "SELL"):
        raise OrderRejected("side must be YES or NO, and action BUY or SELL")
    if o.kind not in ("MARKET", "LIMIT") or o.tif not in ("GTC", "FOK", "FAK"):
        raise OrderRejected("unsupported order type")
    amount = o.dollars if o.action == "BUY" else o.shares
    if not amount > 0 or amount == float("inf"):
        raise OrderRejected("order size must be positive")
    if o.kind == "LIMIT" and (o.limit is None or not 0 < o.limit < 1):
        raise OrderRejected("a limit price between 0 and 1 is required")
    if o.kind == "MARKET" and (o.post_only or o.tif == "GTC"):
        raise OrderRejected("market orders are FOK or FAK and cannot be post-only")
    if o.post_only and o.tif != "GTC":
        raise OrderRejected("post-only orders must be GTC")


class ExecutionAdapter(ABC):
    """What a strategy may do. Implementations own balances and matching."""

    name: str
    live: bool

    @abstractmethod
    def submit(self, order: Order) -> Order: ...

    @abstractmethod
    def cancel(self, order_id: str) -> bool: ...

    @abstractmethod
    def cancel_all(self) -> int: ...


class LiveTradingDisabled(RuntimeError):
    pass


class PolymarketLiveAdapter(ExecutionAdapter):
    """Placeholder for live trading. It cannot send an order.

    When live trading is approved, this class will wrap the official SDK's
    secure client, which handles EIP-712 order signing, L2 (HMAC) credentials,
    protocol v1/v2 exchange selection and gasless approvals. Work still to do:

    1. Credentials from a vault or the environment variables below only.
    2. pUSD balance and exchange approval checks before the first order.
    3. Geoblock check at start-up.
    4. User-stream reconciliation of fills, and resolution/redeem sync.
    5. The same `RiskLimits` in front of it as the mock adapter.
    """

    name, live = "polymarket-live", True
    ENV = ("POLYMARKET_PRIVATE_KEY", "POLYMARKET_API_KEY", "POLYMARKET_API_SECRET", "POLYMARKET_API_PASSPHRASE")

    @classmethod
    def credentials_present(cls) -> bool:
        return all(os.environ.get(k) for k in cls.ENV)

    def _refuse(self, *_):
        raise LiveTradingDisabled("Live trading is not implemented. This build trades mock money only.")

    submit = cancel = cancel_all = _refuse  # type: ignore[assignment]


_ids = itertools.count(1)


def next_id() -> str:
    return f"MOCK-{next(_ids):06d}"
