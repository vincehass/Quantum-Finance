"""Venue-neutral records shared by the live feed, the recorder and the replay."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

CATEGORIES = ("sports", "politics", "macro", "multi")

# Fallback taker rates for fee = shares * rate * p * (1 - p). Polymarket
# publishes a `feeSchedule` on each market and that always wins; these apply
# only when it is missing. Polymarket's two public fee pages disagree for some
# categories (politics and economics), so the higher figure is used here.
DEFAULT_TAKER_RATE = {"sports": 0.05, "politics": 0.05, "macro": 0.05, "multi": 0.05,
                      "crypto": 0.07, "other": 0.05}


@dataclass
class MarketMeta:
    market_id: str
    ticker: str
    question: str
    category: str
    cluster_id: str
    yes_asset: str            # positionId on protocol v2, clobTokenId on v1
    no_asset: str
    protocol: str = "v1"
    condition_id: str = ""
    end_ts: float = 0.0
    tick_size: float = 0.01
    min_size: float = 5.0
    fee_rate: float = 0.05
    fee_exponent: float = 1.0
    neg_risk: bool = False
    rules: str = ""
    resolution_status: str = ""
    volume: float = 0.0
    open_interest: float = 0.0
    slug: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Book:
    """YES-side ladder. Bids are best (highest) first, asks best (lowest) first."""
    bids: list[tuple[float, float]] = field(default_factory=list)
    asks: list[tuple[float, float]] = field(default_factory=list)
    ts: float = 0.0
    last_trade: float | None = None

    @property
    def best_bid(self) -> float | None:
        return self.bids[0][0] if self.bids else None

    @property
    def best_ask(self) -> float | None:
        return self.asks[0][0] if self.asks else None

    @property
    def spread(self) -> float | None:
        if not self.bids or not self.asks:
            return None
        return self.asks[0][0] - self.bids[0][0]

    @property
    def mid(self) -> float | None:
        """Displayed probability: midpoint, or last trade when spread > $0.10."""
        s = self.spread
        if s is None or s > 0.10 + 1e-9:
            if self.last_trade is not None:
                return self.last_trade
            if s is None:
                return self.best_bid if self.bids else self.best_ask
        return 0.5 * (self.bids[0][0] + self.asks[0][0])

    def imbalance(self, levels: int = 5) -> float:
        b = sum(s for _, s in self.bids[:levels])
        a = sum(s for _, s in self.asks[:levels])
        return (b - a) / (a + b) if a + b > 0 else 0.0

    def no_side(self) -> "Book":
        """The complementary NO ladder: buying NO at 1-p equals selling YES at p."""
        last = None if self.last_trade is None else 1 - self.last_trade
        return Book(bids=[(round(1 - p, 6), s) for p, s in self.asks],
                    asks=[(round(1 - p, 6), s) for p, s in self.bids],
                    ts=self.ts, last_trade=last)
