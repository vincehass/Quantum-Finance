"""In-memory market state. Feeds write to it; the engine and the UI read it.

The same class sits behind the live feed and the replay, so a model never knows
which one it is looking at.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .features import W
from .schema import Book, MarketMeta

MODEL_MARKETS = 4


@dataclass
class Cluster:
    """Markets that belong to one event."""
    cluster_id: str
    title: str
    category: str
    markets: list[str]                 # market ids; the first four feed the model
    end_ts: float = 0.0
    catalysts: list[float] = field(default_factory=list)   # scheduled times
    score: str = ""
    period: str = ""
    source: str = "synthetic"

    @property
    def forecastable(self) -> bool:
        return len(self.markets) >= MODEL_MARKETS


class Hub:
    def __init__(self, bar_seconds: float = 60.0, keep: int = 720, clock=time.time):
        self.bar_seconds, self.keep, self.clock = bar_seconds, keep, clock
        self.clusters: dict[str, Cluster] = {}
        self.metas: dict[str, MarketMeta] = {}
        self.books: dict[str, Book] = {}
        self.trades: deque[dict] = deque(maxlen=2000)
        self.trade_count = 0
        self.bars: dict[str, deque] = {}
        self._volume: dict[str, float] = {}
        self.dirty: set[str] = set()          # markets with a new book since last drain
        self.resolved: list[tuple[str, float]] = []
        self.status: dict = {"feed": "starting", "connected": False, "last_event": 0.0, "latency_ms": None,
                             "dropped": 0, "rate_limit_warning": False, "note": ""}
        self.version = 0                      # bumps when the catalogue changes

    def add_cluster(self, c: Cluster, metas: list[MarketMeta]) -> None:
        self.clusters[c.cluster_id] = c
        for m in metas:
            self.metas[m.market_id] = m
        self.bars.setdefault(c.cluster_id, deque(maxlen=self.keep))
        self.version += 1

    def drop_cluster(self, cid: str) -> None:
        c = self.clusters.pop(cid, None)
        self.bars.pop(cid, None)
        for m in c.markets if c else []:
            self.books.pop(m, None)
        self.version += 1

    def on_book(self, market_id: str, book: Book) -> None:
        self.books[market_id] = book
        self.dirty.add(market_id)
        self.status["last_event"] = time.time()

    def on_trade(self, market_id: str, price: float, size: float, side: str, ts: float) -> None:
        self.trade_count += 1
        self.trades.append({"seq": self.trade_count, "market_id": market_id, "price": price, "size": size, "side": side, "ts": ts})
        self._volume[market_id] = self._volume.get(market_id, 0.0) + size
        if market_id in self.metas:
            self.metas[market_id].volume += size

    def resolve(self, market_id: str, yes_payout: float) -> None:
        self.resolved.append((market_id, float(yes_payout)))

    def close_bar(self, cid: str) -> bool:
        """Append one bar. Skipped while any of the model's markets has no quote."""
        c = self.clusters[cid]
        mk = c.markets[:MODEL_MARKETS]
        books = [self.books.get(m) for m in mk]
        mids = [b.mid if b else None for b in books]
        if any(x is None for x in mids):
            return False
        self.push_bar(cid, np.array(mids), np.array([b.spread if b.spread is not None else 0.1 for b in books]),
                      np.array([b.imbalance() for b in books]), np.array([self._volume.pop(m, 0.0) for m in mk]))
        return True

    def push_bar(self, cid, mid, spread, imbalance, volume, ts: float | None = None) -> None:
        self.bars[cid].append((self.clock() if ts is None else ts, mid, spread, imbalance, volume))

    def clocks(self, c: Cluster, ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bars to resolution and to the next scheduled catalyst."""
        ttr = np.maximum((c.end_ts - ts) / self.bar_seconds, 0.0)
        ttc = np.array([min([(k - t) / self.bar_seconds for k in c.catalysts if k > t + 1e-6], default=np.inf)
                        for t in ts])
        return ttr, ttc

    def context(self, cid: str) -> dict | None:
        """The model's input, or None until W bars exist."""
        c = self.clusters.get(cid)
        rows = list(self.bars.get(cid, ()))[-W:]
        if c is None or not c.forecastable or len(rows) < W:
            return None
        ts, mid, spread, imb, vol = (np.array(x) for x in zip(*rows))
        ttr, ttc = self.clocks(c, ts)
        return {"mid": mid, "spread": spread, "imbalance": imb, "volume": vol, "ttr": ttr, "ttc": ttc,
                "category": c.category, "ts": float(ts[-1])}

    def history(self, cid: str, n: int = 96) -> dict:
        rows = list(self.bars.get(cid, ()))[-n:]
        return {"ts": [r[0] for r in rows], "mid": [r[1].tolist() for r in rows]}
