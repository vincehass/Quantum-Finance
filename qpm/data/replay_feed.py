"""Replays episodes into a Hub, faster than real time."""
from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator

import numpy as np

from .hub import Cluster, Hub
from .schema import Book
from .synthetic import Episode, make_episode


def synthetic_stream(seed: int = 7, efficiency: str = "lagged", start_ts: float | None = None) -> Iterator[Episode]:
    """An endless run of synthetic events, one starting every 15 market minutes."""
    rng = np.random.default_rng(seed)
    t0 = start_ts if start_ts is not None else (time.time() // 900) * 900
    i = 0
    while True:
        yield make_episode(rng, i, efficiency, start_ts=t0)
        i += 1


class ReplayFeed:
    """One market bar per `1 / speed` seconds, with quote flicker in between."""

    TICKS = 4

    def __init__(self, hub: Hub, episodes: Iterator[Episode] | list[Episode], speed: float = 1.0,
                 warmup: int = 100, seed: int = 0, label: str = "synthetic replay"):
        self.hub, self.speed, self.label = hub, speed, label
        self._src = iter(episodes)
        self._next = next(self._src, None)
        if self._next is None:
            raise ValueError("nothing to replay")
        self.dt = self._next.dt
        self.now = self._next.start_ts
        self.active: dict[str, Episode] = {}
        self.rng = np.random.default_rng(seed)
        self.warmup = warmup
        self.paused = False
        hub.bar_seconds, hub.clock = self.dt, lambda: self.now
        hub.status.update(feed=label, connected=True, note="Synthetic prices. Not real markets."
                          if "synthetic" in label else "")

    def prime(self) -> None:
        for _ in range(self.warmup):
            self.step()
        self.hub.resolved.clear()

    def step(self) -> bool:
        """Advance one bar. False once every episode has finished."""
        h = self.hub
        while self._next is not None and self._next.start_ts <= self.now + 1e-6:
            e = self._next
            self.active[e.cluster_id] = e
            h.add_cluster(Cluster(e.cluster_id, e.title or f"{e.category.title()} event {e.cluster_id}", e.category,
                                  [m.market_id for m in e.metas], e.start_ts + e.T * e.dt,
                                  [e.start_ts + c * e.dt for c in e.catalysts], source=self.label), e.metas)
            self._next = next(self._src, None)
        for cid, e in list(self.active.items()):
            t = int(round((self.now - e.start_ts) / e.dt))
            if t >= e.T:
                for i, m in enumerate(e.metas):
                    m.resolution_status = "resolved"
                    h.resolve(m.market_id, float(e.outcome[i]))
                del self.active[cid]
                continue
            for i, m in enumerate(e.metas):
                h.on_book(m.market_id, e.book(t, i))
                self._trade(e, t, i, 0.5)
            h._volume.update({m.market_id: e.volume[t, i] for i, m in enumerate(e.metas)})
            h.close_bar(cid)
            c = h.clusters[cid]
            c.period = f"T-{e.T - t} bars"
        self.now += self.dt
        return bool(self.active) or self._next is not None

    def _trade(self, e: Episode, t: int, i: int, p: float) -> None:
        if self.rng.random() < p:
            b = self.hub.books[e.metas[i].market_id]
            buy = self.rng.random() < 0.5 + 0.4 * e.imbalance[t, i]
            px = b.best_ask if buy else b.best_bid
            if px is not None:
                self.hub.on_trade(e.metas[i].market_id, px, float(np.round(self.rng.exponential(120) + 5)),
                                  "BUY" if buy else "SELL", self.now)

    def flicker(self) -> None:
        """Displayed sizes move inside a bar; prices and the book clock do not."""
        for e in self.active.values():
            t = min(int((self.now - self.dt - e.start_ts) / e.dt + 0.5), e.T - 1)
            for i, m in enumerate(e.metas):
                b = self.hub.books.get(m.market_id)
                if b is None or self.rng.random() > 0.25:
                    continue
                j = lambda lv: [(p, round(s * f, 1)) for (p, s), f in zip(lv, self.rng.uniform(.9, 1.1, len(lv)))]
                self.hub.on_book(m.market_id, Book(j(b.bids), j(b.asks), b.ts, b.last_trade))
                self._trade(e, t, i, 0.3)

    async def run(self) -> None:
        wait = 1 / self.speed / self.TICKS
        while True:
            t0 = time.perf_counter()
            if not self.paused:
                if not self.step():
                    self.hub.status.update(connected=False, note="Replay finished.")
                    return
                for _ in range(self.TICKS - 1):
                    await asyncio.sleep(wait)
                    self.flicker()
            await asyncio.sleep(wait)
            self.hub.status["latency_ms"] = round(max((time.perf_counter() - t0 - wait * self.TICKS) * 1000, 0), 1)
