"""Public Polymarket data through the official `polymarket-client` SDK.

Everything here uses `AsyncPublicClient`, which takes no key and cannot trade.
"""
from __future__ import annotations

import asyncio
import re
import time
from datetime import datetime, timezone

from .hub import MODEL_MARKETS, Cluster, Hub
from .schema import DEFAULT_TAKER_RATE, Book, MarketMeta

_TAGS = {
    "sports": ("sports", "nba", "nfl", "mlb", "nhl", "soccer", "games", "tennis", "ufc", "esports", "ncaa"),
    "macro": ("economy", "fed", "fed-rates", "inflation", "macro-indicators", "economic-policy", "finance", "cpi", "jobs"),
    "politics": ("politics", "elections", "us-politics", "global-elections", "congress", "senate", "house"),
}


def _f(x, default=0.0) -> float:
    return default if x is None else float(x)


def _ts(x: datetime | None) -> float:
    if x is None:
        return 0.0
    return (x if x.tzinfo else x.replace(tzinfo=timezone.utc)).timestamp()


def category_of(event) -> str:
    slugs = {(t.slug or "").lower() for t in event.tags}
    if event.sports.game_id is not None or slugs & set(_TAGS["sports"]):
        return "sports"
    if event.trading.neg_risk and len(event.markets) > 2:
        return "multi"            # mutually exclusive outcomes of one question
    for cat in ("macro", "politics"):
        if slugs & set(_TAGS[cat]):
            return cat
    return "other"


def ticker_of(text: str, limit: int = 14) -> str:
    """FED-DECISION-DEC style ticker from a slug."""
    drop = {"will", "the", "of", "in", "a", "an", "be", "by", "to", "on", "for", "and", "vs", "what", "who",
            "which", "how", "many", "price", "next", "winner"}
    words = [w for w in re.split(r"[^A-Za-z0-9]+", text.upper()) if w and w.lower() not in drop]
    out = ""
    for w in words:
        nxt = f"{out}-{w}" if out else w
        if len(nxt) > limit:
            break
        out = nxt
    return out or (words[0][:limit] if words else "EVENT")


def asset_ids(market) -> tuple[str, str] | None:
    """Protocol v2 markets trade positionIds, v1 markets trade clobTokenIds."""
    y, n = market.outcomes.yes, market.outcomes.no
    pick = (y.position_id, n.position_id) if market.version == "v2" else (y.token_id, n.token_id)
    return None if None in pick else (str(pick[0]), str(pick[1]))


def lead_sides(markets) -> tuple[str, str] | None:
    """The two team names in moneyline order, or None when there is no moneyline."""
    for m in markets:
        if (m.sports.sports_market_type or "").lower() == "moneyline":
            y, n = m.outcomes.yes.label, m.outcomes.no.label
            if y and n and y.lower() != "yes":
                return y, n
    return None


def opposes(market, lead: tuple[str, str] | None) -> bool:
    """True when the market quotes the moneyline's other team.

    Spreads are listed for the favourite, who may be either team. Without this,
    the sign of the moneyline-spread correlation is a coin flip between games.
    """
    return lead is not None and (market.outcomes.yes.label, market.outcomes.no.label) == lead[::-1]


def question_of(market, flip: bool = False) -> str:
    """The question from the side we quote: 'Spread: Lakers (-7.5)' becomes 'Spread: 76ers (+7.5)'."""
    q = market.question or ""
    if flip:
        q = q.replace(market.outcomes.yes.label, market.outcomes.no.label)
        q = re.sub(r"\(([+-])(?=\d)", lambda x: "(" + ("+" if x[1] == "-" else "-"), q)
    return q


def meta_of(event, market, category: str, cluster_id: str, ticker: str, settled: bool = False, flip: bool = False) -> MarketMeta | None:
    """`flip` swaps the two tokens, so that YES is the other side of the same contract."""
    ids = asset_ids(market)
    if ids is None or (not settled and (market.state.closed or market.state.accepting_orders is False)):
        return None
    ids = ids[::-1] if flip else ids
    side = market.outcomes.no.label if flip else ""
    t, r = market.trading, market.resolution
    if t.fee_schedule is not None:
        rate, exp = float(t.fee_schedule.rate), float(t.fee_schedule.exponent)
    elif t.fees_enabled is False:
        rate, exp = 0.0, 1.0
    else:
        rate, exp = DEFAULT_TAKER_RATE.get(category, DEFAULT_TAKER_RATE["other"]), 1.0
    status = r.resolution_status if market.version == "v2" else r.uma_resolution_status
    return MarketMeta(
        market_id=str(market.id), ticker=ticker, question=question_of(market, flip) or ticker, category=category,
        cluster_id=cluster_id, yes_asset=ids[0], no_asset=ids[1], protocol=str(market.version or "v1"),
        condition_id=str(market.condition_id or ""), end_ts=_ts(market.state.end_date),
        tick_size=_f(t.minimum_tick_size, 0.01), min_size=_f(t.minimum_order_size, 5.0),
        fee_rate=rate, fee_exponent=exp, neg_risk=bool(market.state.neg_risk),
        rules=(f"YES here is the \"{side}\" outcome.\n" if side else "") + (market.description or ""), resolution_status=str(getattr(status, "value", status) or ""),
        volume=_f(market.metrics.volume_24hr), slug=market.slug or "")


_ROLES = ("moneyline", "spreads", "totals")


def rank_markets(markets, volume) -> list:
    """Order markets for the model's four slots.

    For a game: main line, spread, total, then the most traded market of another
    type. Several totals two points apart are nearly one market, so they come
    after the first of each type. Other events are ordered by volume alone.
    """
    by = sorted(markets, key=lambda m: -volume(m))
    kind = lambda m: (m.sports.sports_market_type or "").lower()
    first, rest, seen = [], [], set()
    for m in by:
        k = kind(m)
        (rest if not k or k in seen else first).append(m)
        seen.add(k)
    first.sort(key=lambda m: (_ROLES.index(kind(m)) if kind(m) in _ROLES else len(_ROLES), -volume(m)))
    return first + rest


def cluster_of(event, taken: set[str], max_markets: int = 8) -> tuple[Cluster, list[MarketMeta]] | None:
    """One event becomes one cluster. See `rank_markets` for the order."""
    cat = category_of(event)
    base = ticker_of(event.slug or event.title or str(event.id))
    cid, k = base, 2
    while cid in taken:
        cid, k = f"{base}-{k}", k + 1
    # Markets already near 0 or 1 go last: there is nothing left to forecast.
    settled = lambda m: not 0.02 < _f(m.outcomes.yes.price, 0.5) < 0.98
    ranked = sorted(rank_markets(event.markets, lambda m: _f(m.metrics.volume_24hr)), key=settled)
    metas, seen, lead = [], set(), lead_sides(event.markets)
    for m in ranked:
        flip = opposes(m, lead)
        title = question_of(m, True) if flip else getattr(m, "group_item_title", None) or m.question
        code = ticker_of(title or str(m.id), 14)
        while code in seen:
            code = f"{code[:12]}{len(seen)}"
        meta = meta_of(event, m, cat, cid, f"{cid}.{code}", flip=flip)
        if meta:
            seen.add(code); metas.append(meta)
        if len(metas) == max_markets:
            break
    if not metas:
        return None
    end = max(m.end_ts for m in metas) or _ts(event.schedule.end_date)
    start = _ts(event.schedule.start_time)
    oi = _f(event.metrics.open_interest)
    for m in metas:
        m.open_interest = oi / len(metas)      # refined per market by `refresh_open_interest`
    cats = [t for t in {start, _ts(event.schedule.end_date)} if t > time.time()]
    return (Cluster(cid, event.title or cid, cat, [m.market_id for m in metas], end, sorted(cats),
                    event.sports.score or "", " ".join(x for x in (event.sports.period, event.sports.elapsed) if x),
                    source="polymarket"), metas)


def book_of(raw, last_trade: float | None = None) -> Book:
    """The venue sends levels worst first. Sort instead of trusting the order."""
    bids = sorted(((float(l.price), float(l.size)) for l in raw.bids if l.size > 0), reverse=True)
    asks = sorted((float(l.price), float(l.size)) for l in raw.asks if l.size > 0)
    lt = getattr(raw, "last_trade_price", None)
    return Book(bids, asks, _ts(raw.timestamp) or time.time(), float(lt) if lt is not None else last_trade)


class LiveFeed:
    """Discovers events, then keeps a Hub in step with the public market stream."""

    def __init__(self, hub: Hub, client=None, max_events: int = 30, tag: str | None = None, recorder=None):
        if client is None:
            from polymarket import AsyncPublicClient
            client = AsyncPublicClient()
        self.hub, self.client, self.max_events, self.tag, self.rec = hub, client, max_events, tag, recorder
        self.by_asset: dict[str, str] = {}          # YES asset -> market id
        self.by_condition: dict[str, str] = {}
        self.games: dict[int, str] = {}
        self._levels: dict[str, tuple[dict, dict]] = {}
        hub.status.update(feed="polymarket live", connected=False)

    # ------------------------------------------------------------ catalogue
    async def discover(self) -> int:
        kw = {"closed": False, "version": ["v1", "v2"], "order": "volume24hr", "ascending": False,
              "page_size": min(self.max_events * 2, 100)}
        if self.tag:
            kw["tag_slug"] = self.tag
        added = 0
        async for page in self.client.list_events(**kw):
            for ev in page.items:
                if len(self.hub.clusters) >= self.max_events:
                    return added
                got = cluster_of(ev, set(self.hub.clusters))
                if got is None:
                    continue
                c, metas = got
                self.hub.add_cluster(c, metas)
                added += 1
                for m in metas:
                    self.by_asset[m.yes_asset] = m.market_id
                    if m.condition_id:
                        self.by_condition[m.condition_id] = m.market_id
                if ev.sports.game_id is not None:
                    self.games[int(ev.sports.game_id)] = c.cluster_id
                if self.rec:
                    self.rec.catalogue(c, metas)
        return added

    async def load_books(self) -> None:
        ids = list(self.by_asset)
        for i in range(0, len(ids), 100):
            for raw in await self.client.get_order_books(asset_ids=ids[i:i + 100]):
                self._snapshot(str(raw.asset_id), raw)

    async def refresh_open_interest(self) -> None:
        ids = list(self.by_condition)
        for i in range(0, len(ids), 50):
            for r in await self.client.get_open_interests(condition_ids=ids[i:i + 50]):
                mid = self.by_condition.get(str(r.condition_id))
                if mid:
                    self.hub.metas[mid].open_interest = float(r.value)

    async def backfill(self, cid: str, bars: int = 240) -> None:
        """Fill the bar history from public prices. Past books are not public,
        so spread and depth start at typical values until live bars replace them."""
        import numpy as np
        c, step = self.hub.clusters[cid], self.hub.bar_seconds
        now = int(self.hub.clock())
        grid = now - step * np.arange(bars, 0, -1)
        cols = []
        for m in c.markets[:MODEL_MARKETS]:
            pts = []
            async for page in self.client.list_price_history(
                    asset_id=self.hub.metas[m].yes_asset, start=int(grid[0] - 86400), end=now,
                    bucket_seconds=int(step)):
                pts += [(p.timestamp.timestamp(), float(p.price)) for p in page.items]
            if not pts:                      # no trade for a day: hold the current quote
                b = self.hub.books.get(m)
                if b is None or b.mid is None:
                    return
                pts = [(float(grid[0]), b.mid)]
            t, p = np.array(sorted(pts)).T
            cols.append(p[np.clip(np.searchsorted(t, grid, "right") - 1, 0, len(p) - 1)])   # last known, never future
        mid, zero = np.stack(cols, 1), np.zeros(len(cols))
        live = [r for r in self.hub.bars[cid] if r[0] > grid[-1]]
        self.hub.bars[cid].clear()
        for g, row in zip(grid, mid):
            self.hub.push_bar(cid, row, np.full(len(cols), 0.02), zero, zero, float(g))
        self.hub.bars[cid].extend(live)

    # --------------------------------------------------------------- stream
    def _publish(self, asset: str, ts: float) -> None:
        b, a = self._levels[asset]
        mid = self.by_asset[asset]
        old = self.hub.books.get(mid)
        book = Book(sorted(b.items(), reverse=True), sorted(a.items()), ts, old.last_trade if old else None)
        self.hub.on_book(mid, book)
        if self.rec:
            self.rec.book(mid, book)

    def _snapshot(self, asset: str, raw) -> None:
        if asset not in self.by_asset:
            return
        old = self.hub.books.get(self.by_asset[asset])
        bk = book_of(raw, old.last_trade if old else None)
        self._levels[asset] = (dict(bk.bids), dict(bk.asks))
        self.hub.on_book(self.by_asset[asset], bk)
        if self.rec:
            self.rec.book(self.by_asset[asset], bk)

    def handle(self, ev) -> None:
        """Apply one SDK stream event."""
        p, h = ev.payload, self.hub
        sent = _ts(getattr(p, "timestamp", None))
        if sent:
            h.status["latency_ms"] = round(max(time.time() - sent, 0) * 1000, 1)
        if ev.type == "book":
            self._snapshot(str(p.asset_id), p)
        elif ev.type == "price_change":
            touched = set()
            for c in p.price_changes:
                a = str(c.asset_id)
                if a not in self._levels:
                    continue
                side = self._levels[a][0 if c.side == "BUY" else 1]
                if c.size > 0:
                    side[float(c.price)] = float(c.size)
                else:
                    side.pop(float(c.price), None)
                touched.add(a)
            for a in touched:
                self._publish(a, sent or time.time())
        elif ev.type == "last_trade_price":
            mid = self.by_asset.get(str(p.asset_id))
            if mid:
                if mid in h.books:
                    h.books[mid].last_trade = float(p.price)
                h.on_trade(mid, float(p.price), _f(p.size), p.side, sent or time.time())
                if self.rec:
                    self.rec.trade(h.trades[-1])
        elif ev.type == "tick_size_change":
            mid = self.by_asset.get(str(p.asset_id))
            if mid:
                h.metas[mid].tick_size = float(p.new_tick_size)
        elif ev.type == "market_resolved":
            mid = self.by_condition.get(str(p.condition_id))
            if mid:
                m = h.metas[mid]
                won = str(p.winning_asset_id or "")
                if won not in (m.yes_asset, m.no_asset):
                    return                       # void or unknown: leave it for a person to settle
                m.resolution_status = "resolved"
                h.resolve(mid, 1.0 if won == m.yes_asset else 0.0)
                if self.rec:
                    self.rec.resolution(mid, 1.0 if won == m.yes_asset else 0.0)
        elif ev.type == "sport_result":
            cid = self.games.get(p.game_id)
            if cid in h.clusters:
                c = h.clusters[cid]
                c.score, c.period = p.score, " ".join(x for x in (p.period, p.elapsed) if x)
                if self.rec:
                    self.rec.sport(cid, p)

    async def _stream(self, specs) -> None:
        """Consume one subscription. The SDK sends the 10 s PING and reconnects."""
        wait = 1.0
        while True:
            try:
                async with await self.client.subscribe(specs) as handle:
                    self.hub.status.update(connected=True, note="")
                    wait = 1.0
                    async for ev in handle:
                        self.handle(ev)
                        self.hub.status["dropped"] = handle.dropped
            except Exception as exc:                       # noqa: BLE001 - keep the terminal alive
                self.hub.status.update(note=f"stream: {type(exc).__name__}: {exc}"[:160])
            self.hub.status["connected"] = False
            await asyncio.sleep(wait)
            wait = min(wait * 2, 60)
            try:
                await self.load_books()                    # a gap may have lost deltas
            except Exception as exc:                       # noqa: BLE001
                self.hub.status["note"] = f"books: {type(exc).__name__}: {exc}"[:160]

    async def _bars(self) -> None:
        while True:
            step = self.hub.bar_seconds
            await asyncio.sleep(step - time.time() % step)
            for cid, c in list(self.hub.clusters.items()):
                if c.forecastable:
                    self.hub.close_bar(cid)
            if self.rec:
                await asyncio.to_thread(self.rec.flush)

    async def _slow(self) -> None:
        while True:
            try:
                await self.refresh_open_interest()
            except Exception as exc:                       # noqa: BLE001
                self.hub.status["note"] = f"open interest: {type(exc).__name__}"
            await asyncio.sleep(300)

    async def _history(self) -> None:
        """Load past bars while the stream already runs."""
        for cid, c in list(self.hub.clusters.items()):
            if c.forecastable:
                try:
                    await self.backfill(cid)
                except Exception as exc:                   # noqa: BLE001 - live bars will fill in
                    self.hub.status["note"] = f"history {cid}: {type(exc).__name__}"

    async def start(self) -> None:
        """Everything a single forecast needs, without the stream."""
        await self.discover()
        await self.load_books()
        await self._history()

    async def run(self) -> None:
        from polymarket.streams import MarketSpec, SportsSpec
        load = not any(self.hub.bars.values())
        if not self.hub.clusters:
            await self.discover()
            await self.load_books()
        market = MarketSpec(asset_ids=list(self.by_asset), custom_feature_enabled=True)
        jobs = [self._stream(market), self._bars(), self._slow()]
        if load:
            jobs.append(self._history())
        if self.games:
            jobs.append(self._stream(SportsSpec()))
        try:
            await asyncio.gather(*jobs)
        finally:
            if self.rec:
                self.rec.flush()
            await self.client.close()

