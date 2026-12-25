#!/usr/bin/env python
"""Build a training set from resolved Polymarket events. Public data, no key.

  python scripts/build_dataset.py --tag nba nhl nfl --games-only --events 800 --out data/games.parquet
  python scripts/train_qjepa.py --data data/games.parquet --prior entangled-qcbm mixture-4

Past order books are not public, so spread and depth are filled with typical
values. Use `scripts/record.py` from today on to collect real books.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from qpm.data.polymarket_source import category_of, lead_sides, meta_of, opposes, rank_markets, ticker_of, _f, _ts
from qpm.data.schema import CATEGORIES
from qpm.data.store import save_episodes
from qpm.data.synthetic import Episode

M = 4


async def series(client, asset, start, end, step):
    pts, a = [], start
    while a < end:                               # one request covers at most 15 days
        b = min(a + 15 * 86400, end)
        async for page in client.list_price_history(asset_id=asset, start=int(a), end=int(b), bucket_seconds=int(step)):
            pts += [(p.timestamp.timestamp(), float(p.price)) for p in page.items]
        a = b
    return np.array(sorted(set(pts)))


async def episode(client, ev, step, bars, pre, min_volume):
    cat = category_of(ev)
    if cat not in CATEGORIES:
        return None
    cid = f"{ticker_of(ev.slug or ev.title or 'EVENT')}-{ev.id}"
    metas, outcome, raw = [], [], []
    lead = lead_sides(ev.markets)
    for m in rank_markets(ev.markets, lambda m: _f(m.metrics.volume_num)):
        yes = m.outcomes.yes.price
        if yes is None or float(yes) not in (0.0, 0.5, 1.0) or not m.state.closed_time:
            continue                             # not settled yet
        if _f(m.metrics.volume_num) < min_volume:
            continue                             # its price history would be stale quotes
        flip = opposes(m, lead)
        meta = meta_of(ev, m, cat, cid, f"{cid}.{len(metas) + 1}", settled=True, flip=flip)
        if meta:
            metas.append(meta); outcome.append(1.0 - float(yes) if flip else float(yes)); raw.append(m)
        if len(metas) == M:
            break
    if len(metas) < M:
        return None
    # Trading ends when the first of the four closes. Nothing after that is used.
    end = min(_ts(m.state.closed_time) for m in raw)
    kick = _ts(ev.schedule.start_time)
    if kick:                                     # a game: from `pre` bars before the scheduled start
        grid = kick + step * np.arange(-pre, bars - pre)
        grid = grid[grid < end]
    else:
        grid = end - step * np.arange(bars, 0, -1)
    if len(grid) < 48:
        return None
    cols = []
    for meta in metas:
        s = await series(client, meta.yes_asset, grid[0] - 86400, grid[-1] + 1, step)
        if len(s) < 5:
            return None
        i = np.searchsorted(s[:, 0], grid, "right") - 1
        if i[0] < 0:
            return None                          # the market opened too late for a full window
        cols.append(s[i, 1])
    mid = np.clip(np.stack(cols, 1), 0.001, 0.999)
    # Stop once every market is effectively decided. This uses only prices seen so far.
    over = np.flatnonzero(((mid > 0.98) | (mid < 0.02)).all(1))
    T = int(over[0]) if len(over) else len(grid)
    if T < 48 or np.abs(np.diff(mid[:T], axis=0)).sum() < 0.05:
        return None                              # decided too early, or it never traded
    grid, mid = grid[:T], mid[:T]
    cats = [pre] if kick else []
    # The scheduled end is known in advance; the actual close is not.
    sched = max((m.end_ts for m in metas), default=0) or end
    ttr = np.maximum((sched - grid) / step, 0.0)
    ttc = np.array([min([c - t for c in cats if c > t], default=np.inf) for t in range(T)], float)
    one = np.ones((T, M))
    return Episode(cid, cat, float(grid[0]), float(step), mid * np.nan, mid, 0.02 * one, 300.0 * one, 0 * one, 0 * one,
                   ttr, ttc, cats, np.array(outcome), np.ones(M), False, metas, ev.title or cid)


async def pages(source, tries=5):
    """Pages of a listing, retrying when the server fails on a heavy one."""
    from polymarket.errors import PolymarketError
    page = None
    while page is None or page.next_cursor:
        here = source if page is None else source.from_cursor(page.next_cursor)
        for k in range(tries):
            try:
                page = await here.first_page()
                break
            except PolymarketError as exc:
                if k == tries - 1:
                    raise
                print(f"retrying: {exc}", file=sys.stderr)
                await asyncio.sleep(2 ** k)
        yield page


async def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", nargs="+", default=["nba"], help="tag slugs, e.g. nba nfl nhl politics fed")
    p.add_argument("--games-only", action="store_true", help="keep only events with a scheduled start time")
    p.add_argument("--min-volume", type=float, default=2000, help="smallest traded volume for each of the four markets")
    p.add_argument("--events", type=int, default=300, help="per tag")
    p.add_argument("--scan", type=int, default=5000, help="per tag, stop after looking at this many events")
    p.add_argument("--page-size", type=int, default=20, help="one game can carry 500 markets, so keep this small")
    p.add_argument("--parallel", type=int, default=6)
    p.add_argument("--bar-seconds", type=int, default=300, help="the venue keeps 60 s history for about two weeks only")
    p.add_argument("--pre", type=int, default=48, help="bars before a scheduled start")
    p.add_argument("--days", type=int, default=150, help="how far back to look")
    p.add_argument("--bars", type=int, default=90)
    p.add_argument("--out", default="data/polymarket.parquet")
    a = p.parse_args()
    from polymarket import AsyncPublicClient
    client, eps, seen, failed, ids = AsyncPublicClient(), [], 0, 0, set()
    now = datetime.now(timezone.utc)
    kw = {"closed": True, "version": ["v1", "v2"], "order": "endDate", "ascending": False, "page_size": a.page_size,
          "end_date_max": now, "end_date_min": now - timedelta(days=a.days)}      # skip season-long markets
    gate = asyncio.Semaphore(a.parallel)

    async def one(ev):
        async with gate:
            return await episode(client, ev, a.bar_seconds, a.bars, a.pre, a.min_volume)

    async def collect(tag):
        nonlocal seen, failed
        looked, have = 0, len(eps)
        async for page in pages(client.list_events(**kw, tag_slug=tag)):
            seen += len(page.items); looked += len(page.items)
            todo = [ev for ev in page.items if len(ev.markets) >= M and str(ev.id) not in ids
                    and (ev.schedule.start_time or not a.games_only)]
            ids.update(str(ev.id) for ev in todo)
            got = await asyncio.gather(*(one(ev) for ev in todo), return_exceptions=True)
            for ev, e in zip(todo, got):
                if isinstance(e, Exception):     # one bad event must not end the run
                    exc = e
                    failed += 1
                    print(f"skip {ev.slug}: {type(exc).__name__}: {exc}", file=sys.stderr)
                    if failed > 20 and not eps:
                        raise SystemExit("Too many failures. Is data-api.polymarket.com reachable?")
                    continue
                if e:
                    eps.append(e)
            print(f"{tag}: {len(eps) - have} of {a.events} events, looked at {looked}", flush=True)
            if len(eps) - have >= a.events or looked >= a.scan:
                break

    try:
        for tag in a.tag:
            await collect(tag)
    finally:
        await client.close()
    if not eps:
        raise SystemExit(f"No usable event among {seen}. Try another --tag or a smaller --bars.")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_episodes(eps, a.out)
    print(f"wrote {len(eps)} events to {a.out} (looked at {seen})")


if __name__ == "__main__":
    asyncio.run(main())
