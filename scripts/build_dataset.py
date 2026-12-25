#!/usr/bin/env python
"""Build a training set from resolved Polymarket events. Public data, no key.

  python scripts/build_dataset.py --tag sports --events 500 --out data/sports.parquet
  python scripts/train_qjepa.py --data data/sports.parquet --prior entangled-qcbm mixture-4

Past order books are not public, so spread and depth are filled with typical
values. Use `scripts/record.py` from today on to collect real books.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import numpy as np

from qpm.data.polymarket_source import category_of, meta_of, ticker_of, _f, _ts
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


async def episode(client, ev, step, bars):
    cat = category_of(ev)
    if cat not in CATEGORIES:
        return None
    cid = f"{ticker_of(ev.slug or ev.title or 'EVENT')}-{ev.id}"
    metas, outcome, raw = [], [], []
    for m in sorted(ev.markets, key=lambda m: -_f(m.metrics.volume_num)):
        yes = m.outcomes.yes.price
        if yes is None or float(yes) not in (0.0, 0.5, 1.0) or not m.state.closed_time:
            continue                             # not settled yet
        meta = meta_of(ev, m, cat, cid, f"{cid}.{len(metas) + 1}", settled=True)
        if meta:
            metas.append(meta); outcome.append(float(yes)); raw.append(m)
        if len(metas) == M:
            break
    if len(metas) < M:
        return None
    # Trading ends when the first of the four closes. Nothing after that is used.
    end = min(_ts(m.state.closed_time) for m in raw)
    grid = end - step * np.arange(bars, 0, -1)
    cols = []
    for meta in metas:
        s = await series(client, meta.yes_asset, grid[0] - 50 * step, end, step)
        if len(s) < 10:
            return None
        i = np.searchsorted(s[:, 0], grid, "right") - 1
        if i[0] < 0:
            return None                          # the market opened too late for a full window
        cols.append(s[i, 1])
    mid = np.clip(np.stack(cols, 1), 0.001, 0.999)
    T = len(grid)
    start_ts = _ts(ev.schedule.start_time)
    cats = [int(round((start_ts - grid[0]) / step))] if grid[0] < start_ts < end else []
    # The scheduled end is known in advance; the actual close is not.
    sched = max((m.end_ts for m in metas), default=0) or end
    ttr = np.maximum((sched - grid) / step, 0.0)
    ttc = np.array([min([c - t for c in cats if c > t], default=np.inf) for t in range(T)], float)
    one = np.ones((T, M))
    return Episode(cid, cat, float(grid[0]), float(step), mid * np.nan, mid, 0.02 * one, 300.0 * one, 0 * one, 0 * one,
                   ttr, ttc, cats, np.array(outcome), np.ones(M), False, metas, ev.title or cid)


async def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", help="Polymarket tag slug, e.g. sports, politics, fed")
    p.add_argument("--events", type=int, default=300)
    p.add_argument("--scan", type=int, default=5000, help="stop after looking at this many events")
    p.add_argument("--bar-seconds", type=int, default=300)
    p.add_argument("--bars", type=int, default=160)
    p.add_argument("--out", default="data/polymarket.parquet")
    a = p.parse_args()
    from polymarket import AsyncPublicClient
    client, eps, seen, failed = AsyncPublicClient(), [], 0, 0
    kw = {"closed": True, "version": ["v1", "v2"], "order": "endDate", "ascending": False, "page_size": 100}
    if a.tag:
        kw["tag_slug"] = a.tag
    try:
        async for page in client.list_events(**kw):
            for ev in page.items:
                seen += 1
                if len(ev.markets) < M:
                    continue
                try:
                    e = await episode(client, ev, a.bar_seconds, a.bars)
                except Exception as exc:         # noqa: BLE001 - one bad event must not end the run
                    failed += 1
                    print(f"skip {ev.slug}: {type(exc).__name__}: {exc}", file=sys.stderr)
                    if failed > 20 and not eps:
                        raise SystemExit("Too many failures. Is data-api.polymarket.com reachable?")
                    continue
                if e:
                    eps.append(e)
                    print(f"{len(eps)}/{a.events} {e.cluster_id}", flush=True)
            if len(eps) >= a.events or seen >= a.scan:
                break
    finally:
        await client.close()
    if not eps:
        raise SystemExit(f"No usable event among {seen}. Try another --tag or a smaller --bars.")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_episodes(eps, a.out)
    print(f"wrote {len(eps)} events to {a.out} (looked at {seen})")


if __name__ == "__main__":
    asyncio.run(main())
