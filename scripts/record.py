#!/usr/bin/env python
"""Record public order books, trades, scores and resolutions to Parquet.

  python scripts/record.py --events 40 --tag sports
  python -c "from qpm.data.store import connect; print(connect().sql('select count(*) from books'))"
"""
from __future__ import annotations

import argparse
import asyncio

from qpm.data.hub import Hub
from qpm.data.polymarket_source import LiveFeed
from qpm.data.store import Recorder


async def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--events", type=int, default=30)
    p.add_argument("--tag")
    p.add_argument("--store", default="data_store")
    a = p.parse_args()
    hub = Hub()
    feed = LiveFeed(hub, max_events=a.events, tag=a.tag, recorder=Recorder(a.store))
    await feed.discover()
    await feed.load_books()
    print(f"recording {len(hub.metas)} markets in {len(hub.clusters)} events to {a.store}/  (Ctrl+C to stop)", flush=True)
    await feed.run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
