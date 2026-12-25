"""Local storage: Parquet files on disk, DuckDB to query them.

data_store/<table>/date=YYYY-MM-DD/part-*.parquet   recorder output
<dataset>.parquet                                   training episodes, one row per bar and market
"""
from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .hub import Cluster
from .schema import Book, MarketMeta
from .synthetic import Episode

_LEVEL = pa.list_(pa.struct([("price", pa.float64()), ("size", pa.float64())]))
SCHEMAS = {
    "books": pa.schema([("ts", pa.float64()), ("recv_ts", pa.float64()), ("market_id", pa.string()),
                        ("bids", _LEVEL), ("asks", _LEVEL), ("last_trade", pa.float64())]),
    "trades": pa.schema([("ts", pa.float64()), ("market_id", pa.string()), ("price", pa.float64()),
                         ("size", pa.float64()), ("side", pa.string())]),
    "catalogue": pa.schema([("ts", pa.float64()), ("cluster_id", pa.string()), ("market_id", pa.string()),
                            ("meta", pa.string()), ("cluster", pa.string())]),
    "catalysts": pa.schema([("ts", pa.float64()), ("cluster_id", pa.string()), ("kind", pa.string()),
                            ("detail", pa.string())]),
    "resolutions": pa.schema([("ts", pa.float64()), ("market_id", pa.string()), ("yes_payout", pa.float64())]),
}


class Recorder:
    """Buffers rows in memory and appends Parquet files. Safe to call from any thread."""

    def __init__(self, root: str | Path = "data_store", levels: int = 10, min_gap: float = 1.0):
        self.root, self.levels, self.min_gap = Path(root), levels, min_gap
        self._rows: dict[str, list[dict]] = defaultdict(list)
        self._last: dict[str, float] = {}
        self._n = 0
        self._lock = threading.Lock()

    def _add(self, table: str, row: dict) -> None:
        with self._lock:
            self._rows[table].append(row)

    def book(self, market_id: str, b: Book) -> None:
        now = time.time()
        if now - self._last.get(market_id, 0) < self.min_gap:   # one snapshot per market per second
            return
        self._last[market_id] = now
        lv = lambda side: [{"price": p, "size": s} for p, s in side[:self.levels]]
        self._add("books", {"ts": b.ts, "recv_ts": now, "market_id": market_id, "bids": lv(b.bids),
                            "asks": lv(b.asks), "last_trade": b.last_trade})

    def trade(self, t: dict) -> None:
        self._add("trades", {k: t[k] for k in ("ts", "market_id", "price", "size", "side")})

    def catalogue(self, c: Cluster, metas: list[MarketMeta]) -> None:
        now, info = time.time(), json.dumps(c.__dict__)
        for m in metas:
            self._add("catalogue", {"ts": now, "cluster_id": c.cluster_id, "market_id": m.market_id,
                                    "meta": json.dumps(m.to_dict()), "cluster": info})
        for t in c.catalysts:
            self._add("catalysts", {"ts": t, "cluster_id": c.cluster_id, "kind": "scheduled", "detail": ""})

    def sport(self, cid: str, p) -> None:
        self._add("catalysts", {"ts": time.time(), "cluster_id": cid, "kind": "score",
                                "detail": json.dumps({"score": p.score, "period": p.period, "elapsed": p.elapsed})})

    def resolution(self, market_id: str, payout: float) -> None:
        self._add("resolutions", {"ts": time.time(), "market_id": market_id, "yes_payout": payout})

    def flush(self) -> int:
        with self._lock:
            rows, self._rows = self._rows, defaultdict(list)
        written = 0
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        for table, rs in rows.items():
            d = self.root / table / f"date={day}"
            d.mkdir(parents=True, exist_ok=True)
            self._n += 1
            pq.write_table(pa.Table.from_pylist(rs, SCHEMAS[table]), d / f"part-{time.time_ns()}-{self._n}.parquet")
            written += len(rs)
        return written


def connect(root: str | Path = "data_store") -> duckdb.DuckDBPyConnection:
    """DuckDB views over every recorded table."""
    con = duckdb.connect()
    for t in SCHEMAS:
        if any((Path(root) / t).glob("*/*.parquet")):
            path = str(Path(root) / t / "*/*.parquet").replace("'", "''")
            con.execute(f"create view {t} as select * from read_parquet('{path}', hive_partitioning=true)")
    return con


# --------------------------------------------------------------- episodes
_ARR = ("mid", "spread", "depth", "imbalance", "volume")


def save_episodes(eps: list[Episode], path: str | Path) -> None:
    cols: dict[str, list] = defaultdict(list)
    heads = []
    for k, e in enumerate(eps):
        T, M = e.mid.shape
        cols["episode"].append(np.full(T * M, k)); cols["step"].append(np.repeat(np.arange(T), M))
        cols["market"].append(np.tile(np.arange(M), T))
        for a in _ARR:
            cols[a].append(getattr(e, a).ravel())
        cols["ttr"].append(np.repeat(e.ttr, M)); cols["ttc"].append(np.repeat(e.ttc, M))
        heads.append({"cluster_id": e.cluster_id, "category": e.category, "start_ts": e.start_ts, "dt": e.dt,
                      "catalysts": [int(c) for c in e.catalysts], "outcome": np.asarray(e.outcome, float).tolist(),
                      "has_book": e.has_book, "title": e.title, "metas": [m.to_dict() for m in e.metas]})
    table = pa.table({k: np.concatenate(v) for k, v in cols.items()})
    pq.write_table(table.replace_schema_metadata({"episodes": json.dumps(heads)}), path)


def load_episodes(path: str | Path) -> list[Episode]:
    t = pq.read_table(path)
    heads = json.loads(t.schema.metadata[b"episodes"])
    c = {k: t[k].to_numpy() for k in t.column_names}
    cuts = np.r_[0, np.flatnonzero(np.diff(c["episode"])) + 1, len(c["episode"])]
    out = []
    for h, a, b in zip(heads, cuts[:-1], cuts[1:]):
        M = len(h["metas"])
        g = {k: c[k][a:b].reshape(-1, M) for k in _ARR + ("ttr", "ttc")}
        nan = np.full_like(g["mid"], np.nan)      # the true probability of a real market is unknown
        out.append(Episode(h["cluster_id"], h["category"], h["start_ts"], h["dt"], nan, *(g[k] for k in _ARR),
                           g["ttr"][:, 0], g["ttc"][:, 0], h["catalysts"], np.array(h["outcome"]), np.ones(M),
                           h["has_book"], [MarketMeta(**m) for m in h["metas"]], h["title"]))
    return out
