"""The live connector against a fake SDK client that returns real SDK models."""
import asyncio
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
from polymarket.models.clob.market_events import MarketBookEvent, MarketLastTradePriceEvent, MarketPriceChangeEvent, MarketResolvedEvent
from polymarket.models.gamma.event import Event

from qpm.data.features import W
from qpm.data.hub import Hub
from qpm.data.polymarket_source import LiveFeed, asset_ids, cluster_of, ticker_of
from qpm.data.replay_feed import ReplayFeed, synthetic_stream
from qpm.data.store import Recorder, connect, load_episodes, save_episodes
from qpm.data.synthetic import make_dataset

COND = "0x" + "ab" * 31


def raw_event(n=5, version="v1", neg_risk=False, tag="fed"):
    return {"id": "77", "slug": "fed-decision-in-december", "title": "Fed decision in December?", "version": version,
            "negRisk": neg_risk, "endDate": "2030-12-10T00:00:00Z", "openInterest": 5000,
            "tags": [{"id": "1", "slug": tag, "label": tag}],
            "markets": [{"id": str(100 + i), "question": f"Outcome {i}?", "slug": f"o{i}", "version": version,
                         "groupItemTitle": f"Cut {25 * i} bps", "conditionId": COND + f"{i:02x}",
                         "outcomes": '["Yes","No"]', "outcomePrices": '["0.4","0.6"]',
                         "clobTokenIds": f'["{10 + i}","{50 + i}"]', "positionIds": f'["{210 + i}","{250 + i}"]',
                         "active": True, "closed": False, "acceptingOrders": True, "enableOrderBook": True,
                         "volume24hr": 1000 * (i + 1), "endDate": "2030-12-10T00:00:00Z",
                         "orderPriceMinTickSize": 0.001, "orderMinSize": 5, "negRisk": neg_risk,
                         "feesEnabled": True, "feeSchedule": {"exponent": 1, "rate": 0.04, "takerOnly": True, "rebateRate": 0.25},
                         "umaResolutionStatus": "proposed"} for i in range(n)]}


@pytest.fixture
def event():
    return Event.model_validate(raw_event())


def test_event_becomes_a_cluster(event):
    c, metas = cluster_of(event, set())
    assert c.cluster_id == ticker_of("fed-decision-in-december") == "FED-DECISION"
    assert c.category == "macro" and c.forecastable
    assert [m.market_id for m in metas][0] == "104"               # most traded first
    m = metas[0]
    assert (m.fee_rate, m.tick_size, m.yes_asset, m.resolution_status) == (0.04, 0.001, "14", "proposed")
    assert len({m.ticker for m in metas}) == len(metas)
    assert cluster_of(event, {"FED-DECISION"})[0].cluster_id == "FED-DECISION-2"


def test_v2_markets_use_position_ids():
    ev = Event.model_validate(raw_event(version="v2"))
    assert asset_ids(ev.markets[0]) == ("210", "250")


def test_a_spread_on_the_other_team_is_quoted_from_the_moneyline_side():
    raw = raw_event(n=3, tag="nba")
    for m, kind, q, o in zip(raw["markets"], ("moneyline", "spreads", "totals"),
                             ("76ers vs. Lakers", "Spread: Lakers (-7.5)", "76ers vs. Lakers: O/U 226.5"),
                             (("76ers", "Lakers"), ("Lakers", "76ers"), ("Over", "Under"))):
        m.update(sportsMarketType=kind, question=q, groupItemTitle=None, outcomes=json.dumps(o))
    ml, spread, total = cluster_of(Event.model_validate(raw), set())[1]
    assert (spread.question, spread.yes_asset, spread.no_asset) == ("Spread: 76ers (+7.5)", "51", "11")
    assert spread.rules.startswith('YES here is the "76ers" outcome')
    assert (ml.yes_asset, total.yes_asset) == ("10", "12")        # the others keep their side


class Client:
    def __init__(self, ev): self.ev = ev

    def list_events(self, **kw):
        assert kw["version"] == ["v1", "v2"]
        async def pages(): yield NS(items=(self.ev,))
        return pages()

    async def get_order_books(self, asset_ids):
        lv = lambda *a: [NS(price=p, size=s) for p, s in a]       # worst level first, as the venue sends it
        return [NS(asset_id=a, bids=lv((.30, 50), (.39, 10)), asks=lv((.60, 50), (.41, 10)), timestamp=None,
                   last_trade_price=None) for a in asset_ids]

    def list_price_history(self, asset_id, start, end, bucket_seconds):
        async def pages():
            from datetime import datetime, timezone
            yield NS(items=[NS(timestamp=datetime.fromtimestamp(t, timezone.utc), price=0.4)
                            for t in range(start, end, bucket_seconds)])
        return pages()


def test_stream_events_update_the_hub(event, tmp_path):
    rec = Recorder(tmp_path, min_gap=0)
    hub = Hub()
    f = LiveFeed(hub, Client(event), recorder=rec)
    asyncio.run(f.start())
    b = hub.books["100"]
    assert (b.best_bid, b.best_ask) == (.39, .41)
    assert hub.context("FED-DECISION")["mid"].shape == (W, 4)

    base = {"market": COND + "00", "timestamp": "1790000000000"}
    f.handle(MarketPriceChangeEvent(type="price_change", payload={**base, "price_changes": [
        {"asset_id": "10", "price": "0.39", "size": "0", "side": "BUY"},
        {"asset_id": "10", "price": "0.35", "size": "7", "side": "BUY"},
        {"asset_id": "50", "price": "0.61", "size": "7", "side": "BUY"}]}))      # NO asset: mirrored, ignored
    assert hub.books["100"].best_bid == .35
    f.handle(MarketLastTradePriceEvent(type="last_trade_price", payload={**base, "asset_id": "10", "price": "0.40",
                                                                         "size": "25", "side": "BUY"}))
    assert hub.trades[-1]["size"] == 25 and hub.books["100"].last_trade == .40
    f.handle(MarketBookEvent(type="book", payload={**base, "asset_id": "10", "bids": [{"price": "0.2", "size": "1"}],
                                                   "asks": [{"price": "0.8", "size": "1"}]}))
    assert hub.books["100"].mid == .40                            # wide spread falls back to the last trade
    f.handle(MarketResolvedEvent(type="market_resolved", payload={**base, "id": "100", "winning_asset_id": "50"}))
    assert hub.resolved == [("100", 0.0)]
    assert rec.flush() > 0
    con = connect(tmp_path)
    assert con.sql("select yes_payout from resolutions").fetchall() == [(0.0,)]
    assert con.sql("select bids[1].price from books where market_id='100' order by recv_ts").fetchall()[0][0] == .39


def test_replay_context_matches_the_training_view():
    from qpm.trading.backtest import context
    hub = Hub()
    r = ReplayFeed(hub, synthetic_stream(3), warmup=40)
    r.prime()
    cid, ep = next(iter(r.active.items()))
    a, b = hub.context(cid), context(ep, 39)
    assert np.allclose(a["mid"], b["mid"], atol=0.02)             # quotes sit on the tick grid
    assert np.allclose(a["ttr"], b["ttr"]) and np.allclose(a["ttc"], b["ttc"])


def test_episodes_round_trip(tmp_path):
    eps = make_dataset(3)
    save_episodes(eps, tmp_path / "e.parquet")
    back = load_episodes(tmp_path / "e.parquet")
    assert np.allclose(eps[2].mid, back[2].mid) and np.allclose(eps[2].ttc, back[2].ttc)
    assert back[1].metas == eps[1].metas
