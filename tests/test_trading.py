import numpy as np
import pytest

from qpm.data.schema import Book, MarketMeta
from qpm.data.synthetic import make_dataset
from qpm.trading.backtest import OracleForecaster, run_backtest
from qpm.trading.execution import (LiveTradingDisabled, Order, PolymarketLiveAdapter, taker_fee, walk_buy)
from qpm.trading.paper import MockPaperAdapter, RiskLimits


def account(cash=1000.0, **lim):
    meta = MarketMeta("m", "M", "?", "sports", "c", "y", "n", fee_rate=0.05)
    state = {"book": Book(bids=[(0.48, 100), (0.47, 100)], asks=[(0.50, 100), (0.52, 100)], ts=1.0), "t": 1.0}
    lim = {"max_market_fraction": 1.0, "max_cluster_fraction": 1.0, "max_gross_fraction": 1.0} | lim
    return MockPaperAdapter({"m": meta}, lambda _: state["book"], lambda: state["t"], cash, RiskLimits(**lim)), state


def test_walk_pays_vwap_and_fee():
    f = walk_buy([(0.50, 100), (0.52, 100)], 80.0, 0.05)
    assert f.complete and f.levels == 2 and 0.50 < f.vwap < 0.52
    assert f.cost == pytest.approx(80.0, abs=1e-3)
    assert taker_fee(100, 0.5, 0.05) == 1.25


def test_cash_is_conserved_through_a_round_trip():
    a, _ = account()
    o = a.submit(Order("m", "YES", "BUY", dollars=60))
    assert o.status == "filled"
    p = a.positions[("m", "YES")]
    a.submit(Order("m", "YES", "SELL", shares=p.shares))
    assert not a.positions
    assert a.cash == pytest.approx(1000 + a.realized)
    assert a.realized < 0        # spread and two fees


def test_no_side_uses_complementary_book_and_resolution_pays_out():
    a, _ = account()
    a.submit(Order("m", "NO", "BUY", dollars=52))
    p = a.positions[("m", "NO")]
    assert p.avg > 0.52
    n = p.shares
    a.resolve("m", 0.0)
    assert a.cash == pytest.approx(1000 - 52 + n, abs=1e-3)


def test_same_quote_cannot_be_taken_twice():
    a, s = account()
    a.submit(Order("m", "YES", "BUY", dollars=52))
    second = a.submit(Order("m", "YES", "BUY", kind="LIMIT", tif="FOK", limit=0.50, dollars=20))
    assert second.status == "rejected"
    s["book"] = Book(bids=[(0.48, 100)], asks=[(0.50, 100)], ts=2.0)
    assert a.submit(Order("m", "YES", "BUY", kind="LIMIT", tif="FOK", limit=0.50, dollars=20)).status == "filled"


def test_resting_order_needs_a_trade_through():
    a, s = account()
    o = a.submit(Order("m", "YES", "BUY", kind="LIMIT", tif="GTC", limit=0.45, dollars=45, post_only=True))
    assert o.status == "open" and a.reserved() == 45
    s["book"] = Book(bids=[(0.44, 10)], asks=[(0.45, 10)], ts=2.0)
    a.on_book("m"); assert o.status == "open"
    s["book"] = Book(bids=[(0.42, 10)], asks=[(0.44, 10)], ts=3.0)
    a.on_book("m"); assert o.status == "filled" and a.fees_paid == 0
    assert a.positions[("m", "YES")].shares == pytest.approx(100)


def test_risk_limits_and_kill_switch():
    a, _ = account(max_market_fraction=0.05)
    assert "risk limit" in a.submit(Order("m", "YES", "BUY", dollars=60)).reason
    a.submit(Order("m", "YES", "BUY", kind="LIMIT", tif="GTC", limit=0.40, dollars=20))
    assert a.kill() == 1 and not a.open_orders
    assert "kill switch" in a.submit(Order("m", "YES", "BUY", dollars=10)).reason
    assert a.submit(Order("m", "YES", "BUY", dollars=float("nan"))).status == "rejected"


def test_live_adapter_refuses():
    with pytest.raises(LiveTradingDisabled):
        PolymarketLiveAdapter().submit(Order("m", "YES", "BUY", dollars=1))


def test_oracle_profits_only_when_an_edge_was_planted():
    lag = run_backtest(make_dataset(150, seed=5), OracleForecaster())
    null = run_backtest(make_dataset(150, seed=5, efficiency="null"), OracleForecaster())
    assert lag["account"]["pnl_ci"][0] > 0
    assert null["account"]["pnl"] < 0.1 * lag["account"]["pnl"]
