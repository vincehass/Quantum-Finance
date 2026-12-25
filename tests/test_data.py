import numpy as np
import pytest

from qpm.data.features import IN_DIM, W, split_episodes, windows
from qpm.data.schema import Book
from qpm.data.synthetic import make_dataset


def test_true_probability_is_a_martingale_and_calibrated():
    eps = make_dataset(1200, seed=3, efficiency="null")
    p0 = np.concatenate([e.true_p[0] for e in eps])
    pm = np.concatenate([e.true_p[90] for e in eps])
    out = np.concatenate([e.outcome for e in eps])
    se = 0.5 / np.sqrt(len(out))
    assert abs((pm - p0).mean()) < 4 * se
    assert abs((out - p0).mean()) < 4 * se
    hi = p0 > 0.6
    assert abs(out[hi].mean() - p0[hi].mean()) < 5 * 0.5 / np.sqrt(hi.sum())


def test_split_is_time_ordered_and_purged():
    tr, va, te = split_episodes(make_dataset(200, seed=0))
    end = lambda e: e.start_ts + e.T * e.dt
    assert max(map(end, tr)) <= min(e.start_ts for e in va)
    assert max(map(end, va)) <= min(e.start_ts for e in te)
    assert not {e.cluster_id for e in tr} & {e.cluster_id for e in te}


def test_observation_does_not_see_the_future():
    ep = make_dataset(1, seed=1)[0]
    a = windows([ep], stride=1)
    ep.mid[60:] = 0.5
    ep.volume[60:] = 1.0
    b = windows([ep], stride=1)
    past = a.t < 60
    assert np.array_equal(a.x[past], b.x[past])
    assert a.x.shape[1:] == (4, IN_DIM) and a.path.shape[-1] == W


def test_book_midpoint_falls_back_to_last_trade_on_wide_spread():
    b = Book(bids=[(0.30, 10)], asks=[(0.45, 10)], last_trade=0.33)
    assert b.mid == 0.33
    b.asks = [(0.40, 10)]
    assert b.mid == pytest.approx(0.35)
    no = b.no_side()
    assert no.best_ask == pytest.approx(0.70) and no.best_bid == pytest.approx(0.60)
