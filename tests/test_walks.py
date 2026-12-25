import numpy as np
import pytest

from qpm.alloc.walks import JumpWalk, _shift, qsw_weights
from qpm.quantum import cudaq_backend as cq


def _case():
    r = np.random.default_rng(0)
    A = r.normal(size=(5, 8))
    return np.array([.1, .5, -.2, .2, .0]), A @ A.T / 8


def test_qsw_classical_limit_is_the_markov_chain():
    mean, cov = _case()
    w = qsw_weights(mean, cov, omega=1.0)
    sd = np.sqrt(np.diag(cov)); sr = mean / sd
    W = np.exp(2 * sr[None] - 2 * cov / np.outer(sd, sd)); np.fill_diagonal(W, np.exp(sr))
    G = 0.85 * W / W.sum(1, keepdims=True) + 0.15 / 5
    assert np.allclose(w @ G, w, atol=1e-8)


def test_qsw_weights_are_a_distribution_and_favour_quality():
    mean, cov = _case()
    w = qsw_weights(mean, cov, omega=0.4)
    assert w.min() >= 0 and w.sum() == pytest.approx(1)
    assert qsw_weights(mean + np.eye(5)[2] * 3, cov)[2] > w[2]


def test_walk_shift_is_unitary():
    assert np.allclose(_shift() @ _shift().T, np.eye(32))


@pytest.mark.skipif(not cq.available(), reason="CUDA-Q not installed")
def test_jump_walk_fits_bimodal_moves_and_runs_on_cudaq():
    r = np.random.default_rng(0)
    m = np.concatenate([r.normal(-1, .2, 700), r.normal(1.4, .3, 300)])
    j = JumpWalk.fit(m)
    assert j.summary()["tv_fit"] < 0.25
    assert np.abs(j.sample_cudaq(20000) - j.fitted).max() < 0.02
