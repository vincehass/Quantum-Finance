import numpy as np
import pytest
import torch

from qpm.quantum import cudaq_backend as cq
from qpm.quantum.layout import CircuitLayout
from qpm.quantum.statevector import BornCircuit

needs_cudaq = pytest.mark.skipif(not cq.available(), reason="CUDA-Q not installed")


def test_layout_matches_paper_hep18():
    lay = CircuitLayout()
    assert lay.n == 12 and lay.n_angles == 60
    assert sum(len(lay.cnots(l)) for l in range(4)) == 20
    assert lay.cnots(0) == [(0, 1), (3, 4), (6, 7), (9, 10)]
    assert set(lay.cnots(1)) == {(k + a * 3, k + b * 3) for k in range(3) for a, b in [(0, 1), (2, 3)]}
    assert set(lay.cnots(3)) == {(k + a * 3, k + b * 3) for k in range(3) for a, b in [(1, 2), (3, 0)]}


@pytest.mark.parametrize("entangled", [True, False])
@needs_cudaq
def test_torch_simulator_matches_cudaq(entangled):
    lay = CircuitLayout(entangled=entangled)
    g = torch.Generator().manual_seed(1)
    body = torch.rand(1, 4, 12, generator=g, dtype=torch.float64) * 3
    term = torch.rand(12, generator=g, dtype=torch.float64)
    p = BornCircuit(lay).probs(body, term)[0].numpy()
    q = cq.probabilities(lay, body[0].numpy(), term.numpy())
    assert np.allclose(p, q, atol=1e-10)


@needs_cudaq
def test_cudaq_samples_follow_born_marginals():
    lay = CircuitLayout()
    body = np.random.default_rng(0).uniform(0, 3, (4, 12))
    term = np.zeros(12)
    circ = BornCircuit(lay)
    p = circ.probs(torch.tensor(body)[None], torch.tensor(term))[0]
    exact = (p[:, None] * circ.codes).sum(0).numpy()
    s = cq.sample_codes(lay, body, term, 20000)
    assert np.abs(s.mean(0) - exact).max() < 0.02


def test_product_circuit_is_factorised():
    circ = BornCircuit(CircuitLayout(entangled=False))
    p = circ.probs(torch.rand(1, 4, 12).double(), torch.rand(12).double())[0]
    m = (p[:, None] * circ.codes).sum(0)
    prod = torch.where(circ.codes > 0, m, 1 - m).prod(-1)
    assert torch.allclose(p, prod, atol=1e-10)
