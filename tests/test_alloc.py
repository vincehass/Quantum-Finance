import numpy as np
import pytest

from qpm.alloc.problem import SIZES, Candidate, all_bits, build_problem, penalised, quad, qubo_to_ising
from qpm.alloc.solvers import _qaoa_kernel, _qaoa_state, _qchop_evolve, _spin_op, solve
from qpm.quantum import cudaq_backend as cq

needs_cudaq = pytest.mark.skipif(not cq.available(), reason="CUDA-Q not installed")


def problem(seed=0, m=4, sizes=SIZES, risk=2.0):
    r = np.random.default_rng(seed)
    f = r.normal(size=(200, 2)) @ r.normal(size=(2, m)) * 0.1
    c = []
    for i in range(m):
        price = r.uniform(0.2, 0.7)
        s = np.clip(price + f[:, i] + r.normal(0, .05, 200), 0, 1)
        cost = price * (1 + 0.01 * np.array(sizes))
        c.append(Candidate(f"m{i}", "YES", cost.tolist(), cost[0] + r.uniform(0.01, 0.06), s))   # the strategy drops negative edges
    return build_problem(c, risk, 0.01, sizes=sizes)


def test_qchop_beats_uniform_sampling_on_average():
    info = [solve(problem(s), "qchop").info for s in range(4)]
    assert np.mean([i["p_good"] for i in info]) > 10 * np.mean([i["p_good_uniform"] for i in info])


def test_ising_and_penalty_match_qubo():
    p = problem()
    Q = penalised(p, 3.0)
    h, J, c = qubo_to_ising(Q)
    x = all_bits(p.n)
    assert np.allclose((1 - 2 * x) @ h + quad(J, 1 - 2 * x) + c, quad(Q, x))
    assert p.feasible().sum() == (len(SIZES) + 1) ** 4


@pytest.mark.parametrize("seed", range(4))
def test_qchop_concentrates_on_good_portfolios(seed):
    p = problem(seed)
    sol, ex = solve(p, "qchop"), solve(p, "exact")
    assert p.feasible()[int("".join(map(str, sol.bits)), 2)]
    assert sol.info["p_feasible"] > 0.9
    assert sol.objective <= ex.objective * 0.9 + 1e-9


@needs_cudaq
def test_qchop_circuit_matches_statevector():
    p = problem(1, m=2, sizes=(1, 2))
    a = _qchop_evolve(p, p.energies(), 0, 10.0, 0.25)
    b = _qchop_evolve(p, p.energies(), 0, 10.0, 0.25, "cudaq")
    assert np.allclose(a, b, atol=1e-6)


@needs_cudaq
def test_qaoa_replica_matches_cudaq_observe():
    p = problem(3, m=2)
    Q = penalised(p, 1.0)
    h, J, c = qubo_to_ising(Q)
    ij = np.argwhere(np.triu(np.abs(J) > 1e-12, 1))
    pairs, j = ij.ravel().tolist(), J[ij[:, 0], ij[:, 1]].tolist()
    th = [0.3, 0.7, -0.4, -0.2]
    diag = quad(Q, all_bits(p.n)) - c
    mine = np.abs(_qaoa_state(th, 2, diag, p.n)) ** 2 @ diag
    ref = cq.load().observe(_qaoa_kernel(), _spin_op(h, pairs, j), th, p.n, 2, h.tolist(), pairs, j).expectation()
    assert mine == pytest.approx(ref, abs=1e-8)


@needs_cudaq
def test_qaoa_finds_a_good_portfolio():
    p = problem(2)
    sol, ex = solve(p, "qaoa"), solve(p, "exact")
    assert sol.objective <= 0.9 * ex.objective
    assert sol.info["p_good"] > sol.info["p_good_uniform"]
