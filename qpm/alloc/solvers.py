"""Solvers for the allocation QUBO.

exact    brute force over the feasible set. The reference for every other row.
greedy   add the best ticket until none helps. The classical baseline.
random   best of the same number of uniform feasible draws. If a quantum
         solver does not beat this, its circuit is adding nothing.
qaoa     CUDA-Q kernel with a penalty for conflicting sizes. On simulators the
         angles are tuned on a numpy replica (tested against CUDA-Q) because a
         CPU statevector run takes ~0.3 s; hardware targets use observe().
qchop    two-stage Q-CHOP (Perlin et al., arXiv:2403.05653). NVIDIA's notebook
         describes the method but its code is proprietary, so this is written
         from the paper: Eqs. (7), (9), (10) and (11).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

from ..quantum import cudaq_backend
from .problem import Problem, all_bits, penalised, quad, qubo_to_ising


@dataclass
class Solution:
    method: str
    bits: list[int]
    objective: float
    tickets: list[int]
    ms: float
    info: dict = field(default_factory=dict)


def _finish(p: Problem, method: str, bits, t0: float, **info) -> Solution:
    x = np.asarray(bits, float)
    return Solution(method, [int(b) for b in x], float(x @ p.Q @ x), p.tickets(x).tolist(),
                    1000 * (time.perf_counter() - t0), info)


def _index_bits(i: int, n: int) -> np.ndarray:
    return ((int(i) >> np.arange(n - 1, -1, -1)) & 1).astype(int)


def solve_exact(p: Problem, **_) -> Solution:
    t0 = time.perf_counter()
    e = np.where(p.feasible(), p.energies(), np.inf)
    return _finish(p, "exact", _index_bits(np.argmin(e), p.n), t0)


def solve_greedy(p: Problem, **_) -> Solution:
    """Repeatedly make the single size change that helps most."""
    t0 = time.perf_counter()
    k = len(p.sizes)
    x, cur = np.zeros(p.n), 0.0
    while True:
        best, move = cur - 1e-12, None
        for i in range(p.n // k):
            for s in range(k + 1):
                y = x.copy()
                y[i * k:(i + 1) * k] = 0
                if s < k:
                    y[i * k + s] = 1
                v = y @ p.Q @ y
                if v < best:
                    best, move = v, y
        if move is None:
            return _finish(p, "greedy", x, t0)
        x, cur = move, best


def solve_random(p: Problem, shots: int = 1000, seed: int = 0, **_) -> Solution:
    t0 = time.perf_counter()
    idx = np.random.default_rng(seed).choice(np.flatnonzero(p.feasible()), shots)
    e = p.energies()
    return _finish(p, "random", _index_bits(idx[np.argmin(e[idx])], p.n), t0, shots=shots)


# --------------------------------------------------------------------- QAOA

@lru_cache(maxsize=1)
def _qaoa_kernel():
    cudaq = cudaq_backend.load()

    @cudaq.kernel
    def qaoa(theta: list[float], n: int, layers: int, hz: list[float],
             pairs: list[int], jz: list[float]):
        q = cudaq.qvector(n)
        h(q)  # noqa: F821
        for l in range(layers):
            gamma = theta[l]
            beta = theta[l + layers]
            for i in range(n):
                rz(2.0 * gamma * hz[i], q[i])  # noqa: F821
            for k in range(len(jz)):
                x.ctrl(q[pairs[2 * k]], q[pairs[2 * k + 1]])  # noqa: F821
                rz(2.0 * gamma * jz[k], q[pairs[2 * k + 1]])  # noqa: F821
                x.ctrl(q[pairs[2 * k]], q[pairs[2 * k + 1]])  # noqa: F821
            for i in range(n):
                rx(2.0 * beta, q[i])  # noqa: F821

    return qaoa


def _spin_op(h, pairs, j):
    from cudaq import spin
    op = 0.0 * spin.z(0)
    for i, c in enumerate(h):
        op += float(c) * spin.z(i)
    for k, c in enumerate(j):
        op += float(c) * spin.z(pairs[2 * k]) * spin.z(pairs[2 * k + 1])
    return op


def _qaoa_state(theta, layers: int, diag: np.ndarray, n: int) -> np.ndarray:
    """Numpy replica of the QAOA kernel for a diagonal cost."""
    psi = np.full(2**n, 2 ** (-n / 2), complex)
    for l in range(layers):
        psi = psi * np.exp(-1j * theta[l] * diag)
        c, s = np.cos(theta[l + layers]), -1j * np.sin(theta[l + layers])
        for j in range(n):
            v = psi.reshape(2**j, 2, -1)
            psi = np.stack([c * v[:, 0] + s * v[:, 1], s * v[:, 0] + c * v[:, 1]], 1).ravel()
    return psi


def _counts_solution(p: Problem, method: str, counts: dict[str, int], t0, **info) -> Solution:
    """Best measured feasible string, plus how often the optimum was measured."""
    total = sum(counts.values())
    e, feas = p.energies(), p.feasible()
    idx = {int(s, 2): c for s, c in counts.items()}
    ok = {i: c for i, c in idx.items() if feas[i]}
    best_e = e[feas].min()
    info |= {"shots": total, "p_feasible": sum(ok.values()) / total,
             "p_optimal": sum(c for i, c in ok.items() if e[i] <= best_e + 1e-9) / total,
             "p_optimal_uniform": float((e[feas] <= best_e + 1e-9).sum() / feas.sum()),
             # Within 10% of the optimum. Near-ties make p_optimal alone misleading.
             "p_good": sum(c for i, c in ok.items() if e[i] <= 0.9 * best_e) / total,
             "p_good_uniform": float((e[feas] <= 0.9 * best_e).sum() / feas.sum())}
    if not ok:
        return _finish(p, method, solve_greedy(p).bits, t0, fallback="greedy", **info)
    return _finish(p, method, _index_bits(min(ok, key=lambda i: e[i]), p.n), t0, **info)


def solve_qaoa(p: Problem, layers: int = 3, shots: int = 1000, maxiter: int = 150,
               penalty: float | None = None, seed: int = 0, **_) -> Solution:
    cudaq = cudaq_backend.load()
    cudaq.set_random_seed(seed + 1)
    t0 = time.perf_counter()
    spread = np.abs(np.diag(p.Q)).max() or 1.0
    Q = penalised(p, 3 * spread if penalty is None else penalty) / spread   # 1 x spread lets doubled sizes win
    h, J, _c = qubo_to_ising(Q)
    ij = np.argwhere(np.triu(np.abs(J) > 1e-12, 1))
    pairs, j = ij.ravel().tolist(), J[ij[:, 0], ij[:, 1]].tolist()
    args = (p.n, layers, h.tolist(), pairs or [0, 0], j or [0.0])
    kernel, evals = _qaoa_kernel(), 0
    simulated = cudaq_backend.target_name() in cudaq_backend.SIMULATORS
    diag = quad(Q, all_bits(p.n)) - _c if simulated else None
    ham = None if simulated else _spin_op(h, pairs, j)

    def cost(theta):
        nonlocal evals
        evals += 1
        if simulated:
            return float(np.abs(_qaoa_state(theta, layers, diag, p.n)) ** 2 @ diag)
        return cudaq.observe(kernel, ham, theta.tolist(), *args).expectation()

    ramp = (np.arange(layers) + 0.5) / layers
    x0 = np.concatenate([0.8 * ramp, 0.6 * (1 - ramp)])
    # The kernel applies rx(2 beta), and H = sum X has its top eigenstate at
    # |+>, so the mixer angle is negative when minimising the cost.
    x0[layers:] *= -1
    res = minimize(cost, x0, method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.2})
    counts = cudaq.sample(kernel, res.x.tolist(), *args, shots_count=shots)
    return _counts_solution(p, "qaoa", dict(counts.items()), t0, layers=layers,
                            evaluations=evals, target=cudaq_backend.target_name())


# ------------------------------------------------------------------- Q-CHOP

def _walsh(f: np.ndarray) -> np.ndarray:
    """Coefficients c_S with f(x) = sum_S c_S prod_{j in S} z_j."""
    a = f.astype(float).copy()
    step = 1
    while step < len(a):
        a = a.reshape(-1, 2, step)
        a = np.stack([a[:, 0] + a[:, 1], a[:, 0] - a[:, 1]], 1).ravel()
        step *= 2
    return a / len(f)


def _qchop_evolve(p: Problem, f_obj: np.ndarray, start: int, T: float, dt: float,
                  engine: str = "statevector"):
    """Evolve |start> under H_con + H_ramp(theta)/lambda, theta: 0 -> pi.

    H_ramp = -H_obj(theta), where Eq. (9) rotates one qubit of each Pauli
    string at a time. It equals cos(theta) H_obj + sin(theta) sum_j X_j D_j
    with diagonal D_j, so each split step is exact per qubit.
    `dt` must stay below pi / max(H_con); larger steps alias the constraint
    energy and leak out of the feasible set. Returns outcome probabilities.
    """
    n = p.n
    c = _walsh(f_obj)
    c[0] = 0.0
    nz = np.abs(c) > 1e-12 * max(np.abs(c).max(), 1e-300)
    norm = np.sqrt(np.mean(c[nz] ** 2)) if nz.any() else 1.0   # Eq. (19)
    c = c / norm
    diag = _walsh(c) * len(c)                                  # normalised objective
    # lambda = ||H_obj|| / gap(H_con), half the Sec. III A bound. The paper's
    # simpler lambda = N suits its sparse objectives; a dense covariance has a
    # much larger norm and would push the state out of the feasible set.
    lam = LAMBDA * np.abs(diag).max()
    steps = int(np.ceil(T / dt))
    dt = T / steps
    if engine == "cudaq":
        return _qchop_cudaq(p, norm, start, lam, dt, steps)
    idx = np.arange(2**n)
    size = all_bits(n).sum(1)
    con = p.violations()
    weights = np.where(size > 0, c / np.maximum(size, 1), 0)
    Ds = []
    for j in range(n):
        has = (idx >> (n - 1 - j)) & 1
        d = np.zeros(2**n)
        S = idx[has == 1]
        d[S ^ (1 << (n - 1 - j))] = weights[S]
        Ds.append((_walsh(d) * len(d)).reshape(2**j, 2, -1)[:, 0])
    psi = np.zeros(2**n, complex)
    psi[start] = 1.0
    for s in range(steps):
        th = np.pi * (s + 0.5) / steps
        half = np.exp(-0.5j * dt * (con - np.cos(th) * diag / lam))
        psi = psi * half
        g = -np.sin(th) / lam * dt
        for m in range(n):                                     # sweep direction alternates
            j = m if s % 2 == 0 else n - 1 - m
            v = psi.reshape(2**j, 2, -1)
            a = g * Ds[j]
            cs, sn = np.cos(a), -1j * np.sin(a)
            out = np.empty_like(v)
            out[:, 0] = cs * v[:, 0] + sn * v[:, 1]
            out[:, 1] = sn * v[:, 0] + cs * v[:, 1]
            psi = out.ravel()
        psi = psi * half
    pr = np.abs(psi) ** 2
    return pr / pr.sum()


LAMBDA = 1.0


@lru_cache(maxsize=1)
def _qchop_kernel():
    cudaq = cudaq_backend.load()

    @cudaq.kernel
    def qchop(n: int, start: list[int], steps: int, dt: float, conz: list[float],
              conzz: list[float], hz: list[float], jz: list[float], pairs: list[int],
              cosines: list[float], sines: list[float]):
        """Gate-level Q-CHOP for a quadratic objective, second-order splitting."""
        q = cudaq.qvector(n)
        for i in range(n):
            if start[i] == 1:
                x(q[i])  # noqa: F821
        for s in range(steps):
            co = cosines[s]
            si = sines[s]
            for part in range(2):
                for i in range(n):
                    rz(dt * (conz[i] - co * hz[i]), q[i])  # noqa: F821
                for k in range(len(jz)):
                    x.ctrl(q[pairs[2 * k]], q[pairs[2 * k + 1]])  # noqa: F821
                    rz(dt * (conzz[k] - co * jz[k]), q[pairs[2 * k + 1]])  # noqa: F821
                    x.ctrl(q[pairs[2 * k]], q[pairs[2 * k + 1]])  # noqa: F821
                if part == 0:
                    for m in range(n):
                        i = m
                        if s % 2 == 1:
                            i = n - 1 - m
                        # exp(-i a X_i D_i) with D_i = h_i + sum_k J_ik Z_k / 2
                        h(q[i])  # noqa: F821
                        rz(-2.0 * si * dt * hz[i], q[i])  # noqa: F821
                        for k in range(len(jz)):
                            a = pairs[2 * k]
                            b = pairs[2 * k + 1]
                            if a == i:
                                x.ctrl(q[b], q[i])  # noqa: F821
                                rz(-si * dt * jz[k], q[i])  # noqa: F821
                                x.ctrl(q[b], q[i])  # noqa: F821
                            if b == i:
                                x.ctrl(q[a], q[i])  # noqa: F821
                                rz(-si * dt * jz[k], q[i])  # noqa: F821
                                x.ctrl(q[a], q[i])  # noqa: F821
                        h(q[i])  # noqa: F821

    return qchop


def _qchop_cudaq(p: Problem, norm, start, lam, dt, steps):
    cudaq = cudaq_backend.load()
    n = p.n
    h, J, _ = qubo_to_ising(p.Q)
    ch, cJ, _ = qubo_to_ising(p.conflicts)
    iu = np.argwhere(np.triu(np.ones((n, n)), 1) > 0)
    pick = lambda A: A[iu[:, 0], iu[:, 1]]
    th = np.pi * (np.arange(steps) + 0.5) / steps
    args = (n, _index_bits(start, n).tolist(), steps, dt, ch.tolist(), pick(cJ).tolist(),
            (h / norm / lam).tolist(), (pick(J) / norm / lam).tolist(), iu.ravel().tolist(),
            np.cos(th).tolist(), np.sin(th).tolist())
    amp = np.array(cudaq.get_state(_qchop_kernel(), *args))
    pr = np.abs(amp.reshape([2] * n).transpose(list(range(n))[::-1]).ravel()) ** 2
    return pr / pr.sum()


def solve_qchop(p: Problem, shots: int = 1000, T: float = 400.0, dt: float = 0.25,
                engine: str = "statevector", seed: int = 0, **_) -> Solution:
    """Stage 1 starts from the empty portfolio, which is always feasible, and
    minimises -(H - E_empty)^2 to find an extreme portfolio. Stage 2 starts
    from the worst one seen and ends at the best. Stage 1 has four-body terms
    and always runs on the numpy engine; stage 2 can run as a CUDA-Q circuit
    (engine="cudaq"), which is practical on a GPU target.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    e, feas, n = p.energies(), p.feasible(), p.n

    def measure(pr):
        c = rng.multinomial(shots, pr)
        return {format(k, f"0{n}b"): int(c[k]) for k in np.flatnonzero(c)}

    one = measure(_qchop_evolve(p, -(e - e[0]) ** 2, 0, T, dt))
    seen = [int(s, 2) for s in one if feas[int(s, 2)]] + [0]
    worst = max(seen, key=lambda i: e[i])
    two = measure(_qchop_evolve(p, e, worst, T, dt, engine))
    sol = _counts_solution(p, "qchop", two, t0, engine=engine, stages=2)
    top = min(seen, key=lambda i: e[i])
    if e[top] < sol.objective - 1e-12:
        sol = _finish(p, "qchop", _index_bits(top, n), t0, **sol.info, best_stage=1)
    return sol


SOLVERS = {"exact": solve_exact, "greedy": solve_greedy, "random": solve_random,
           "qaoa": solve_qaoa, "qchop": solve_qchop}


def solve(p: Problem, method: str = "qchop", **kw) -> Solution:
    if method not in SOLVERS:
        raise ValueError(f"unknown solver {method!r}; choose from {sorted(SOLVERS)}")
    if method == "qaoa" and not cudaq_backend.available():
        raise cudaq_backend.CudaqUnavailable("QAOA needs CUDA-Q")
    return SOLVERS[method](p, **kw)
