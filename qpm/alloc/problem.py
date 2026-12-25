"""Turn sampled scenarios into a small constrained QUBO.

Each candidate is one side of a market (YES or NO). It can be bought in one of
a few ticket sizes, or not at all, so the bits of a candidate are mutually
exclusive: x_{i,s} x_{i,s'} = 0. With four candidates and three sizes the
register is 12 qubits, the same width as the Born machine.

Exclusivity is the independent-set constraint Q-CHOP was designed around:
flipping one bit moves between feasible portfolios. A budget written as
sum(x) = k does not have that property. Its feasible states are two flips
apart, and Q-CHOP then barely moves in any reasonable runtime. The bankroll
cap is therefore applied afterwards, when orders are cut (`strategy.plan`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SIZES = (1, 2, 4)


@dataclass
class Candidate:
    market: str
    side: str                # "YES" or "NO"
    unit_cost: list[float]   # average dollars per share at each size, fees included
    fair: float              # shrunk fair value of this side
    scenarios: np.ndarray    # (K,) value of this side in each joint scenario
    meta: dict = field(default_factory=dict)


@dataclass
class Problem:
    Q: np.ndarray            # upper-triangular QUBO
    sizes: tuple[int, ...]
    candidates: list[Candidate]

    @property
    def n(self) -> int:
        return self.Q.shape[0]

    @property
    def conflicts(self) -> np.ndarray:
        """Upper-triangular 0/1 matrix of forbidden pairs."""
        s = len(self.sizes)
        return np.triu(np.kron(np.eye(self.n // s), np.ones((s, s))), 1)

    def energies(self) -> np.ndarray:
        """Objective of every bit string; bit 0 is the most significant."""
        return quad(self.Q, all_bits(self.n))

    def violations(self) -> np.ndarray:
        return quad(self.conflicts, all_bits(self.n))

    def feasible(self) -> np.ndarray:
        return self.violations() == 0

    def tickets(self, bits) -> np.ndarray:
        b = np.asarray(bits).reshape(-1, len(self.sizes))
        return (b @ np.asarray(self.sizes)).astype(int)


def all_bits(n: int) -> np.ndarray:
    return ((np.arange(2**n)[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(float)


def quad(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    return ((x @ A) * x).sum(1)


def payoff_covariance(cands: list[Candidate]) -> np.ndarray:
    """Covariance of $1 payoffs at resolution, not just of prices at the horizon.

    Positions may be held until they settle at 0 or 1, so each one also carries
    the leftover Bernoulli variance E[p(1-p)]. That part is given the same
    correlation as the scenarios. Different events are treated as independent.
    """
    S = np.stack([c.scenarios for c in cands])
    cl = np.array([str(c.meta.get("cluster", "")) for c in cands])
    same = cl[:, None] == cl[None]
    cov = np.atleast_2d(np.cov(S)) * same
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    left = np.sqrt((S * (1 - S)).mean(1))
    return cov + cov / np.outer(sd, sd) * np.outer(left, left)


def build_problem(cands: list[Candidate], risk_aversion: float = 2.0,
                  ticket_fraction: float = 0.02, sizes: tuple[int, ...] = SIZES) -> Problem:
    """Minimise -(mean profit) + (risk_aversion * ticket_fraction / 2) * variance.

    Units are tickets. A ticket is `ticket_fraction` of the bankroll, so this
    is the second-order expansion of expected log wealth: risk_aversion = 1 is
    full Kelly and 2 is half Kelly.
    """
    if not cands:
        raise ValueError("no candidates to allocate")
    mean, w = [], []
    for c in cands:
        if len(c.unit_cost) != len(sizes):
            raise ValueError(f"{c.market}: need one unit cost per size {sizes}")
        for s, cost in zip(sizes, c.unit_cost):
            mean.append(s * (c.fair / cost - 1))
            w.append(s / cost)
    w = np.array(w)
    cov = np.outer(w, w) * np.kron(payoff_covariance(cands), np.ones((len(sizes),) * 2))
    risk = risk_aversion * ticket_fraction
    Q = np.triu(risk * cov, 1) + np.diag(-np.array(mean) + 0.5 * risk * np.diag(cov))
    p = Problem(Q, tuple(sizes), cands)
    p.Q = np.where(p.conflicts > 0, 0.0, Q)   # those pairs never occur
    return p


def qubo_to_ising(Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """x = (1 - z)/2. Returns h, upper-triangular J and the constant."""
    d, U = np.diag(Q), np.triu(Q, 1)
    h = -0.5 * d - 0.25 * (U.sum(1) + U.sum(0))
    return h, 0.25 * U, float(0.5 * d.sum() + 0.25 * U.sum())


def penalised(problem: Problem, weight: float) -> np.ndarray:
    return problem.Q + weight * problem.conflicts
