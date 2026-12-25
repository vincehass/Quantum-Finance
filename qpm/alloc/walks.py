"""Quantum-walk tools.

qsw_weights     quantum stochastic walk over the candidate graph (Chang et al.,
                arXiv:2507.03963, Eqs. 2 and 4-7). The stationary density
                matrix's diagonal is the target weight vector.
JumpWalk        learnable discrete-time quantum walk on a 16-point line,
                fitted to the distribution of price moves around catalysts.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

from ..quantum import cudaq_backend


def qsw_weights(mean: np.ndarray, cov: np.ndarray, omega: float = 0.4, alpha: float = 2.0,
                beta: float = 2.0, hold: float = 1.0, damp: float = 0.85) -> np.ndarray:
    """omega = 1 is a classical random walk, omega -> 0 is nearly coherent.

    `alpha` favours assets with a high return/risk ratio, `beta` penalises
    moves between correlated assets, `hold` sets self-loop strength.
    """
    n = len(mean)
    if n == 1:
        return np.ones(1)
    if not 0 < omega <= 1:
        raise ValueError("omega must be in (0, 1]; a unique stationary state needs some decoherence")
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    sr = mean / sd
    corr = cov / np.outer(sd, sd)
    W = np.exp(np.clip(alpha * sr[None] - beta * corr, -30, 30))
    np.fill_diagonal(W, np.exp(np.clip(hold * sr, -30, 30)))
    P = W / W.sum(1, keepdims=True)
    G = damp * P + (1 - damp) / n                               # row-stochastic
    off = corr[~np.eye(n, dtype=bool)]
    H = (corr - off.min()) / max(np.ptp(off), 1e-9)
    np.fill_diagonal(H, -sr)
    # Vectorised GKLS generator (row-major). Jumps |j><i| at rate G[i, j].
    I = np.eye(n)
    L = -1j * (1 - omega) * (np.kron(H, I) - np.kron(I, H.T))
    out = G.sum(1)                                              # total rate out of i
    for i in range(n):
        for j in range(n):
            L[j * n + j, i * n + i] += omega * G[i, j]
    L -= omega * 0.5 * (np.kron(np.diag(out), I) + np.kron(I, np.diag(out)))
    A = np.vstack([L, I.reshape(1, -1)])                        # trace one
    rho = np.linalg.lstsq(A, np.r_[np.zeros(n * n), 1.0].astype(complex), rcond=None)[0].reshape(n, n)
    w = np.clip(np.real(np.diag(rho)), 0, None)
    return w / w.sum()


POS = 16


def _shift() -> np.ndarray:
    """Coin-conditioned step on |coin, position>, reflecting at both ends."""
    S = np.zeros((2 * POS, 2 * POS))
    for x in range(POS):
        S[(POS + x + 1) if x < POS - 1 else x, POS + x] = 1     # coin 1 moves up
        S[(x - 1) if x > 0 else POS, x] = 1                     # coin 0 moves down
    return S


def _coin(a, b, c) -> np.ndarray:
    """CUDA-Q's u3(theta, phi, lambda)."""
    return np.array([[np.cos(a / 2), -np.exp(1j * c) * np.sin(a / 2)],
                     [np.exp(1j * b) * np.sin(a / 2), np.exp(1j * (b + c)) * np.cos(a / 2)]])


@lru_cache(maxsize=1)
def _walk_kernel():
    cudaq = cudaq_backend.load()
    cudaq.register_operation("qpm_walk_shift", _shift().astype(complex))

    @cudaq.kernel
    def walk(params: list[float], rounds: int, coins: int, start: int):
        q = cudaq.qvector(5)   # q[0] is the coin, q[1..4] the position
        for i in range(4):
            if (start >> (3 - i)) % 2 == 1:
                x(q[1 + i])  # noqa: F821
        h(q[4])  # noqa: F821
        u3(params[0], params[1], params[2], q[0])  # noqa: F821
        for r in range(rounds):
            for k in range(coins):
                u3(params[3 + 3 * k], params[4 + 3 * k], params[5 + 3 * k], q[0])  # noqa: F821
                qpm_walk_shift(q[0], q[1], q[2], q[3], q[4])  # noqa: F821

    return walk


@dataclass
class JumpWalk:
    params: np.ndarray
    centers: np.ndarray        # value of each position, in logit units
    target: np.ndarray
    fitted: np.ndarray
    rounds: int
    coins: int

    @staticmethod
    def _probs(params, rounds, coins, start) -> np.ndarray:
        psi = np.zeros((2, POS), complex)
        # Two neighbouring start points: from a single one the walker would
        # only ever reach positions of one parity.
        psi[0, start], psi[0, start + 1] = 2**-0.5, 2**-0.5
        psi = _coin(*params[:3]) @ psi
        S = _shift()
        for _ in range(rounds):
            for k in range(coins):
                psi = (S @ (_coin(*params[3 + 3 * k:6 + 3 * k]) @ psi).ravel()).reshape(2, POS)
        return (np.abs(psi) ** 2).sum(0)

    @staticmethod
    def fit(moves: np.ndarray, rounds: int = 3, coins: int = 3, restarts: int = 3,
            seed: int = 0) -> "JumpWalk":
        """Fit to observed moves by minimising squared CDF error (Cramer distance)."""
        lim = max(np.quantile(np.abs(moves), 0.995), 1e-6)
        edges = np.linspace(-lim, lim, POS + 1)
        target = np.histogram(np.clip(moves, -lim, lim), edges)[0] / len(moves)
        F, start = np.cumsum(target), POS // 2
        f = lambda v: float(((np.cumsum(JumpWalk._probs(v, rounds, coins, start)) - F) ** 2).sum())
        rng = np.random.default_rng(seed)
        best = min((minimize(f, rng.uniform(0, np.pi, 3 + 3 * coins), method="L-BFGS-B",
                             options={"maxiter": 200}) for _ in range(restarts)), key=lambda r: r.fun)
        return JumpWalk(best.x, 0.5 * (edges[1:] + edges[:-1]), target,
                        JumpWalk._probs(best.x, rounds, coins, start), rounds, coins)

    def sample_cudaq(self, shots: int = 2000) -> np.ndarray:
        """Position frequencies from the CUDA-Q circuit."""
        cudaq = cudaq_backend.load()
        c = cudaq.sample(_walk_kernel(), self.params.tolist(), self.rounds, self.coins, POS // 2,
                         shots_count=shots)
        out = np.zeros(POS)
        for bits, k in c.items():
            out[int(bits[1:5], 2)] += k
        return out / shots

    def summary(self) -> dict:
        """Tail mass and skew, next to a normal with the same mean and spread."""
        p, x = self.fitted, self.centers
        mu = float(p @ x)
        sd = float(np.sqrt(p @ (x - mu) ** 2)) or 1e-9
        cut = 2 * sd
        return {"mean": mu, "sd": sd, "skew": float(p @ ((x - mu) / sd) ** 3),
                "tail_up": float(p[x - mu > cut].sum()), "tail_down": float(p[mu - x > cut].sum()),
                "tail_normal": float(norm.sf(2)), "tv_fit": float(0.5 * np.abs(p - self.target).sum())}
