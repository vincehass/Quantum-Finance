"""CUDA-Q execution of the conditional Born machine.

Import is lazy so that data, UI and paper-trading code still run on machines
without CUDA-Q. Set QPM_CUDAQ_TARGET=nvidia on a GPU host; the default is
qpp-cpu. A hardware target works through the same sampling call.
"""
from __future__ import annotations

import os
import warnings
from functools import lru_cache

import numpy as np

from .layout import CircuitLayout


SIMULATORS = ("qpp-cpu", "nvidia", "nvidia-fp64")


class CudaqUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=1)
def load():
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import cudaq
    except Exception as exc:  # missing wheel or unsupported platform
        raise CudaqUnavailable(str(exc)) from exc
    warnings.filterwarnings("ignore", category=FutureWarning, message=".*CUDA-Q.*")
    cudaq.set_target(os.environ.get("QPM_CUDAQ_TARGET", "qpp-cpu"))
    return cudaq


def available() -> bool:
    try:
        load()
        return True
    except CudaqUnavailable:
        return False


def target_name() -> str:
    return load().get_target().name


@lru_cache(maxsize=1)
def _qcbm_kernel():
    cudaq = load()

    @cudaq.kernel
    def qcbm(n: int, layers: int, body: list[float], terminal: list[float],
             pairs: list[int], offsets: list[int]):
        q = cudaq.qvector(n)
        for l in range(layers):
            for j in range(n):
                ry(body[l * n + j], q[j])  # noqa: F821
            for k in range(offsets[l], offsets[l + 1]):
                x.ctrl(q[pairs[2 * k]], q[pairs[2 * k + 1]])  # noqa: F821
        for j in range(n):
            ry(terminal[j], q[j])  # noqa: F821

    return qcbm


def _args(layout: CircuitLayout, body: np.ndarray, terminal: np.ndarray):
    pairs, offsets = layout.flat_cnots()
    # An empty list has no element type, so the product circuit gets a dummy.
    return (layout.n, layout.layers, np.asarray(body, float).ravel().tolist(),
            np.asarray(terminal, float).ravel().tolist(), pairs or [0, 0], offsets)


def sample_codes(layout: CircuitLayout, body: np.ndarray, terminal: np.ndarray,
                 shots: int, readout_flip: float = 0.0,
                 rng: np.random.Generator | None = None) -> np.ndarray:
    """Return (shots, n) measured bits; column j is qubit j."""
    cudaq = load()
    counts = cudaq.sample(_qcbm_kernel(), *_args(layout, body, terminal), shots_count=shots)
    rows = [np.repeat(np.frombuffer(b.encode(), np.uint8)[None] - 48, c, axis=0)
            for b, c in counts.items()]
    out = np.concatenate(rows).astype(np.int8)
    rng = rng or np.random.default_rng()
    rng.shuffle(out)
    if readout_flip > 0:
        out = out ^ (rng.random(out.shape) < readout_flip)
    return out.astype(np.int8)


def probabilities(layout: CircuitLayout, body: np.ndarray, terminal: np.ndarray) -> np.ndarray:
    """Exact Born probabilities, indexed with qubit 0 as the most significant bit."""
    cudaq = load()
    amp = np.array(cudaq.get_state(_qcbm_kernel(), *_args(layout, body, terminal)))
    n = layout.n
    # CUDA-Q statevectors store qubit 0 as the least significant bit.
    p = np.abs(amp.reshape([2] * n).transpose(list(range(n))[::-1]).ravel()) ** 2
    return p / p.sum()
