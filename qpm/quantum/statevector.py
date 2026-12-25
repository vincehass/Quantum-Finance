"""Batched, differentiable RY/CNOT simulator in torch.

RY and CNOT are real matrices, so amplitudes stay real. This is the
"ideal-gradient" backend: autograd reaches every rotation angle through the
Born log-probabilities. `tests/test_quantum.py` checks it against CUDA-Q.
Qubit 0 is the most significant bit of the basis index.
"""
from __future__ import annotations

import torch

from .layout import CircuitLayout


def _ry_layer(state: torch.Tensor, angles: torch.Tensor, n: int, group: int = 3) -> torch.Tensor:
    """Apply RY to every qubit, fusing `group` neighbours into one small matrix."""
    batch = state.shape[0]
    c, s = torch.cos(angles / 2), torch.sin(angles / 2)
    gates = torch.stack((torch.stack((c, -s), -1), torch.stack((s, c), -1)), -2)  # (B, n, 2, 2)
    for q in range(0, n, group):
        g = gates[:, q]
        for j in range(q + 1, min(q + group, n)):
            k = g.shape[-1]
            g = torch.einsum("bij,bkl->bikjl", g, gates[:, j]).reshape(batch, 2 * k, 2 * k)
        # Act on the leading group, then rotate it to the back. After every
        # group has had its turn the qubits are in their original order.
        k = g.shape[-1]
        state = torch.bmm(g, state.reshape(batch, k, -1)).transpose(1, 2)
    return state.reshape(batch, -1)


class BornCircuit:
    def __init__(self, layout: CircuitLayout):
        self.layout = layout
        n = layout.n
        idx = torch.arange(2**n)
        perms = []
        for layer in range(layout.layers):
            perm = idx.clone()
            # Compose |x> -> |CNOT x>. Gates in one layer act on disjoint pairs.
            for c, t in layout.cnots(layer):
                ctrl = (perm >> (n - 1 - c)) & 1
                perm = perm ^ (ctrl << (n - 1 - t))
            perms.append(perm if layout.cnots(layer) else None)
        self.perms = perms
        self.codes = ((idx[:, None] >> torch.arange(n - 1, -1, -1)) & 1).float()

    def amplitudes(self, body: torch.Tensor, terminal: torch.Tensor) -> torch.Tensor:
        """body: (B, L, n) angles; terminal: (n,) or (B, n)."""
        n = self.layout.n
        batch = body.shape[0]
        state = torch.zeros(batch, 2**n, dtype=body.dtype, device=body.device)
        state[:, 0] = 1.0
        for layer in range(self.layout.layers):
            state = _ry_layer(state, body[:, layer], n)
            if self.perms[layer] is not None:
                # Disjoint CNOTs are an involution, so gather == scatter.
                state = state[:, self.perms[layer]]
        if terminal.dim() == 1:
            terminal = terminal.expand(batch, -1)
        return _ry_layer(state, terminal, n)

    def probs(self, body: torch.Tensor, terminal: torch.Tensor) -> torch.Tensor:
        p = self.amplitudes(body, terminal).square()
        return p / p.sum(-1, keepdim=True)

    def index_to_code(self, index: torch.Tensor) -> torch.Tensor:
        return self.codes.to(index.device)[index]

    def code_to_index(self, code: torch.Tensor) -> torch.Tensor:
        n = self.layout.n
        w = 2 ** torch.arange(n - 1, -1, -1, device=code.device)
        return (code.long() * w).sum(-1)
