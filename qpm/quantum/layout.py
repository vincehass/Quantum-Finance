"""Circuit layout shared by the torch simulator and the CUDA-Q kernel.

The register is a grid with one row per market and `bits` columns. For four
markets with three bits each, the CNOT schedule below is exactly the HEP18
layout in Appendix C of the Quantum-JEPA paper: 12 qubits, 4 body layers,
60 RY rotations and 20 CNOTs.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CircuitLayout:
    markets: int = 4
    bits: int = 3
    layers: int = 4
    entangled: bool = True

    @property
    def n(self) -> int:
        return self.markets * self.bits

    @property
    def n_angles(self) -> int:
        return self.n * (self.layers + 1)

    def qubit(self, market: int, bit: int) -> int:
        return market * self.bits + bit

    def cnots(self, layer: int) -> list[tuple[int, int]]:
        """Ordered (control, target) pairs applied after the RYs of `layer`."""
        if not self.entangled:
            return []
        m, b = self.markets, self.bits
        kind = layer % 4
        if kind in (0, 2):  # inside each market
            c = 0 if kind == 0 else 1
            if b < c + 2:
                return []
            return [(self.qubit(r, c), self.qubit(r, c + 1)) for r in range(m)]
        if m < 2:
            return []
        start = 0 if kind == 1 else 1  # across linked markets
        rows = [(r, (r + 1) % m) for r in range(start, m if start and m > 2 else m - 1, 2)]
        return [(self.qubit(a, k), self.qubit(z, k)) for k in range(b) for a, z in rows]

    def flat_cnots(self) -> tuple[list[int], list[int]]:
        """Flattened pairs and per-layer offsets, as CUDA-Q kernel arguments."""
        pairs: list[int] = []
        offsets = [0]
        for layer in range(self.layers):
            for c, t in self.cnots(layer):
                pairs += [c, t]
            offsets.append(len(pairs) // 2)
        return pairs, offsets
