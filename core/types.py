from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True, slots=True)
class SpacetimeMetric:
    r"""Represents a full rank-2 metric tensor g_{\mu\nu} on a 4D manifold."""
    tensor: np.ndarray  # Shape (4, 4)

    def inverse(self) -> 'SpacetimeMetric':
        eps = 1e-8
        stabilized = self.tensor + eps * np.eye(4)
        return SpacetimeMetric(tensor=np.linalg.inv(stabilized))

    def contract_vector(self, v: np.ndarray) -> np.ndarray:
        r"""Contracts a vector with the metric: V_\mu = g_{\mu\nu} V^\nu"""
        return np.dot(self.tensor, v)

@dataclass(frozen=True, slots=True)
class QuantumSolitonState:
    """Immutable state carrying the quantum field, metric context, and coordinates."""
    field: np.ndarray
    metric: SpacetimeMetric
    coords: np.ndarray  # [t, x, y, z]
    hbar_eff: float