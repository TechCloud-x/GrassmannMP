
from __future__ import annotations
import numpy as np
from baselines.base import BaselineLearner

K = 50
LAMBDA = 1.0
V = 0.25
RHO = 2.0


def _phi(a: np.ndarray) -> np.ndarray:

    a = np.asarray(a, dtype=float).ravel()
    return np.column_stack([np.ones_like(a), a, a ** 2])


class GeometryAwareThompsonSampling(BaselineLearner):
    name = "Anonymous. ICLR 2025"
    citation = "Anonymous, 'Geometry-aware approaches for balancing performance and theoretical guarantees in linear bandits,' ICLR 2025"

    def __init__(self, game, device=None, **kwargs):
        super().__init__(game, device, **kwargs)
        self._arms = self._grid(K, self.a_lower, self.a_upper)
        self._B = LAMBDA * np.eye(3, dtype=float)
        self._f = np.zeros(3, dtype=float)

    def select_action(self, t: int) -> float:
        Sigma = np.linalg.inv(self._B)
        mu = Sigma @ self._f


        eigvals, eigvecs = np.linalg.eigh(Sigma)

        v1 = eigvecs[:, -1:] * np.sqrt(RHO - 1.0)
        Sigma_inflated = V ** 2 * (Sigma + v1 @ v1.T)

        theta = np.random.multivariate_normal(mu, Sigma_inflated)
        Phi = _phi(self._arms)
        scores = Phi @ theta
        best = np.argmax(scores)
        a = float(self._arms[best])
        if not np.isfinite(a):
            a = (self.a_lower + self.a_upper) / 2.0
        return a

    def update(self, t, a, b, p, r_leader, r_follower) -> None:
        x = np.array([1.0, a, a ** 2])
        self._B += np.outer(x, x)
        self._f += x * r_leader
