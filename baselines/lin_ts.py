
from __future__ import annotations
import numpy as np
from baselines.base import BaselineLearner

K = 50
LAMBDA = 1.0
V = 0.25

def _phi(a: np.ndarray) -> np.ndarray:

    a = np.asarray(a, dtype=float).ravel()
    return np.column_stack([np.ones_like(a), a])


class LinearThompsonSampling(BaselineLearner):
    name = "Anonymous. ICML 2013"
    citation = "Anonymous, 'Thompson Sampling for Contextual Bandits with Linear Payoffs,' ICML 2013"

    def __init__(self, game, device=None, **kwargs):
        super().__init__(game, device, **kwargs)
        self._arms = self._grid(K, self.a_lower, self.a_upper)

        self._B = LAMBDA * np.eye(2, dtype=float)
        self._f = np.zeros(2, dtype=float)

    def select_action(self, t: int) -> float:
        Sigma = np.linalg.inv(self._B)
        mu = Sigma @ self._f

        theta = np.random.multivariate_normal(mu, V ** 2 * Sigma)
        Phi = _phi(self._arms)
        scores = Phi @ theta
        return float(self._arms[np.argmax(scores)])

    def update(self, t, a, b, p, r_leader, r_follower) -> None:
        x = np.array([1.0, a])
        self._B += np.outer(x, x)
        self._f += x * r_leader
