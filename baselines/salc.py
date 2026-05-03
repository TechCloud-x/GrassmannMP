
from __future__ import annotations
import numpy as np
from baselines.base import BaselineLearner

K = 50
REG_LAMBDA = 1e-3


def _phi(a: np.ndarray) -> np.ndarray:

    a = np.asarray(a, dtype=float)
    return np.column_stack([np.ones_like(a), a, a ** 2])


class StrategyAwareLinearClassifier(BaselineLearner):
    name = "Grinder"
    citation = "Anonymous 'Learning Strategy-Aware Linear Classifiers,' NeurIPS 2020"

    def __init__(self, game, device=None, **kwargs):
        super().__init__(game, device, **kwargs)
        self._arms = self._grid(K, self.a_lower, self.a_upper)
        self._w = np.zeros(3, dtype=float)

    def _fit(self, prices: np.ndarray, rewards: np.ndarray) -> None:
        if len(prices) == 0:
            return
        X = _phi(prices)
        A = X.T @ X + REG_LAMBDA * np.eye(3)
        self._w = np.linalg.pinv(A) @ (X.T @ rewards)

    def select_action(self, t: int) -> float:

        if t < K:
            return float(self._arms[t % K])
        pred = _phi(self._arms) @ self._w
        best_val = np.max(pred)
        candidates = np.where(np.isclose(pred, best_val))[0]
        return float(self._arms[np.random.choice(candidates)])

    def update(self, t, a, b, p, r_leader, r_follower) -> None:
        prices, rewards = self.history_arrays()
        self._fit(prices, rewards)
