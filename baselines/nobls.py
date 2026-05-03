
from __future__ import annotations
import numpy as np
from baselines.base import BaselineLearner
from games.npg import reactive_riskless_follower_strategy

K = 50
ALPHA = 0.5
LAMBDA = 1.0
D = 4


def _phi(a: float, p_hat: float) -> np.ndarray:

    return np.array([1.0, a, a ** 2, a * p_hat], dtype=float)


class NearlyOptimalBanditStackelberg(BaselineLearner):
    name = "Anonymous. ICLR 2026"
    citation = "Anonymous, 'Nearly-Optimal Bandit Learning in Stackelberg Games with Side Information,' ICLR 2026"

    def __init__(self, game, device=None, **kwargs):
        super().__init__(game, device, **kwargs)
        self._arms = self._grid(K, self.a_lower, self.a_upper)
        self._A = LAMBDA * np.eye(D, dtype=float)
        self._b = np.zeros(D, dtype=float)
        self._theta = np.zeros(D, dtype=float)

    def _p_hat(self, a: float) -> float:

        _, p = reactive_riskless_follower_strategy(self.game.get_history(), a)
        return float(p)

    def select_action(self, t: int) -> float:
        A_inv = np.linalg.inv(self._A)
        scores = np.empty(K, dtype=float)
        for i, a in enumerate(self._arms):
            phi = _phi(a, self._p_hat(a))
            exploit = float(self._theta @ phi)
            explore = ALPHA * float(np.sqrt(phi @ A_inv @ phi))
            scores[i] = exploit + explore
        return float(self._arms[np.argmax(scores)])

    def update(self, t, a, b, p, r_leader, r_follower) -> None:
        phi = _phi(a, float(p))
        self._A += np.outer(phi, phi)
        self._b += phi * r_leader
        self._theta = np.linalg.inv(self._A) @ self._b
