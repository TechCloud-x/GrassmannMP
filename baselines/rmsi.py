
from __future__ import annotations
import numpy as np
from baselines.base import BaselineLearner
from common.variables import BANDIT_T

K = 50
GAMMA = 0.1


class RegretMinimizationSideInfo(BaselineLearner):
    name = "Anonymous NeurIPS 2024"
    citation = "Anonymous, 'Regret Minimization in Stackelberg Games with Side Information,' NeurIPS 2024"

    def __init__(self, game, device=None, **kwargs):
        super().__init__(game, device, **kwargs)
        self._arms = self._grid(K, self.a_lower, self.a_upper)
        self._weights = np.ones(K, dtype=float)
        self._last_arm: int = 0

    def _probs(self) -> np.ndarray:
        w = self._weights
        return (1.0 - GAMMA) * w / w.sum() + GAMMA / K

    def select_action(self, t: int) -> float:
        probs = self._probs()
        self._last_arm = int(np.random.choice(K, p=probs))
        return float(self._arms[self._last_arm])

    def update(self, t, a, b, p, r_leader, r_follower) -> None:
        i = self._last_arm
        probs = self._probs()

        r_norm = r_leader / np.sqrt(BANDIT_T)
        self._weights[i] *= np.exp(GAMMA * r_norm / (K * probs[i]))
