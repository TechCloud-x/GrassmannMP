
from __future__ import annotations
import numpy as np
from baselines.base import BaselineLearner

K = 50
C_UCB = 1.0


class OmniscientFollowerUCB(BaselineLearner):
    name = "Anonymous. ICML 2023"
    citation = "Anonymous, 'Online Learning in Stackelberg Games with an Omniscient Follower,' ICML 2023"

    def __init__(self, game, device=None, **kwargs):
        super().__init__(game, device, **kwargs)
        self._arms = self._grid(K, self.a_lower, self.a_upper)
        self._counts = np.zeros(K, dtype=float)
        self._means = np.zeros(K, dtype=float)

        self._last_arm: int = 0

    def select_action(self, t: int) -> float:

        if t < K:
            self._last_arm = t
            return float(self._arms[t])
        scores = self._means + C_UCB * np.sqrt(np.log(t + 1) / np.maximum(self._counts, 1))
        self._last_arm = int(np.argmax(scores))
        return float(self._arms[self._last_arm])

    def update(self, t, a, b, p, r_leader, r_follower) -> None:
        i = self._last_arm
        self._counts[i] += 1

        self._means[i] += (r_leader - self._means[i]) / self._counts[i]
