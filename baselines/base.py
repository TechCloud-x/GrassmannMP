
from __future__ import annotations

import numpy as np
import torch
from abc import ABC, abstractmethod
from typing import Callable, Optional, Sequence

from games.npg import reactive_riskless_follower_strategy
from common.variables import A_LOWER, A_UPPER


class BaselineLearner(ABC):

    name: str = "base"
    citation: str = ""

    def __init__(
        self,
        game,
        device: Optional[torch.device] = None,
        a_lower: float = A_LOWER,
        a_upper: float = A_UPPER,
        follower_fn: Optional[Callable] = None,
    ):
        self.game = game
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.a_lower = a_lower
        self.a_upper = a_upper

        self._follower_fn = follower_fn or reactive_riskless_follower_strategy

        self._burn_in_len = len(game.get_history())


    @abstractmethod
    def select_action(self, t: int) -> float:
        pass

    def follower_response(self, a: float):

        return self._follower_fn(self.game.get_history(), a)

    def update(
        self,
        t: int,
        a: float,
        b: float,
        p: float,
        r_leader: float,
        r_follower: float,
    ) -> None:
        pass


    def run(self, horizon: int) -> dict:
        for t in range(horizon):
            a = float(np.clip(self.select_action(t), self.a_lower, self.a_upper))
            b, p = self.follower_response(a)
            r_leader, r_follower = self.game.sim_iter(a, b, p)
            self.update(t, a, b, p, r_leader, r_follower)

        leader_rewards_full, _ = self.game.get_rewards()
        post_burn = np.asarray(leader_rewards_full[self._burn_in_len:], dtype=float)
        cum = np.cumsum(post_burn)
        return {
            "name": self.name,
            "citation": self.citation,
            "leader_rewards": post_burn,
            "leader_cumulative_rewards": cum,
        }


    @staticmethod
    def _grid(n: int, lo: float, hi: float) -> np.ndarray:

        return np.linspace(lo + 1e-3, hi, n)

    def history_arrays(self) -> tuple[np.ndarray, np.ndarray]:

        history = self.game.get_history()[self._burn_in_len:]
        prices = np.asarray([h["leader_action"] for h in history], dtype=float)
        rewards = np.asarray([h["leader_reward"] for h in history], dtype=float)
        return prices, rewards
