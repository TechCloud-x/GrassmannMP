
from __future__ import annotations

import numpy as np
import torch
from abc import ABC, abstractmethod
from typing import Optional


class MultiFollowerBaselineLearner(ABC):
    name: str = "base_multi"
    citation: str = ""

    def __init__(
        self,
        game,
        device: Optional[torch.device] = None,
        a_lower: float = 0.0,
        a_upper: float = 1.0,
    ):
        self.game = game
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.a_lower = a_lower
        self.a_upper = a_upper
        self.K = int(game.K)
        self._burn_in_len = len(game.get_history())

    @abstractmethod
    def select_action(self, t: int):
        pass

    def follower_response(self, a):
        raise NotImplementedError(
            "Subclass MUST override follower_response — multi-game APIs differ "
            "between NPG (b_list, p_list) and Stack1/StackN (b_list only)."
        )

    def update(self, t, a, b_list, p_list, r_leader_total, r_followers_list) -> None:
        pass

    @abstractmethod
    def run(self, horizon: int) -> dict:
        pass

    @staticmethod
    def _grid(n: int, lo: float, hi: float) -> np.ndarray:
        return np.linspace(lo + 1e-3, hi, n)



class MultiFollowerNpgBase(MultiFollowerBaselineLearner):


    def __init__(self, game, device=None,
                 a_lower: float = 0.0, a_upper: float = 1.0):
        super().__init__(game, device, a_lower=a_lower, a_upper=a_upper)

    def follower_response(self, a):

        b_list, p_list = [], []
        for k in range(self.K):
            b_k, p_k = self.game._follower_oracle_k(float(a), k)
            b_list.append(b_k); p_list.append(p_k)
        return b_list, p_list

    def run(self, horizon: int) -> dict:
        for t in range(horizon):
            a = float(np.clip(self.select_action(t), self.a_lower, self.a_upper))
            b_list, p_list = self.follower_response(a)
            r_leader, r_followers = self.game.sim_iter(a, b_list, p_list)
            self.update(t, a, b_list, p_list, r_leader, r_followers)

        leader_rewards_full, follower_rewards_full = self.game.get_rewards()
        post_burn = np.asarray(leader_rewards_full[self._burn_in_len:], dtype=float)
        cum = np.cumsum(post_burn)

        post_burn_followers = np.asarray(
            follower_rewards_full[self._burn_in_len:], dtype=float
        )
        return {
            "name": self.name, "citation": self.citation,
            "leader_rewards": post_burn,
            "leader_cumulative_rewards": cum,
            "follower_rewards": post_burn_followers,
        }



class MultiFollowerStack1Base(MultiFollowerBaselineLearner):


    def __init__(self, game, device=None,
                 a_lower: float = 0.0, a_upper: float = 1.0):
        super().__init__(game, device, a_lower=a_lower, a_upper=a_upper)

    def follower_response(self, a):
        return self.game.best_response_all(float(a))

    def run(self, horizon: int) -> dict:
        for t in range(horizon):
            a = float(np.clip(self.select_action(t), self.a_lower, self.a_upper))
            b_list = self.follower_response(a)
            r_leader, r_followers = self.game.sim_iter(a, b_list)
            self.update(t, a, b_list, None, r_leader, r_followers)

        leader_rewards_full, follower_rewards_full = self.game.get_rewards()
        post_burn = np.asarray(leader_rewards_full[self._burn_in_len:], dtype=float)
        cum = np.cumsum(post_burn)
        post_burn_followers = np.asarray(
            follower_rewards_full[self._burn_in_len:], dtype=float
        )
        return {
            "name": self.name, "citation": self.citation,
            "leader_rewards": post_burn,
            "leader_cumulative_rewards": cum,
            "follower_rewards": post_burn_followers,
        }



class MultiFollowerStackNBase(MultiFollowerBaselineLearner):


    def __init__(self, game, device=None,
                 a_lower: float = -1.0, a_upper: float = 1.0):
        super().__init__(game, device, a_lower=a_lower, a_upper=a_upper)
        self.n_dims = int(game.n)

    def follower_response(self, a_vec):
        return self.game.best_response_all(a_vec)

    def run(self, horizon: int) -> dict:
        for t in range(horizon):
            a_vec = np.asarray(self.select_action(t), dtype=float).reshape(-1)
            a_vec = np.clip(a_vec, self.a_lower, self.a_upper)
            b_list = self.follower_response(a_vec)
            r_leader, r_followers = self.game.sim_iter(a_vec, b_list)
            self.update(t, a_vec, b_list, None, r_leader, r_followers)

        leader_rewards_full, follower_rewards_full = self.game.get_rewards()
        post_burn = np.asarray(leader_rewards_full[self._burn_in_len:], dtype=float)
        cum = np.cumsum(post_burn)
        post_burn_followers = np.asarray(
            follower_rewards_full[self._burn_in_len:], dtype=float
        )
        return {
            "name": self.name, "citation": self.citation,
            "leader_rewards": post_burn,
            "leader_cumulative_rewards": cum,
            "follower_rewards": post_burn_followers,
        }

    def _sample_arms_nd(self, n_arms: int, rng=None) -> np.ndarray:
        rng = rng or np.random
        return rng.uniform(self.a_lower, self.a_upper, size=(n_arms, self.n_dims))
