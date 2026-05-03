
from __future__ import annotations

import numpy as np

from common.variables import (
    A_LOWER, A_UPPER,
    A_UPPER_STACK1, B_UPPER_STACK1,
    A_UPPER_STACK_N, B_UPPER_STACK_N,
)


def _result_dict(name, citation, post_burn, follower_rewards):

    cum = np.cumsum(post_burn)
    return {
        "name": name,
        "citation": citation,
        "leader_rewards": post_burn,
        "leader_cumulative_rewards": cum,
        "follower_rewards": follower_rewards,
    }



class _NpgMultiMixin:


    def __init__(self, game, device=None, **kw):

        super().__init__(game, device=device,
                         a_lower=A_LOWER, a_upper=A_UPPER, **kw)
        self.K = int(game.K)

    def _follower_response_all(self, a):
        b_list, p_list = [], []
        for k in range(self.K):
            b_k, p_k = self.game._follower_oracle_k(float(a), k)
            b_list.append(b_k); p_list.append(p_k)
        return b_list, p_list

    def update(self, t, a, b_list, p_list, r_leader_total, r_followers_list):

        super().update(t, a, float(b_list[0]), float(p_list[0]),
                       float(r_leader_total), float(r_followers_list[0]))

    def run(self, horizon: int) -> dict:
        for t in range(horizon):
            a = float(np.clip(self.select_action(t), self.a_lower, self.a_upper))
            b_list, p_list = self._follower_response_all(a)
            r_leader_total, r_followers_list = self.game.sim_iter(a, b_list, p_list)
            self.update(t, a, b_list, p_list, r_leader_total, r_followers_list)

        leader_rewards_full, follower_rewards_full = self.game.get_rewards()
        post_burn = np.asarray(leader_rewards_full[self._burn_in_len:], dtype=float)
        post_burn_followers = np.asarray(
            follower_rewards_full[self._burn_in_len:], dtype=float
        )
        return _result_dict(self.name, self.citation, post_burn, post_burn_followers)



class _Stack1MultiMixin:


    def __init__(self, game, device=None, **kw):
        super().__init__(game, device=device,
                         a_lower=0.0, a_upper=A_UPPER_STACK1, **kw)
        self.K = int(game.K)

    def _follower_response_all(self, a):
        return [float(b) for b in self.game.best_response_all(float(a))]

    def update(self, t, a, b_list, p_list, r_leader_total, r_followers_list):

        super().update(t, a, float(b_list[0]), None,
                       float(r_leader_total), float(r_followers_list[0]))

    def run(self, horizon: int) -> dict:
        for t in range(horizon):
            a = float(np.clip(self.select_action(t), self.a_lower, self.a_upper))
            b_list = self._follower_response_all(a)
            r_leader_total, r_followers_list = self.game.sim_iter(a, b_list)
            self.update(t, a, b_list, None, r_leader_total, r_followers_list)

        leader_rewards_full, follower_rewards_full = self.game.get_rewards()
        post_burn = np.asarray(leader_rewards_full[self._burn_in_len:], dtype=float)
        post_burn_followers = np.asarray(
            follower_rewards_full[self._burn_in_len:], dtype=float
        )
        return _result_dict(self.name, self.citation, post_burn, post_burn_followers)



class _StackNMultiMixin:

    def __init__(self, game, device=None, **kw):
        super().__init__(game, device=device,
                         a_lower=-A_UPPER_STACK_N, a_upper=A_UPPER_STACK_N, **kw)
        self.K = int(game.K)


    def _follower_response_all(self, a_vec):
        out = []
        for b in self.game.best_response_all(np.asarray(a_vec, dtype=float)):
            b = np.asarray(b, dtype=float).reshape(-1)
            b = np.clip(b, -B_UPPER_STACK_N, B_UPPER_STACK_N)
            out.append(b)
        return out

    def update(self, t, a, b_list, p_list, r_leader_total, r_followers_list):
        super().update(t, np.asarray(a, dtype=float),
                       np.asarray(b_list[0], dtype=float), None,
                       float(r_leader_total), float(r_followers_list[0]))

    def run(self, horizon: int) -> dict:
        for t in range(horizon):
            a_vec = np.asarray(self.select_action(t), dtype=float).reshape(-1)
            a_vec = np.clip(a_vec, self.a_lower, self.a_upper)
            b_list = self._follower_response_all(a_vec)
            r_leader_total, r_followers_list = self.game.sim_iter(a_vec, b_list)
            self.update(t, a_vec, b_list, None, r_leader_total, r_followers_list)

        leader_rewards_full, follower_rewards_full = self.game.get_rewards()
        post_burn = np.asarray(leader_rewards_full[self._burn_in_len:], dtype=float)
        post_burn_followers = np.asarray(
            follower_rewards_full[self._burn_in_len:], dtype=float
        )
        return _result_dict(self.name, self.citation, post_burn, post_burn_followers)
