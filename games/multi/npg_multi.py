
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm as scipy_norm

from common.variables import (
    A_LOWER, A_UPPER, B_LOWER, B_UPPER, BANDIT_T,
)
from common.variables_multi import (
    K_FOLLOWERS,
    GAMMA_0_LIST, GAMMA_1_LIST, SIGMA_DEMAND_LIST_NPG,
)


def _reactive_riskless_for_k(a, gamma_0_k, gamma_1_k, b_lower=0.0, b_upper=np.inf):

    p = float(np.max([((gamma_0_k / (-1 * gamma_1_k)) + a) / 2, a + 0.05]))
    d_exp = gamma_0_k + gamma_1_k * p
    cf = float(np.clip((p - a) / p, 1e-6, 1.0 - 1e-6))
    b = scipy_norm.ppf(cf, loc=d_exp)
    if not np.isfinite(b):
        b = b_upper if np.isfinite(b_upper) else d_exp
    b = float(np.clip(b, b_lower, b_upper))
    return b, p


class MultiFollowerNPG:


    def __init__(self,
                 gamma_0_list=None, gamma_1_list=None, sigma_list=None,
                 K=K_FOLLOWERS, T=BANDIT_T,
                 leader_strategy=None, follower_strategy=None):
        self.K = K
        self.gamma_0_list = np.asarray(GAMMA_0_LIST if gamma_0_list is None else gamma_0_list, dtype=float)
        self.gamma_1_list = np.asarray(GAMMA_1_LIST if gamma_1_list is None else gamma_1_list, dtype=float)
        self.sigma_list   = np.asarray(SIGMA_DEMAND_LIST_NPG if sigma_list is None else sigma_list, dtype=float)
        assert self.gamma_0_list.shape == (K,)
        assert (self.gamma_0_list > 0).all() and (self.gamma_1_list < 0).all(), \
            "Per-follower demand: gamma_0 > 0 and gamma_1 < 0 required."

        self.T = T
        self.leader_strategy = leader_strategy
        self.follower_strategy = follower_strategy

        self.leader_rewards = []
        self.follower_rewards = []
        self.leader_actions = []
        self.follower_actions = []
        self.history = []
        self.t = 0

    def _generate_demand_k(self, p, k):
        exp_demand = self.gamma_0_list[k] + self.gamma_1_list[k] * p
        return float(np.clip(np.random.normal(exp_demand, self.sigma_list[k]), 0.0, np.inf))

    def _follower_oracle_k(self, a, k):

        return _reactive_riskless_for_k(a, self.gamma_0_list[k], self.gamma_1_list[k])

    def simulate(self, span_T=None, a=None, b_list=None, p_list=None):
        if span_T is None:
            span_T = self.T
        for _ in range(span_T):
            self.sim_iter(a, b_list, p_list)

    def sim_iter(self, a=None, b_list=None, p_list=None):
        if a is None:
            a = float(np.random.uniform(A_LOWER, A_UPPER)) if self.leader_strategy is None \
                else float(self.leader_strategy(self.history))
        a = float(a) if np.isfinite(a) else (A_LOWER + A_UPPER) / 2.0

        if b_list is None or p_list is None:
            b_list, p_list = [], []
            for k in range(self.K):
                b_k, p_k = self._follower_oracle_k(a, k)
                b_list.append(b_k); p_list.append(p_k)


        b_list = [float(b) if np.isfinite(b) else 0.0 for b in b_list]
        p_list = [float(p) if np.isfinite(p) else max(a + 0.05, self.gamma_0_list[k] / (-2 * self.gamma_1_list[k]))
                  for k, p in enumerate(p_list)]

        leader_reward = 0.0
        follower_rewards_k = []
        per_follower_records = []
        for k in range(self.K):
            d_k = self._generate_demand_k(p_list[k], k)
            r_lead_k = a * b_list[k]
            r_foll_k = p_list[k] * min(d_k, b_list[k]) - b_list[k] * a
            leader_reward += r_lead_k
            follower_rewards_k.append(float(r_foll_k))
            per_follower_records.append({
                'k': k, 'b': b_list[k], 'p': p_list[k], 'demand': d_k,
                'leader_reward_share': float(r_lead_k),
                'follower_reward': float(r_foll_k),
            })

        self.leader_actions.append(a)
        self.follower_actions.append(list(zip(b_list, p_list)))
        self.leader_rewards.append(float(leader_reward))
        self.follower_rewards.append(follower_rewards_k)
        self.history.append({
            'iteration': self.t + 1,
            'leader_action': a,
            'follower_actions': per_follower_records,
            'leader_reward': float(leader_reward),
            'follower_rewards': follower_rewards_k,
        })
        self.t += 1
        return float(leader_reward), follower_rewards_k

    def get_rewards(self):
        return self.leader_rewards, self.follower_rewards

    def get_actions(self):
        return self.leader_actions, self.follower_actions

    def get_history(self):
        return self.history

    def expected_leader_reward(self, a: float) -> float:

        total = 0.0
        for k in range(self.K):
            b_k, _ = self._follower_oracle_k(float(a), k)
            if not np.isfinite(b_k):
                return -np.inf
            total += float(a) * float(b_k)
        return float(total)

    def optimize_leader(self):

        grid = np.linspace(A_LOWER + 1e-4, A_UPPER, 501)
        vals = np.array([self.expected_leader_reward(a) for a in grid])
        a_seed = float(grid[int(np.argmax(vals))])

        res = minimize_scalar(
            lambda a: -self.expected_leader_reward(a),
            bounds=(A_LOWER + 1e-4, A_UPPER),
            method="bounded",
            options={"xatol": 1e-6},
        )
        a_star = float(res.x if res.success else a_seed)
        r_star = self.expected_leader_reward(a_star)
        if self.expected_leader_reward(a_seed) > r_star:
            a_star, r_star = a_seed, self.expected_leader_reward(a_seed)
        return a_star, float(r_star)
