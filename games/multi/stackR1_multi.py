
import numpy as np
from scipy.optimize import minimize_scalar

from common.variables import (
    BANDIT_T, STDEV_R1, A_UPPER_STACK1, B_UPPER_STACK1,
)
from common.variables_multi import (
    K_FOLLOWERS,
    THETA_1_S1_LIST, THETA_2_S1_LIST,
    ALPHA_1_S1_LIST, ALPHA_2_S1_LIST, LAMBDA_S1_LIST,
)


class MultiFollowerStack1:


    def __init__(self,
                 theta_1_list=None, theta_2_list=None,
                 alpha_1_list=None, alpha_2_list=None,
                 lambda_list=None,
                 K=K_FOLLOWERS, T=BANDIT_T):
        self.K = K
        self.theta_1_list = np.asarray(THETA_1_S1_LIST if theta_1_list is None else theta_1_list, dtype=float)
        self.theta_2_list = np.asarray(THETA_2_S1_LIST if theta_2_list is None else theta_2_list, dtype=float)
        self.alpha_1_list = np.asarray(ALPHA_1_S1_LIST if alpha_1_list is None else alpha_1_list, dtype=float)
        self.alpha_2_list = np.asarray(ALPHA_2_S1_LIST if alpha_2_list is None else alpha_2_list, dtype=float)
        self.lambda_list  = np.asarray(LAMBDA_S1_LIST  if lambda_list  is None else lambda_list,  dtype=float)
        assert self.theta_1_list.shape == (K,)

        self.T = T
        self.leader_rewards = []
        self.follower_rewards = []
        self.leader_actions = []
        self.follower_actions = []
        self.history = []
        self.t = 0

    def best_response_k(self, a: float, k: int) -> float:

        return float((self.alpha_2_list[k] * a) / (2.0 * self.alpha_1_list[k]))

    def best_response_all(self, a: float):
        return [self.best_response_k(a, k) for k in range(self.K)]

    def best_response(self, a: float):

        return self.best_response_k(a, 0)

    def expected_leader_reward(self, a: float, b_list=None) -> float:

        if b_list is None:
            b_list = self.best_response_all(a)
        total = 0.0
        for k in range(self.K):
            b_k = float(b_list[k])
            total += (
                self.theta_1_list[k] * a
                + self.theta_2_list[k] * np.log(1.0 + b_k ** 2)
                - 0.5 * self.lambda_list[k] * a ** 2
            )
        return float(total)

    def get_reward(self, a: float, b_list):


        leader_reward = self.expected_leader_reward(a, b_list) + np.random.normal(0.0, STDEV_R1)

        follower_rewards = []
        for k in range(self.K):
            b_k = float(b_list[k])
            r_k = (
                self.alpha_1_list[k] * (-b_k ** 2)
                + self.alpha_2_list[k] * a * b_k
            ) + np.random.normal(0.0, STDEV_R1)
            follower_rewards.append(float(r_k))
        return float(leader_reward), follower_rewards

    def optimize_leader(self):

        grid = np.linspace(0.0, float(A_UPPER_STACK1), 1001)
        vals = np.array([
            self.expected_leader_reward(float(a), self.best_response_all(float(a)))
            for a in grid
        ])
        a_seed = float(grid[int(np.argmax(vals))])

        def objective(a):
            b_list = self.best_response_all(float(a))
            return -self.expected_leader_reward(float(a), b_list)

        res = minimize_scalar(
            objective,
            bounds=(0.0, float(A_UPPER_STACK1)),
            method='bounded',
            options={'xatol': 1e-9},
        )
        a_star = float(res.x if res.success else a_seed)
        r_star = self.expected_leader_reward(a_star, self.best_response_all(a_star))
        r_seed = self.expected_leader_reward(a_seed, self.best_response_all(a_seed))
        if r_seed > r_star:
            a_star, r_star = a_seed, r_seed
        return a_star, float(r_star)

    def simulate(self, span_T=None, a=None, b_list=None):
        if span_T is None:
            span_T = self.T
        for _ in range(span_T):
            self.sim_iter(a, b_list)

    def sim_iter(self, a=None, b_list=None):
        if a is None:
            a = float(np.random.uniform(0.0, A_UPPER_STACK1))
        if b_list is None:

            b_list = [float(np.random.uniform(0.0, B_UPPER_STACK1)) for _ in range(self.K)]

        leader_reward, follower_rewards = self.get_reward(float(a), b_list)
        self.leader_actions.append(float(a))
        self.follower_actions.append(list(b_list))
        self.leader_rewards.append(float(leader_reward))
        self.follower_rewards.append(follower_rewards)
        self.history.append({
            'iteration': self.t + 1,
            'leader_action': float(a),
            'follower_actions': list(b_list),
            'leader_reward': float(leader_reward),
            'follower_rewards': follower_rewards,
        })
        self.t += 1
        return float(leader_reward), follower_rewards

    def get_rewards(self):
        return self.leader_rewards, self.follower_rewards

    def get_actions(self):
        return self.leader_actions, self.follower_actions

    def get_history(self):
        return self.history
