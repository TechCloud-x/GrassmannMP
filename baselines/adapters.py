
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from baselines.base import BaselineLearner
from baselines.of_ucb import OmniscientFollowerUCB
from baselines.salc import StrategyAwareLinearClassifier
from baselines.lin_ts import LinearThompsonSampling
from baselines.neural_ucb import NeuralUCB
from baselines.rmsi import RegretMinimizationSideInfo
from baselines.nobls import NearlyOptimalBanditStackelberg
from baselines.gats import GeometryAwareThompsonSampling

from common.variables import (
    A_UPPER_STACK1,
    A_UPPER_STACK_N,
    B_UPPER_STACK_N,
    BANDIT_T,
)



class BaselineFor1D(BaselineLearner):


    def __init__(self, game, device=None, a_lower: float = 0.0,
                 a_upper: float = A_UPPER_STACK1, **kwargs):
        super().__init__(game, device, a_lower=a_lower, a_upper=a_upper, **kwargs)

    def run(self, horizon: int) -> dict:
        for t in range(horizon):
            a = float(np.clip(self.select_action(t), self.a_lower, self.a_upper))
            b = float(self.game.best_response(a))
            r_leader, r_follower = self.game.sim_iter(a, b)
            self.update(t, a, b, None, r_leader, r_follower)

        leader_rewards_full, _ = self.game.get_rewards()
        post_burn = np.asarray(leader_rewards_full[self._burn_in_len:], dtype=float)
        cum = np.cumsum(post_burn)
        return {
            "name": self.name, "citation": self.citation,
            "leader_rewards": post_burn, "leader_cumulative_rewards": cum,
        }



class OFUCB_Stack1(BaselineFor1D, OmniscientFollowerUCB): pass
class SALC_Stack1(BaselineFor1D, StrategyAwareLinearClassifier): pass
class LinTS_Stack1(BaselineFor1D, LinearThompsonSampling): pass
class NeuralUCB_Stack1(BaselineFor1D, NeuralUCB): pass
class RMSI_Stack1(BaselineFor1D, RegretMinimizationSideInfo): pass
class GATS_Stack1(BaselineFor1D, GeometryAwareThompsonSampling): pass


class NOBLS_Stack1(BaselineFor1D, NearlyOptimalBanditStackelberg):


    def _p_hat(self, a: float) -> float:

        return float(self.game.best_response(a))

    def update(self, t, a, b, p, r_leader, r_follower) -> None:

        p_eff = self._p_hat(a) if p is None else float(p)
        super().update(t, a, b, p_eff, r_leader, r_follower)



class BaselineForND(BaselineLearner):


    def __init__(self, game, device=None,
                 a_lower: float = -A_UPPER_STACK_N,
                 a_upper: float = A_UPPER_STACK_N, **kwargs):
        super().__init__(game, device, a_lower=a_lower, a_upper=a_upper, **kwargs)
        self.n_dims = game.n

    def run(self, horizon: int) -> dict:
        for t in range(horizon):
            a_vec = np.asarray(self.select_action(t), dtype=float).reshape(-1)
            a_vec = np.clip(a_vec, self.a_lower, self.a_upper)
            b_vec = np.asarray(self.game.best_response(a_vec), dtype=float).reshape(-1)
            b_vec = np.clip(b_vec, -B_UPPER_STACK_N, B_UPPER_STACK_N)
            r_leader, r_follower = self.game.sim_iter(a_vec, b_vec)
            self.update(t, a_vec, b_vec, None, r_leader, r_follower)

        leader_rewards_full, _ = self.game.get_rewards()
        post_burn = np.asarray(leader_rewards_full[self._burn_in_len:], dtype=float)
        cum = np.cumsum(post_burn)
        return {
            "name": self.name, "citation": self.citation,
            "leader_rewards": post_burn, "leader_cumulative_rewards": cum,
        }

    def _sample_arms_nd(self, n_arms: int, rng=None) -> np.ndarray:

        rng = rng or np.random
        return rng.uniform(self.a_lower, self.a_upper, size=(n_arms, self.n_dims))


def _phi_nd(a_vec: np.ndarray) -> np.ndarray:

    a_vec = np.asarray(a_vec, dtype=float).reshape(-1)
    return np.concatenate([[1.0], a_vec, [float(a_vec @ a_vec)]])



_K_ND = 50


class OFUCB_StackN(BaselineForND):
    name = "OF-UCB"
    citation = OmniscientFollowerUCB.citation

    def __init__(self, game, device=None, **kwargs):
        super().__init__(game, device, **kwargs)
        self._arms = self._sample_arms_nd(_K_ND)
        self._counts = np.zeros(_K_ND, dtype=float)
        self._means = np.zeros(_K_ND, dtype=float)
        self._last_arm = 0

    def select_action(self, t: int):
        if t < _K_ND:
            self._last_arm = t
            return self._arms[t]
        scores = self._means + 1.0 * np.sqrt(
            np.log(t + 1) / np.maximum(self._counts, 1)
        )
        self._last_arm = int(np.argmax(scores))
        return self._arms[self._last_arm]

    def update(self, t, a, b, p, r_leader, r_follower):
        i = self._last_arm
        self._counts[i] += 1
        self._means[i] += (r_leader - self._means[i]) / self._counts[i]


class SALC_StackN(BaselineForND):
    name = "SALC"
    citation = StrategyAwareLinearClassifier.citation
    _REG = 1e-3

    def __init__(self, game, device=None, **kwargs):
        super().__init__(game, device, **kwargs)
        self._arms = self._sample_arms_nd(_K_ND)
        self._dim = self.n_dims + 2
        self._w = np.zeros(self._dim, dtype=float)
        self._history: list[tuple[np.ndarray, float]] = []

    def _fit(self):
        if not self._history:
            return
        X = np.stack([_phi_nd(a) for a, _ in self._history])
        y = np.asarray([r for _, r in self._history], dtype=float)
        A = X.T @ X + self._REG * np.eye(self._dim)
        self._w = np.linalg.pinv(A) @ (X.T @ y)

    def select_action(self, t: int):
        if t < _K_ND:
            return self._arms[t % _K_ND]
        pred = np.array([self._w @ _phi_nd(a) for a in self._arms])
        return self._arms[int(np.argmax(pred))]

    def update(self, t, a, b, p, r_leader, r_follower):
        self._history.append((np.asarray(a), float(r_leader)))
        self._fit()


class LinTS_StackN(BaselineForND):
    name = "LinTS"
    citation = LinearThompsonSampling.citation
    _LAMBDA = 1.0
    _V = 0.25

    def __init__(self, game, device=None, **kwargs):
        super().__init__(game, device, **kwargs)
        self._arms = self._sample_arms_nd(_K_ND)
        self._dim = self.n_dims + 2
        self._B = self._LAMBDA * np.eye(self._dim, dtype=float)
        self._f = np.zeros(self._dim, dtype=float)

    def select_action(self, t: int):
        Sigma = np.linalg.inv(self._B)
        mu = Sigma @ self._f
        theta = np.random.multivariate_normal(mu, self._V ** 2 * Sigma)
        scores = np.array([_phi_nd(a) @ theta for a in self._arms])
        return self._arms[int(np.argmax(scores))]

    def update(self, t, a, b, p, r_leader, r_follower):
        x = _phi_nd(a)
        self._B += np.outer(x, x)
        self._f += x * r_leader


class NeuralUCB_StackN(BaselineForND):
    name = "NeuralUCB"
    citation = NeuralUCB.citation
    _C = 0.05
    _LR = 1e-2
    _TRAIN_STEPS = 20

    def __init__(self, game, device=None, **kwargs):
        super().__init__(game, device, **kwargs)
        self._arms = self._sample_arms_nd(_K_ND)
        self._arm_counts = np.zeros(_K_ND, dtype=float)
        self._model = nn.Sequential(
            nn.Linear(self.n_dims, 16), nn.ReLU(), nn.Linear(16, 1),
        ).to(self.device)
        self._opt = torch.optim.Adam(self._model.parameters(), lr=self._LR)
        self._history: list[tuple[np.ndarray, float]] = []

    def _train(self):
        if not self._history:
            return
        xs = np.stack([a for a, _ in self._history])
        ys = np.asarray([r for _, r in self._history], dtype=float)
        x = torch.tensor(xs, dtype=torch.float32, device=self.device)
        y = torch.tensor(ys, dtype=torch.float32, device=self.device).unsqueeze(1)
        self._model.train()
        for _ in range(self._TRAIN_STEPS):
            self._opt.zero_grad()
            loss = nn.functional.mse_loss(self._model(x), y)
            loss.backward()
            self._opt.step()

    def _grad_norm(self, a_vec: np.ndarray) -> float:
        self._model.zero_grad()
        x = torch.tensor(a_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        out = self._model(x)
        out.backward()
        total = 0.0
        for p in self._model.parameters():
            if p.grad is not None:
                total += p.grad.data.norm(2).item() ** 2
        return total ** 0.5

    def select_action(self, t: int):
        self._model.eval()
        arms_t = torch.tensor(self._arms, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            preds = self._model(arms_t).squeeze(-1).cpu().numpy()
        gnorms = np.array([self._grad_norm(a) for a in self._arms])
        confidence = self._C * gnorms / np.sqrt(np.maximum(self._arm_counts, 1))
        scores = preds + confidence
        return self._arms[int(np.argmax(scores))]

    def _arm_index(self, a_vec: np.ndarray) -> int:
        diffs = self._arms - a_vec
        return int(np.argmin((diffs * diffs).sum(axis=1)))

    def update(self, t, a, b, p, r_leader, r_follower):
        self._arm_counts[self._arm_index(np.asarray(a))] += 1
        self._history.append((np.asarray(a), float(r_leader)))
        self._train()


class RMSI_StackN(BaselineForND):
    name = "RMSI"
    citation = RegretMinimizationSideInfo.citation
    _GAMMA = 0.1

    def __init__(self, game, device=None, **kwargs):
        super().__init__(game, device, **kwargs)
        self._arms = self._sample_arms_nd(_K_ND)
        self._weights = np.ones(_K_ND, dtype=float)
        self._last_arm = 0

    def _probs(self):
        w = self._weights
        return (1.0 - self._GAMMA) * w / w.sum() + self._GAMMA / _K_ND

    def select_action(self, t: int):
        probs = self._probs()
        self._last_arm = int(np.random.choice(_K_ND, p=probs))
        return self._arms[self._last_arm]

    def update(self, t, a, b, p, r_leader, r_follower):
        i = self._last_arm
        probs = self._probs()
        r_norm = r_leader / np.sqrt(BANDIT_T)
        self._weights[i] *= np.exp(self._GAMMA * r_norm / (_K_ND * probs[i]))


class NOBLS_StackN(BaselineForND):


    name = "NOBLS"
    citation = NearlyOptimalBanditStackelberg.citation
    _ALPHA = 0.5
    _LAMBDA = 1.0

    def __init__(self, game, device=None, **kwargs):
        super().__init__(game, device, **kwargs)
        self._arms = self._sample_arms_nd(_K_ND)
        self._dim = self.n_dims + 3
        self._A = self._LAMBDA * np.eye(self._dim, dtype=float)
        self._b = np.zeros(self._dim, dtype=float)
        self._theta = np.zeros(self._dim, dtype=float)

    def _phi(self, a_vec: np.ndarray) -> np.ndarray:
        a_vec = np.asarray(a_vec, dtype=float).reshape(-1)
        p_hat = float(np.linalg.norm(self.game.best_response(a_vec)))
        base = np.concatenate([[1.0], a_vec, [float(a_vec @ a_vec)]])
        return np.concatenate([base, [float(np.linalg.norm(a_vec) * p_hat)]])

    def select_action(self, t: int):
        A_inv = np.linalg.inv(self._A)
        scores = np.empty(_K_ND, dtype=float)
        for i, a in enumerate(self._arms):
            phi = self._phi(a)
            scores[i] = float(self._theta @ phi) + self._ALPHA * float(np.sqrt(phi @ A_inv @ phi))
        return self._arms[int(np.argmax(scores))]

    def update(self, t, a, b, p, r_leader, r_follower):
        phi = self._phi(np.asarray(a))
        self._A += np.outer(phi, phi)
        self._b += phi * r_leader
        self._theta = np.linalg.inv(self._A) @ self._b


class GATS_StackN(BaselineForND):


    name = "GATS"
    citation = GeometryAwareThompsonSampling.citation
    _LAMBDA = 1.0
    _V = 0.25
    _RHO = 2.0

    def __init__(self, game, device=None, **kwargs):
        super().__init__(game, device, **kwargs)
        self._arms = self._sample_arms_nd(_K_ND)
        self._dim = self.n_dims + 2
        self._B = self._LAMBDA * np.eye(self._dim, dtype=float)
        self._f = np.zeros(self._dim, dtype=float)

    def select_action(self, t: int):
        Sigma = np.linalg.inv(self._B)
        mu = Sigma @ self._f
        eigvals, eigvecs = np.linalg.eigh(Sigma)
        v1 = eigvecs[:, -1:] * np.sqrt(self._RHO - 1.0)
        Sigma_inflated = self._V ** 2 * (Sigma + v1 @ v1.T)
        theta = np.random.multivariate_normal(mu, Sigma_inflated)
        scores = np.array([_phi_nd(a) @ theta for a in self._arms])
        a_star = self._arms[int(np.argmax(scores))]
        if not np.all(np.isfinite(a_star)):
            a_star = (self.a_lower + self.a_upper) / 2.0 * np.ones(self.n_dims)
        return a_star

    def update(self, t, a, b, p, r_leader, r_follower):
        x = _phi_nd(np.asarray(a))
        self._B += np.outer(x, x)
        self._f += x * r_leader



class UCBStack1Baseline(BaselineFor1D):


    name = "UCB"
    citation = "Anonymous, 'Finite-time Analysis of the Multiarmed Bandit Problem,' ML 2002"

    def select_action(self, t: int) -> float:
        raise NotImplementedError("Driven via .run(horizon) below.")

    def run(self, horizon: int) -> dict:
        from games.stackR1 import UCBLeader
        ucb = UCBLeader(self.game, device=self.device)
        ucb.simulate_ucb(horizon=horizon)
        per_round = np.asarray([
            self.game.leader_rewards[i] for i in range(self._burn_in_len,
                                                       self._burn_in_len + horizon)
        ], dtype=float) if len(self.game.leader_rewards) >= self._burn_in_len + horizon \
            else np.asarray(ucb.get_cumulative_rewards(), dtype=float)


        cum = np.asarray(ucb.get_cumulative_rewards(), dtype=float)
        per_round = np.diff(np.concatenate([[0.0], cum]))
        return {
            "name": self.name, "citation": self.citation,
            "leader_rewards": per_round, "leader_cumulative_rewards": cum,
        }


class UCBStackNBaseline(BaselineForND):


    name = "UCB"
    citation = "Anonymous, 'Finite-time Analysis of the Multiarmed Bandit Problem,' ML 2002"

    def select_action(self, t: int):
        raise NotImplementedError("Driven via .run(horizon) below.")

    def run(self, horizon: int) -> dict:
        from games.stackRN import UCBLeaderN
        ucb = UCBLeaderN(self.game, device=self.device)
        ucb.simulate_ucb(horizon=horizon)
        cum = np.asarray(ucb.get_cumulative_rewards(), dtype=float)
        per_round = np.diff(np.concatenate([[0.0], cum]))
        return {
            "name": self.name, "citation": self.citation,
            "leader_rewards": per_round, "leader_cumulative_rewards": cum,
        }
