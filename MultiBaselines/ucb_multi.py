
from __future__ import annotations

import numpy as np

from MultiBaselines.base_multi import (
    MultiFollowerNpgBase,
    MultiFollowerStack1Base,
    MultiFollowerStackNBase,
)
from common.variables import (
    A_LOWER, A_UPPER,
    A_UPPER_STACK1,
    A_UPPER_STACK_N,
    UCB_EXPLORE,
)

_K_ARMS_1D = 50
_K_ARMS_ND = 50
_C = UCB_EXPLORE


class UCBMultiNpg(MultiFollowerNpgBase):


    name = "UCB"
    citation = (
        "Anonymous, "
        "'Finite-time Analysis of the Multiarmed Bandit Problem,' ML 2002"
    )

    def __init__(self, game, device=None, **kw):
        super().__init__(game, device, a_lower=A_LOWER, a_upper=A_UPPER, **kw)
        self._arms = np.linspace(A_LOWER + 1e-3, A_UPPER, _K_ARMS_1D)
        self._counts = np.zeros(_K_ARMS_1D, dtype=float)
        self._means = np.zeros(_K_ARMS_1D, dtype=float)
        self._last_arm = 0

    def select_action(self, t: int):
        if t < _K_ARMS_1D:
            self._last_arm = t
            return self._arms[t]
        scores = self._means + _C * np.sqrt(
            np.log(t + 1) / np.maximum(self._counts, 1)
        )
        self._last_arm = int(np.argmax(scores))
        return self._arms[self._last_arm]

    def update(self, t, a, b_list, p_list, r_leader_total, r_followers_list):
        i = self._last_arm
        self._counts[i] += 1
        self._means[i] += (r_leader_total - self._means[i]) / self._counts[i]


class UCBMultiStack1(MultiFollowerStack1Base):
    name = "UCB"
    citation = UCBMultiNpg.citation

    def __init__(self, game, device=None, **kw):
        super().__init__(game, device, a_lower=0.0, a_upper=A_UPPER_STACK1, **kw)
        self._arms = np.linspace(1e-3, A_UPPER_STACK1, _K_ARMS_1D)
        self._counts = np.zeros(_K_ARMS_1D, dtype=float)
        self._means = np.zeros(_K_ARMS_1D, dtype=float)
        self._last_arm = 0

    def select_action(self, t: int):
        if t < _K_ARMS_1D:
            self._last_arm = t
            return self._arms[t]
        scores = self._means + _C * np.sqrt(
            np.log(t + 1) / np.maximum(self._counts, 1)
        )
        self._last_arm = int(np.argmax(scores))
        return self._arms[self._last_arm]

    def update(self, t, a, b_list, p_list, r_leader_total, r_followers_list):
        i = self._last_arm
        self._counts[i] += 1
        self._means[i] += (r_leader_total - self._means[i]) / self._counts[i]


class UCBMultiStackN(MultiFollowerStackNBase):
    name = "UCB"
    citation = UCBMultiNpg.citation

    def __init__(self, game, device=None, **kw):
        super().__init__(game, device, a_lower=-A_UPPER_STACK_N, a_upper=A_UPPER_STACK_N, **kw)
        self._arms = self._sample_arms_nd(_K_ARMS_ND)
        self._counts = np.zeros(_K_ARMS_ND, dtype=float)
        self._means = np.zeros(_K_ARMS_ND, dtype=float)
        self._last_arm = 0

    def select_action(self, t: int):
        if t < _K_ARMS_ND:
            self._last_arm = t % _K_ARMS_ND
            return self._arms[self._last_arm]
        scores = self._means + _C * np.sqrt(
            np.log(t + 1) / np.maximum(self._counts, 1)
        )
        self._last_arm = int(np.argmax(scores))
        return self._arms[self._last_arm]

    def update(self, t, a, b_list, p_list, r_leader_total, r_followers_list):
        i = self._last_arm
        self._counts[i] += 1
        self._means[i] += (r_leader_total - self._means[i]) / self._counts[i]
