
from __future__ import annotations

import numpy as np

from baselines.nobls import NearlyOptimalBanditStackelberg, _phi
from baselines.adapters import NOBLS_StackN
from MultiBaselines._wrappers import (
    _NpgMultiMixin, _Stack1MultiMixin, _StackNMultiMixin,
)


class NOBLSMultiNpg(_NpgMultiMixin, NearlyOptimalBanditStackelberg):
    name = "Anonymous ICLR 2026"


class NOBLSMultiStack1(_Stack1MultiMixin, NearlyOptimalBanditStackelberg):
    name = "Anonymous ICLR 2026"

    def _p_hat(self, a: float) -> float:
        return float(self.game.best_response_k(float(a), 0))

    def update(self, t, a, b_list, p_list, r_leader_total, r_followers_list):

        phi = _phi(float(a), self._p_hat(float(a)))
        self._A += np.outer(phi, phi)
        self._b += phi * float(r_leader_total)
        self._theta = np.linalg.inv(self._A) @ self._b


class NOBLSMultiStackN(_StackNMultiMixin, NOBLS_StackN):
    name = "Anonymous ICLR 2026"
