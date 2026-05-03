
from __future__ import annotations

import numpy as np

from baselines.base import BaselineLearner
from games.stackRN import run_gisa_stack_rn
from common.variables import BANDIT_T


class GISAStackN(BaselineLearner):
    name = "GISA"
    citation = (
        "Riemannian Manifold Learning for Stackelberg Games with "
        "Neural Flow Representations, AAAI 2026"
    )

    def select_action(self, t: int) -> float:
        raise NotImplementedError(
            "GISA owns its own bandit loop; call .run(horizon)."
        )

    def run(self, horizon: int) -> dict:
        res = run_gisa_stack_rn(
            self.game, bandit_t=horizon, ucb_obj=None, device=self.device
        )
        cum = np.asarray(res["leader_cumulative_rewards"], dtype=float)
        leader_rewards_list = np.asarray(res["leader_rewards_list"], dtype=float)
        per_round = leader_rewards_list[-horizon:] if len(leader_rewards_list) >= horizon else leader_rewards_list
        return {
            "name": self.name,
            "citation": self.citation,
            "leader_rewards": np.asarray(per_round, dtype=float),
            "leader_cumulative_rewards": cum,
        }
