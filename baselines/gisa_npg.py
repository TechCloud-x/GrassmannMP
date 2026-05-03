
from __future__ import annotations

import numpy as np

from baselines.base import BaselineLearner
from games.npg import run_gisa_npg


class GISANpg(BaselineLearner):
    name = "GISA"
    citation = (
        "Riemannian Manifold Learning for Stackelberg Games with "
        "Neural Flow Representations, AAAI 2026"
    )

    def select_action(self, t: int) -> float:
        raise NotImplementedError(
            "GISA owns its own bandit loop; call .run(horizon) instead of "
            "driving per-round via select_action/update."
        )

    def run(self, horizon: int) -> dict:
        res = run_gisa_npg(self.game, device=self.device)
        cum = np.asarray(res["leader_cumulative_rewards"], dtype=float)

        per_round = np.diff(np.concatenate([[0.0], cum]))
        return {
            "name": self.name,
            "citation": self.citation,
            "leader_rewards": per_round,
            "leader_cumulative_rewards": cum,
        }
