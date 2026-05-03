
from __future__ import annotations

import copy
from typing import Callable

import numpy as np
import torch

from common.randomization_tools import set_seed


def compute_regret_curve(reward_curve: np.ndarray, r_opt: float) -> np.ndarray:

    r = np.asarray(reward_curve, dtype=float)
    per_round = r_opt - r
    return np.cumsum(per_round)


def _extract_per_round_rewards(baseline_result: dict, horizon: int) -> np.ndarray:

    if "leader_rewards" in baseline_result:
        rewards = np.asarray(baseline_result["leader_rewards"], dtype=float)
    else:
        cum = np.asarray(baseline_result["leader_cumulative_rewards"], dtype=float)
        rewards = np.diff(np.concatenate([[0.0], cum]))


    if rewards.shape[0] < horizon:
        rewards = np.concatenate([rewards, np.zeros(horizon - rewards.shape[0])])
    else:
        rewards = rewards[:horizon]
    return rewards


def _det_per_round(game, burn_in_len: int):

    if not hasattr(game, "expected_leader_reward"):
        return None
    det = []
    post = game.get_history()[burn_in_len:]
    for h in post:
        a = h.get("leader_action")

        f_acts = h.get("follower_actions", None)
        if f_acts is None:
            f_acts = h.get("follower_action", None)
        try:
            if isinstance(f_acts, list) and f_acts and isinstance(f_acts[0], dict):

                det_r = game.expected_leader_reward(a)
            elif isinstance(f_acts, list):

                det_r = game.expected_leader_reward(a, f_acts)
            elif isinstance(f_acts, dict):

                return None
            else:

                det_r = game.expected_leader_reward(a, f_acts)
            det.append(float(det_r))
        except Exception:
            return None
    return det


def run_all_baselines(
    baseline_classes: list,
    make_burned_in_game: Callable,
    horizon: int,
    n_trials: int,
    r_opt: float,
    seed_base: int,
    device,
    baseline_kwargs: dict | None = None,
) -> dict:

    if baseline_kwargs is None:
        baseline_kwargs = {}

    results: dict = {}

    for cls in baseline_classes:
        rewards_per_trial = np.empty((n_trials, horizon), dtype=float)
        regrets_per_trial = np.empty((n_trials, horizon), dtype=float)

        followers_per_trial = None
        citation = ""
        name = cls.__name__

        for trial in range(n_trials):
            set_seed(seed_base + trial)
            game = copy.deepcopy(make_burned_in_game())
            learner = cls(game, device=device, **baseline_kwargs)
            out = learner.run(horizon)
            per_round_noisy = _extract_per_round_rewards(out, horizon)
            cum_reward = np.cumsum(per_round_noisy)


            burn_in_len = getattr(learner, "_burn_in_len", 0)
            det_per_round = _det_per_round(game, burn_in_len)
            if det_per_round is not None:
                regret_source = np.asarray(det_per_round, dtype=float)
                if regret_source.shape[0] < horizon:
                    regret_source = np.concatenate(
                        [regret_source, np.zeros(horizon - regret_source.shape[0])]
                    )
                else:
                    regret_source = regret_source[:horizon]
            else:
                regret_source = per_round_noisy
            cum_regret = compute_regret_curve(regret_source, r_opt)

            rewards_per_trial[trial] = cum_reward
            regrets_per_trial[trial] = cum_regret


            fr = out.get("follower_rewards")
            if fr is not None:
                fr = np.asarray(fr, dtype=float)
                if fr.ndim == 2 and fr.shape[0] >= horizon:
                    fr = fr[:horizon]
                    if followers_per_trial is None:
                        followers_per_trial = np.empty(
                            (n_trials, horizon, fr.shape[1]), dtype=float
                        )
                    followers_per_trial[trial] = fr
            name = out.get("name", cls.__name__)
            citation = out.get("citation", "")

        results[name] = {
            "citation": citation,
            "reward": rewards_per_trial,
            "regret": regrets_per_trial,
        }
        if followers_per_trial is not None:
            results[name]["follower_rewards"] = followers_per_trial
        print(f"  [{name}] trials={n_trials}  R(T)={regrets_per_trial[:, -1].mean():.4f}"
              f"  Σr(T)={rewards_per_trial[:, -1].mean():.4f}", flush=True)

    return results
