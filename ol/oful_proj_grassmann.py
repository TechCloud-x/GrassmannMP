
from __future__ import annotations

import numpy as np


def projection_features(P: np.ndarray) -> np.ndarray:

    return (P.T @ P).flatten()


def fit_grassmann_regression(arm_subspaces: np.ndarray, rewards: np.ndarray, lam=1e-6):

    arm_subspaces = np.asarray(arm_subspaces, dtype=float)
    rewards       = np.asarray(rewards,       dtype=float)
    if arm_subspaces.ndim != 3:
        raise ValueError(f"arm_subspaces must be (T, k, n); got {arm_subspaces.shape}")
    T_obs, k, n = arm_subspaces.shape
    X = np.stack([projection_features(P) for P in arm_subspaces])
    XtX = X.T @ X + lam * np.eye(X.shape[1])
    return np.linalg.solve(XtX, X.T @ rewards)


def grassmann_ucb_radius(t: int, k: int, n: int, C: float = 1.0) -> float:

    if t < 1:
        return float("inf")
    return float(C * np.sqrt(k * (n - k) * np.log(t + 1) / (t + 1)))


def naive_perfollower_radius(t: int, K: int, n: int, C: float = 1.0) -> float:

    if t < 1:
        return float("inf")
    return float(C * K * np.sqrt(n * np.log(t + 1) / (t + 1)))


def gisa_algorithm_grassmann(
    t: int,
    arm_subspaces: np.ndarray,
    theta_grass: np.ndarray,
    k: int,
    n: int,
    C: float = 1.0,
):

    arm_subspaces = np.asarray(arm_subspaces, dtype=float)
    if arm_subspaces.ndim != 3:
        raise ValueError(f"arm_subspaces must be (K_arms, k, n); got {arm_subspaces.shape}")
    K_arms = arm_subspaces.shape[0]
    radius = grassmann_ucb_radius(t, k, n, C=C)


    mean_scores = np.empty(K_arms)
    feat_norms  = np.empty(K_arms)
    for i in range(K_arms):
        feat = projection_features(arm_subspaces[i])
        mean_scores[i] = float(theta_grass @ feat)
        feat_norms[i]  = float(np.linalg.norm(feat))


    ucb_scores = mean_scores + radius * feat_norms
    best_arm_idx = int(np.argmax(ucb_scores))
    return best_arm_idx, ucb_scores, radius
