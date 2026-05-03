
from __future__ import annotations

import numpy as np


def project_to_grassmann(M: np.ndarray, k: int) -> np.ndarray:

    M = np.asarray(M, dtype=float)
    if M.ndim != 2:
        raise ValueError(f"M must be 2-D (K, n); got shape {M.shape}")
    K, n = M.shape
    if k > min(K, n):
        raise ValueError(f"k={k} must be <= min(K, n) = {min(K, n)}")


    _U, _sigma, Vt = np.linalg.svd(M, full_matrices=False)
    return Vt[:k]


def principal_angles(P: np.ndarray, Q: np.ndarray) -> np.ndarray:

    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)
    if P.shape != Q.shape:
        raise ValueError(f"P {P.shape} and Q {Q.shape} must have same shape")
    M = P @ Q.T
    sigma = np.linalg.svd(M, compute_uv=False)
    sigma = np.clip(sigma, -1.0, 1.0)
    return np.arccos(sigma)


def grassmann_geodesic(P: np.ndarray, Q: np.ndarray) -> float:

    theta = principal_angles(P, Q)
    return float(np.linalg.norm(theta))


def grassmann_geodesic_batch(centers: np.ndarray, queries: np.ndarray) -> np.ndarray:

    centers = np.asarray(centers, dtype=float)
    queries = np.asarray(queries, dtype=float)
    if centers.ndim != 3 or queries.ndim != 3:
        raise ValueError("expected (N, k, n) arrays for both centers and queries")
    M, k, n = centers.shape
    Q_, k2, n2 = queries.shape
    assert (k, n) == (k2, n2), f"subspace dims mismatch: {(k, n)} vs {(k2, n2)}"

    out = np.empty((M, Q_), dtype=float)
    for i in range(M):
        for j in range(Q_):
            out[i, j] = grassmann_geodesic(centers[i], queries[j])
    return out


def coalition_feature(P: np.ndarray, M_K: np.ndarray, P_ref: np.ndarray) -> np.ndarray:

    P = np.asarray(P, dtype=float)
    P_ref = np.asarray(P_ref, dtype=float)
    M_K = np.asarray(M_K, dtype=float)

    inner = P @ P_ref.T
    sigma = np.linalg.svd(inner, compute_uv=False)
    cos_angles = np.clip(sigma, -1.0, 1.0)
    return np.concatenate([cos_angles, M_K.flatten()])


def random_grassmann_neighborhood(
    center: np.ndarray, radius: float, n_samples: int, seed=None,
) -> np.ndarray:

    rng = np.random.default_rng(seed)
    center = np.asarray(center, dtype=float)
    if center.ndim != 2:
        raise ValueError(f"center must be (k, n); got {center.shape}")
    k, n = center.shape

    out = np.empty((n_samples, k, n), dtype=float)
    for i in range(n_samples):
        eps = rng.normal(size=(k, n))

        eps = eps - eps @ center.T @ center
        e_norm = np.linalg.norm(eps)
        if e_norm < 1e-12:
            out[i] = center
            continue
        u = float(rng.uniform(0.0, radius))
        eps = eps / e_norm * u

        Q_, _ = np.linalg.qr((center + eps).T)
        out[i] = Q_.T
    return out
