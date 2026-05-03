import numpy as np
from scipy.spatial.distance import euclidean
from numpy.linalg import norm
import torch
import warnings

def spherical_to_cartesian(r, theta, phi):
    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)
    return np.array([x, y, z])

def geodesic_distance_on_sphere(p1, p2):
    return np.arccos(np.dot(p1, p2) / (norm(p1) * norm(p2)))

def normalize_to_sphere(point):
    return point / norm(point)

def point_on_geodesic_circle(center, radius, angle):

    c = np.asarray(center, dtype=float)
    c = c / max(np.linalg.norm(c), 1e-12)
    d = c.shape[0]


    abs_c = np.abs(c)
    i1 = int(np.argmin(abs_c))
    e1 = np.zeros(d); e1[i1] = 1.0
    e1 = e1 - np.dot(e1, c) * c
    n1 = np.linalg.norm(e1)
    if n1 < 1e-9:

        i1_alt = (i1 + 1) % d
        e1 = np.zeros(d); e1[i1_alt] = 1.0
        e1 = e1 - np.dot(e1, c) * c
        n1 = np.linalg.norm(e1)
    e1 = e1 / max(n1, 1e-12)


    if d == 2:
        return np.cos(radius) * c + np.sin(radius) * e1
    i2 = int(np.argsort(abs_c)[1])
    if i2 == i1:
        i2 = (i1 + 1) % d
    e2 = np.zeros(d); e2[i2] = 1.0
    e2 = e2 - np.dot(e2, c) * c - np.dot(e2, e1) * e1
    n2 = np.linalg.norm(e2)
    if n2 < 1e-9:

        for j in range(d):
            if j == i1:
                continue
            ej = np.zeros(d); ej[j] = 1.0
            ej = ej - np.dot(ej, c) * c - np.dot(ej, e1) * e1
            nj = np.linalg.norm(ej)
            if nj > 1e-9:
                e2 = ej / nj
                break
        else:
            return np.cos(radius) * c + np.sin(radius) * e1
    else:
        e2 = e2 / n2

    return np.cos(radius) * c + np.sin(radius) * (np.cos(angle) * e1 + np.sin(angle) * e2)

def random_action_on_circle(center, radius):
    theta = np.random.uniform(0, 2 * np.pi)
    return point_on_geodesic_circle(center, radius, theta)

def action_minimizing_geodesic_distance(theta_A_cart, radius_A, theta_B_cart, num_points=100):
    best_action = None
    min_distance = np.inf
    for angle in np.linspace(0, 2 * np.pi, num_points):
        action = point_on_geodesic_circle(theta_A_cart, radius_A, angle)
        distance = geodesic_distance_on_sphere(action, theta_B_cart)
        if distance < min_distance:
            min_distance = distance
            best_action = action
    return best_action

def gisa_algorithm(t, theta_A, theta_B, C_t, D=None):

    radius_A = C_t(t)
    radius_B = C_t(t)

    theta_A_cart = normalize_to_sphere(theta_A)
    theta_B_cart = normalize_to_sphere(theta_B)
    geodesic_dist = geodesic_distance_on_sphere(theta_A_cart, theta_B_cart)
    overlap = geodesic_dist < (radius_A + radius_B)
    if overlap > 0.5:
        action = random_action_on_circle(theta_A_cart, radius_A)
    else:
        action = action_minimizing_geodesic_distance(theta_A_cart, radius_A, theta_B_cart)
    if action is None:
        action = random_action_on_circle(theta_A_cart, radius_A)
    return action, radius_A, radius_B

def lin_reg(manifold_points, rewards, reg_lambda=1e-6):
    mask = ~(torch.isnan(manifold_points).any(dim=1) | torch.isnan(rewards) |
             torch.isinf(manifold_points).any(dim=1) | torch.isinf(rewards))
    if mask.sum() < manifold_points.size(0):
        warnings.warn(f"Removed {manifold_points.size(0) - mask.sum().item()} rows due to NaNs or Infs.")
    manifold_points_clean = manifold_points[mask]
    rewards_clean = rewards[mask]
    XtX = manifold_points_clean.T @ manifold_points_clean

    XtX_reg = XtX + reg_lambda * torch.eye(XtX.size(0), device=XtX.device, dtype=XtX.dtype)
    XtX_inv = torch.pinverse(XtX_reg)
    XtY = manifold_points_clean.T @ rewards_clean
    weights = XtX_inv @ XtY
    weights = weights.squeeze()
    return weights
