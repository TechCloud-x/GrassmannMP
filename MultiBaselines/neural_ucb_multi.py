
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from MultiBaselines.base_multi import (
    MultiFollowerNpgBase,
    MultiFollowerStack1Base,
    MultiFollowerStackNBase,
)
from common.variables import (
    A_LOWER, A_UPPER,
    A_UPPER_STACK1,
    A_UPPER_STACK_N,
)

_K = 50
_C = 0.05
_LR = 1e-2
_TRAIN_STEPS = 20
_HIDDEN = 16

_CITATION = (
    "Anonymous, "
    "'Neural Contextual Bandits with UCB-based Exploration,' ICML 2020"
)




def _build_mlp(in_dim: int, hidden: int, device) -> tuple:
    model = nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=_LR)
    return model, opt


def _train_mlp(model, opt, history: list, device, steps: int = _TRAIN_STEPS):
    if not history:
        return
    xs = np.stack([a for a, _ in history]).astype(np.float32)
    ys = np.asarray([r for _, r in history], dtype=np.float32)
    x = torch.tensor(xs, device=device)
    y = torch.tensor(ys, device=device).unsqueeze(1)
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        nn.functional.mse_loss(model(x), y).backward()
        opt.step()


def _grad_norm(model, a_vec: np.ndarray, device: torch.device) -> float:
    model.zero_grad()
    x = torch.tensor(a_vec.astype(np.float32), device=device).unsqueeze(0)
    out = model(x)
    out.backward()
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.data.norm(2).item() ** 2
    return total ** 0.5


def _nearest_arm(arms: np.ndarray, a_vec: np.ndarray) -> int:
    diffs = arms - a_vec
    return int(np.argmin((diffs * diffs).sum(axis=1)))




class NeuralUCBMultiNpg(MultiFollowerNpgBase):


    name = "NeuralUCB"
    citation = _CITATION

    def __init__(self, game, device=None, **kw):
        super().__init__(game, device, a_lower=A_LOWER, a_upper=A_UPPER, **kw)
        self._arms = np.linspace(A_LOWER + 1e-3, A_UPPER, _K).reshape(_K, 1)
        self._arm_counts = np.zeros(_K, dtype=float)
        self._model, self._opt = _build_mlp(1, _HIDDEN, self.device)
        self._history: list[tuple[np.ndarray, float]] = []

    def select_action(self, t: int):
        self._model.eval()
        arms_t = torch.tensor(self._arms, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            preds = self._model(arms_t).squeeze(-1).cpu().numpy()
        gnorms = np.array([_grad_norm(self._model, a, self.device) for a in self._arms])
        confidence = _C * gnorms / np.sqrt(np.maximum(self._arm_counts, 1))
        idx = int(np.argmax(preds + confidence))
        self._last_arm = idx
        return float(self._arms[idx, 0])

    def update(self, t, a, b_list, p_list, r_leader_total, r_followers_list):
        a_arr = np.array([[float(a)]], dtype=np.float32)
        self._arm_counts[_nearest_arm(self._arms, a_arr)] += 1
        self._history.append((a_arr.reshape(1), float(r_leader_total)))
        _train_mlp(self._model, self._opt, self._history, self.device)



class NeuralUCBMultiStack1(MultiFollowerStack1Base):


    name = "NeuralUCB"
    citation = _CITATION

    def __init__(self, game, device=None, **kw):
        super().__init__(game, device, a_lower=0.0, a_upper=A_UPPER_STACK1, **kw)
        self._arms = np.linspace(1e-3, A_UPPER_STACK1, _K).reshape(_K, 1)
        self._arm_counts = np.zeros(_K, dtype=float)
        self._model, self._opt = _build_mlp(1, _HIDDEN, self.device)
        self._history: list[tuple[np.ndarray, float]] = []

    def select_action(self, t: int):
        self._model.eval()
        arms_t = torch.tensor(self._arms, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            preds = self._model(arms_t).squeeze(-1).cpu().numpy()
        gnorms = np.array([_grad_norm(self._model, a, self.device) for a in self._arms])
        confidence = _C * gnorms / np.sqrt(np.maximum(self._arm_counts, 1))
        idx = int(np.argmax(preds + confidence))
        self._last_arm = idx
        return float(self._arms[idx, 0])

    def update(self, t, a, b_list, p_list, r_leader_total, r_followers_list):
        a_arr = np.array([[float(a)]], dtype=np.float32)
        self._arm_counts[_nearest_arm(self._arms, a_arr)] += 1
        self._history.append((a_arr.reshape(1), float(r_leader_total)))
        _train_mlp(self._model, self._opt, self._history, self.device)




class NeuralUCBMultiStackN(MultiFollowerStackNBase):


    name = "NeuralUCB"
    citation = _CITATION

    def __init__(self, game, device=None, **kw):
        super().__init__(game, device, a_lower=-A_UPPER_STACK_N, a_upper=A_UPPER_STACK_N, **kw)
        self._arms = self._sample_arms_nd(_K)
        self._arm_counts = np.zeros(_K, dtype=float)
        self._model, self._opt = _build_mlp(self.n_dims, _HIDDEN, self.device)
        self._history: list[tuple[np.ndarray, float]] = []

    def select_action(self, t: int):
        self._model.eval()
        arms_t = torch.tensor(self._arms, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            preds = self._model(arms_t).squeeze(-1).cpu().numpy()
        gnorms = np.array([_grad_norm(self._model, a, self.device) for a in self._arms])
        confidence = _C * gnorms / np.sqrt(np.maximum(self._arm_counts, 1))
        idx = int(np.argmax(preds + confidence))
        self._last_arm = idx
        return self._arms[idx]

    def update(self, t, a, b_list, p_list, r_leader_total, r_followers_list):
        a_arr = np.asarray(a, dtype=np.float32).reshape(1, -1)
        self._arm_counts[_nearest_arm(self._arms, a_arr)] += 1
        self._history.append((np.asarray(a, dtype=np.float32).reshape(-1), float(r_leader_total)))
        _train_mlp(self._model, self._opt, self._history, self.device)
