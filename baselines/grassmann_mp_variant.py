
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from baselines.base import BaselineLearner
from baselines.adapters import BaselineFor1D, BaselineForND
from baselines.neural_ucb_flod import _load_or_train_flow
from common.variables import (
    INPUT_DIM_A_NPG, INPUT_DIM_B_NPG, OUTPUT_DIM_NPG,
    INPUT_DIM_A_R1, INPUT_DIM_B_R1, OUTPUT_DIM_R1,
    INPUT_DIM_A, INPUT_DIM_B, OUTPUT_DIM,
    A_LOWER, A_UPPER,
    A_UPPER_STACK1, B_UPPER_STACK1,
    A_UPPER_STACK_N, B_UPPER_STACK_N,
)
from games.npg import reactive_riskless_follower_strategy



_K = 50
_C = 0.05
_LR = 1e-2
_TRAIN_STEPS = 20
_HIDDEN = 16


def _augment_feature(arm_M: np.ndarray, M_ref: np.ndarray) -> np.ndarray:

    norms = np.linalg.norm(arm_M, axis=1, keepdims=True)
    arm_unit = arm_M / np.maximum(norms, 1e-9)
    M_ref_unit = M_ref / max(float(np.linalg.norm(M_ref)), 1e-9)
    cos = np.clip(arm_unit @ M_ref_unit, -1.0, 1.0)
    return np.concatenate([cos[:, None], arm_M], axis=1)



class GrassmannMPVariantNpg(BaselineLearner):
    name = "GrassmannMP-Variant"
    citation = (
        "GrassmannMP (this paper), 2-player adaptation: NeuralUCB on the GISA "
        "spherical manifold augmented with a principal-angle cosine."
    )

    INPUT_DIM_A = INPUT_DIM_A_NPG
    INPUT_DIM_B = INPUT_DIM_B_NPG
    OUTPUT_DIM = OUTPUT_DIM_NPG
    WEIGHT_PATH = "saved_models/model_npg_nflow_sphere.pth"

    def __init__(self, game, device=None, **kwargs):
        super().__init__(game, device, **kwargs)
        self._flow = _load_or_train_flow(
            self.WEIGHT_PATH, self.INPUT_DIM_A, self.INPUT_DIM_B, self.OUTPUT_DIM,
            train_a_lo=A_LOWER, train_a_hi=A_UPPER,
            train_b_lo=0.0, train_b_hi=1.0,
            device=self.device,
        )
        self._flow.eval()
        for p in self._flow.parameters():
            p.requires_grad_(False)

        self._arms = self._grid(_K, self.a_lower, self.a_upper)

        a_list, b_list = [], []
        for a in self._arms:
            b, p = reactive_riskless_follower_strategy(self.game.get_history(), float(a))
            a_list.append([float(a)])
            b_list.append([float(b), float(p)])
        a_t = torch.tensor(a_list, dtype=torch.float32, device=self.device)
        b_t = torch.tensor(b_list, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            self._arm_M = self._flow.map_to_sphere(a_t, b_t).detach().cpu().numpy()
        if self._arm_M.ndim == 1:
            self._arm_M = self._arm_M[None, :]


        self._M_ref = self._arm_M[len(self._arms) // 2]
        self._arm_features = _augment_feature(self._arm_M, self._M_ref)
        self._feature_dim = self._arm_features.shape[1]

        self._mlp = nn.Sequential(
            nn.Linear(self._feature_dim, _HIDDEN), nn.ReLU(),
            nn.Linear(_HIDDEN, 1),
        ).to(self.device)
        self._opt = torch.optim.Adam(self._mlp.parameters(), lr=_LR)

        self._arm_counts = np.zeros(_K, dtype=float)
        self._history_F: list[np.ndarray] = []
        self._history_r: list[float] = []
        self._last_arm = 0

    def _train_mlp(self) -> None:
        if not self._history_F:
            return
        x = torch.tensor(np.stack(self._history_F), dtype=torch.float32, device=self.device)
        y = torch.tensor(self._history_r, dtype=torch.float32, device=self.device).unsqueeze(1)
        self._mlp.train()
        for _ in range(_TRAIN_STEPS):
            self._opt.zero_grad()
            loss = nn.functional.mse_loss(self._mlp(x), y)
            loss.backward()
            self._opt.step()

    def _grad_norm(self, feat: torch.Tensor) -> float:
        self._mlp.zero_grad()
        out = self._mlp(feat.unsqueeze(0))
        out.backward()
        total = 0.0
        for p in self._mlp.parameters():
            if p.grad is not None:
                total += p.grad.data.norm(2).item() ** 2
        return total ** 0.5

    def select_action(self, t: int) -> float:
        self._mlp.eval()
        feats_t = torch.tensor(self._arm_features, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            preds = self._mlp(feats_t).squeeze(-1).cpu().numpy()
        gnorms = np.array([self._grad_norm(feats_t[i]) for i in range(_K)])
        confidence = _C * gnorms / np.sqrt(np.maximum(self._arm_counts, 1))
        scores = preds + confidence
        i = int(np.argmax(scores))
        self._last_arm = i
        return float(self._arms[i])

    def update(self, t, a, b, p, r_leader, r_follower) -> None:
        self._arm_counts[self._last_arm] += 1
        self._history_F.append(self._arm_features[self._last_arm])
        self._history_r.append(float(r_leader))
        self._train_mlp()



class GrassmannMPVariantStack1(BaselineFor1D):
    name = "GrassmannMP-Variant"
    citation = GrassmannMPVariantNpg.citation

    INPUT_DIM_A = INPUT_DIM_A_R1
    INPUT_DIM_B = INPUT_DIM_B_R1
    OUTPUT_DIM = OUTPUT_DIM_R1
    WEIGHT_PATH = "saved_models/model_r1_nflow_sphere.pth"

    def __init__(self, game, device=None, **kwargs):
        super().__init__(game, device, **kwargs)
        self._flow = _load_or_train_flow(
            self.WEIGHT_PATH, self.INPUT_DIM_A, self.INPUT_DIM_B, self.OUTPUT_DIM,
            train_a_lo=0.0, train_a_hi=A_UPPER_STACK1,
            train_b_lo=0.0, train_b_hi=B_UPPER_STACK1,
            device=self.device,
        )
        self._flow.eval()
        for p in self._flow.parameters():
            p.requires_grad_(False)

        self._arms = self._grid(_K, self.a_lower, self.a_upper)
        a_list, b_list = [], []
        for a in self._arms:
            b = float(self.game.best_response(float(a)))
            a_list.append([float(a)]); b_list.append([b])
        a_t = torch.tensor(a_list, dtype=torch.float32, device=self.device)
        b_t = torch.tensor(b_list, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            self._arm_M = self._flow.map_to_sphere(a_t, b_t).detach().cpu().numpy()
        if self._arm_M.ndim == 1:
            self._arm_M = self._arm_M[None, :]

        self._M_ref = self._arm_M[len(self._arms) // 2]
        self._arm_features = _augment_feature(self._arm_M, self._M_ref)
        self._feature_dim = self._arm_features.shape[1]

        self._mlp = nn.Sequential(
            nn.Linear(self._feature_dim, _HIDDEN), nn.ReLU(),
            nn.Linear(_HIDDEN, 1),
        ).to(self.device)
        self._opt = torch.optim.Adam(self._mlp.parameters(), lr=_LR)

        self._arm_counts = np.zeros(_K, dtype=float)
        self._history_F: list[np.ndarray] = []
        self._history_r: list[float] = []
        self._last_arm = 0

    def _train_mlp(self) -> None:
        if not self._history_F:
            return
        x = torch.tensor(np.stack(self._history_F), dtype=torch.float32, device=self.device)
        y = torch.tensor(self._history_r, dtype=torch.float32, device=self.device).unsqueeze(1)
        self._mlp.train()
        for _ in range(_TRAIN_STEPS):
            self._opt.zero_grad()
            loss = nn.functional.mse_loss(self._mlp(x), y)
            loss.backward()
            self._opt.step()

    def _grad_norm(self, feat: torch.Tensor) -> float:
        self._mlp.zero_grad()
        out = self._mlp(feat.unsqueeze(0))
        out.backward()
        total = 0.0
        for p in self._mlp.parameters():
            if p.grad is not None:
                total += p.grad.data.norm(2).item() ** 2
        return total ** 0.5

    def select_action(self, t: int) -> float:
        self._mlp.eval()
        feats_t = torch.tensor(self._arm_features, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            preds = self._mlp(feats_t).squeeze(-1).cpu().numpy()
        gnorms = np.array([self._grad_norm(feats_t[i]) for i in range(_K)])
        confidence = _C * gnorms / np.sqrt(np.maximum(self._arm_counts, 1))
        scores = preds + confidence
        i = int(np.argmax(scores))
        self._last_arm = i
        return float(self._arms[i])

    def update(self, t, a, b, p, r_leader, r_follower) -> None:
        self._arm_counts[self._last_arm] += 1
        self._history_F.append(self._arm_features[self._last_arm])
        self._history_r.append(float(r_leader))
        self._train_mlp()



class GrassmannMPVariantStackN(BaselineForND):
    name = "GrassmannMP-Variant"
    citation = GrassmannMPVariantNpg.citation

    INPUT_DIM_A_C = INPUT_DIM_A
    INPUT_DIM_B_C = INPUT_DIM_B
    OUTPUT_DIM_C = OUTPUT_DIM
    WEIGHT_PATH = "saved_models/model_ssg_nflow_sphere.pth"

    def __init__(self, game, device=None, **kwargs):
        super().__init__(game, device, **kwargs)
        self._flow = _load_or_train_flow(
            self.WEIGHT_PATH, self.INPUT_DIM_A_C, self.INPUT_DIM_B_C, self.OUTPUT_DIM_C,
            train_a_lo=-A_UPPER_STACK_N, train_a_hi=A_UPPER_STACK_N,
            train_b_lo=-B_UPPER_STACK_N, train_b_hi=B_UPPER_STACK_N,
            device=self.device,
        )
        self._flow.eval()
        for p in self._flow.parameters():
            p.requires_grad_(False)

        self._arms = self._sample_arms_nd(_K)
        b_arr = np.stack([
            np.clip(np.asarray(self.game.best_response(a), dtype=float).reshape(-1),
                    -B_UPPER_STACK_N, B_UPPER_STACK_N)
            for a in self._arms
        ])
        a_t = torch.tensor(self._arms, dtype=torch.float32, device=self.device)
        b_t = torch.tensor(b_arr, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            self._arm_M = self._flow.map_to_sphere(a_t, b_t).detach().cpu().numpy()
        if self._arm_M.ndim == 1:
            self._arm_M = self._arm_M[None, :]

        self._M_ref = self._arm_M[len(self._arms) // 2]
        self._arm_features = _augment_feature(self._arm_M, self._M_ref)
        self._feature_dim = self._arm_features.shape[1]

        self._mlp = nn.Sequential(
            nn.Linear(self._feature_dim, _HIDDEN), nn.ReLU(),
            nn.Linear(_HIDDEN, 1),
        ).to(self.device)
        self._opt = torch.optim.Adam(self._mlp.parameters(), lr=_LR)

        self._arm_counts = np.zeros(_K, dtype=float)
        self._history_F: list[np.ndarray] = []
        self._history_r: list[float] = []
        self._last_arm = 0

    def _train_mlp(self) -> None:
        if not self._history_F:
            return
        x = torch.tensor(np.stack(self._history_F), dtype=torch.float32, device=self.device)
        y = torch.tensor(self._history_r, dtype=torch.float32, device=self.device).unsqueeze(1)
        self._mlp.train()
        for _ in range(_TRAIN_STEPS):
            self._opt.zero_grad()
            loss = nn.functional.mse_loss(self._mlp(x), y)
            loss.backward()
            self._opt.step()

    def _grad_norm(self, feat: torch.Tensor) -> float:
        self._mlp.zero_grad()
        out = self._mlp(feat.unsqueeze(0))
        out.backward()
        total = 0.0
        for p in self._mlp.parameters():
            if p.grad is not None:
                total += p.grad.data.norm(2).item() ** 2
        return total ** 0.5

    def select_action(self, t: int):
        self._mlp.eval()
        feats_t = torch.tensor(self._arm_features, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            preds = self._mlp(feats_t).squeeze(-1).cpu().numpy()
        gnorms = np.array([self._grad_norm(feats_t[i]) for i in range(_K)])
        confidence = _C * gnorms / np.sqrt(np.maximum(self._arm_counts, 1))
        scores = preds + confidence
        i = int(np.argmax(scores))
        self._last_arm = i
        return self._arms[i]

    def update(self, t, a, b, p, r_leader, r_follower) -> None:
        self._arm_counts[self._last_arm] += 1
        self._history_F.append(self._arm_features[self._last_arm])
        self._history_r.append(float(r_leader))
        self._train_mlp()
