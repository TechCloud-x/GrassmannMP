
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from MultiBaselines.base_multi import (
    MultiFollowerNpgBase,
    MultiFollowerStack1Base,
    MultiFollowerStackNBase,
)
from MultiBaselines.grassmann_utils import project_to_grassmann, coalition_feature
from ol.oful_proj_grassmann import projection_features

from common.variables import (
    INPUT_DIM_A_NPG, INPUT_DIM_B_NPG, OUTPUT_DIM_NPG,
    INPUT_DIM_A_R1, INPUT_DIM_B_R1, OUTPUT_DIM_R1,
    INPUT_DIM_A, INPUT_DIM_B, OUTPUT_DIM,
    A_LOWER, A_UPPER, B_LOWER, B_UPPER,
    A_UPPER_STACK1, B_UPPER_STACK1,
    A_UPPER_STACK_N, B_UPPER_STACK_N,
)
from common.variables_multi import (
    GRASSMANN_K_DIM_NPG, GRASSMANN_K_DIM_STACK1, GRASSMANN_K_DIM_STACKN,
)
# Reuse — do NOT redefine — the load-or-train helper from the bipartite file.
# Per req 14, neural_ucb_flod.py stays byte-stable; we only IMPORT from it.
from baselines.neural_ucb_flod import _load_or_train_flow



_K = 50
_C = 0.05
_LR = 1e-2
_TRAIN_STEPS = 20
_HIDDEN = 16



class NeuralUCBGrassmannNpg(MultiFollowerNpgBase):
    name = "GrassmannMP (Ours)"
    citation = (
        "Coalition-Grassmann manifold UCB for Single-Leader / K-Heterogeneous-"
        "Followers Stackelberg games (this paper)"
    )

    INPUT_DIM_A = INPUT_DIM_A_NPG
    INPUT_DIM_B = INPUT_DIM_B_NPG
    OUTPUT_DIM = OUTPUT_DIM_NPG
    GRASSMANN_K = GRASSMANN_K_DIM_NPG
    WEIGHT_PATH = "saved_models/model_npg_nflow_sphere.pth"

    def __init__(self, game, device=None, a_lower=A_LOWER, a_upper=A_UPPER):
        super().__init__(game, device, a_lower=a_lower, a_upper=a_upper)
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

        self._arm_subspaces, self._arm_M_K = self._compute_arm_subspaces_and_points()

        self._P_ref = self._arm_subspaces[len(self._arms) // 2]

        self._feature_dim = self.GRASSMANN_K + self.K * self.OUTPUT_DIM
        self._arm_features = np.stack([
            coalition_feature(P, M_K, self._P_ref)
            for P, M_K in zip(self._arm_subspaces, self._arm_M_K)
        ])


        self._mlp = nn.Sequential(
            nn.Linear(self._feature_dim, _HIDDEN), nn.ReLU(),
            nn.Linear(_HIDDEN, 1),
        ).to(self.device)
        self._opt = torch.optim.Adam(self._mlp.parameters(), lr=_LR)

        self._arm_counts = np.zeros(_K, dtype=float)
        self._history_F: list[np.ndarray] = []
        self._history_r: list[float] = []
        self._last_arm = 0


    def _follower_for_arm_k(self, a: float, k: int) -> tuple[float, float]:

        return self.game._follower_oracle_k(float(a), k)

    def _arm_to_coalition(self, a: float):

        M_K = []
        for k in range(self.K):
            b_k, p_k = self._follower_for_arm_k(float(a), k)
            a_t = torch.tensor([[float(a)]], dtype=torch.float32, device=self.device)
            b_t = torch.tensor([[float(b_k), float(p_k)]],
                                dtype=torch.float32, device=self.device)
            with torch.no_grad():
                M = self._flow.map_to_sphere(a_t, b_t).detach().squeeze(0)
            M_K.append(M.cpu().numpy())
        M_K = np.stack(M_K)
        P = project_to_grassmann(M_K, k=self.GRASSMANN_K)
        return P, M_K

    def _compute_arm_subspaces_and_points(self):
        pairs = [self._arm_to_coalition(float(a)) for a in self._arms]
        Ps = np.stack([P for P, _ in pairs])
        M_Ks = np.stack([M for _, M in pairs])
        return Ps, M_Ks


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

        radius_factor = float(np.sqrt(self.GRASSMANN_K * (self.OUTPUT_DIM - self.GRASSMANN_K)))
        confidence = _C * radius_factor * gnorms / np.sqrt(np.maximum(self._arm_counts, 1))
        scores = preds + confidence
        i = int(np.argmax(scores))
        self._last_arm = i
        return float(self._arms[i])

    def update(self, t, a, b_list, p_list, r_leader_total, r_followers_list) -> None:
        self._arm_counts[self._last_arm] += 1

        self._history_F.append(self._arm_features[self._last_arm])
        self._history_r.append(float(r_leader_total))
        self._train_mlp()



class NeuralUCBGrassmannStack1(MultiFollowerStack1Base):
    name = "GrassmannMP (Ours)"
    citation = NeuralUCBGrassmannNpg.citation

    INPUT_DIM_A = INPUT_DIM_A_R1
    INPUT_DIM_B = INPUT_DIM_B_R1
    OUTPUT_DIM = OUTPUT_DIM_R1
    GRASSMANN_K = GRASSMANN_K_DIM_STACK1
    WEIGHT_PATH = "saved_models/model_r1_nflow_sphere.pth"

    def __init__(self, game, device=None,
                 a_lower=0.0, a_upper=A_UPPER_STACK1):
        super().__init__(game, device, a_lower=a_lower, a_upper=a_upper)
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
        self._arm_subspaces, self._arm_M_K = self._compute_arm_subspaces_and_points()
        self._P_ref = self._arm_subspaces[len(self._arms) // 2]
        self._feature_dim = self.GRASSMANN_K + self.K * self.OUTPUT_DIM
        self._arm_features = np.stack([
            coalition_feature(P, M_K, self._P_ref)
            for P, M_K in zip(self._arm_subspaces, self._arm_M_K)
        ])

        self._mlp = nn.Sequential(
            nn.Linear(self._feature_dim, _HIDDEN), nn.ReLU(),
            nn.Linear(_HIDDEN, 1),
        ).to(self.device)
        self._opt = torch.optim.Adam(self._mlp.parameters(), lr=_LR)

        self._arm_counts = np.zeros(_K, dtype=float)
        self._history_F: list[np.ndarray] = []
        self._history_r: list[float] = []
        self._last_arm = 0

    def _arm_to_coalition(self, a: float):
        M_K = []
        for k in range(self.K):
            b_k = self.game.best_response_k(float(a), k)
            a_t = torch.tensor([[float(a)]], dtype=torch.float32, device=self.device)
            b_t = torch.tensor([[float(b_k)]], dtype=torch.float32, device=self.device)
            with torch.no_grad():
                M = self._flow.map_to_sphere(a_t, b_t).detach().squeeze(0)
            M_K.append(M.cpu().numpy())
        M_K = np.stack(M_K)
        P = project_to_grassmann(M_K, k=self.GRASSMANN_K)
        return P, M_K

    def _compute_arm_subspaces_and_points(self):
        pairs = [self._arm_to_coalition(float(a)) for a in self._arms]
        Ps = np.stack([P for P, _ in pairs])
        M_Ks = np.stack([M for _, M in pairs])
        return Ps, M_Ks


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
        radius_factor = float(np.sqrt(self.GRASSMANN_K * (self.OUTPUT_DIM - self.GRASSMANN_K)))
        confidence = _C * radius_factor * gnorms / np.sqrt(np.maximum(self._arm_counts, 1))
        scores = preds + confidence
        i = int(np.argmax(scores))
        self._last_arm = i
        return float(self._arms[i])

    def update(self, t, a, b_list, p_list, r_leader_total, r_followers_list) -> None:
        self._arm_counts[self._last_arm] += 1
        self._history_F.append(self._arm_features[self._last_arm])
        self._history_r.append(float(r_leader_total))
        self._train_mlp()



class NeuralUCBGrassmannStackN(MultiFollowerStackNBase):
    name = "GrassmannMP (Ours)"
    citation = NeuralUCBGrassmannNpg.citation

    INPUT_DIM_A_C = INPUT_DIM_A
    INPUT_DIM_B_C = INPUT_DIM_B
    OUTPUT_DIM_C = OUTPUT_DIM
    GRASSMANN_K = GRASSMANN_K_DIM_STACKN
    WEIGHT_PATH = "saved_models/model_ssg_nflow_sphere.pth"

    def __init__(self, game, device=None,
                 a_lower=-A_UPPER_STACK_N, a_upper=A_UPPER_STACK_N):
        super().__init__(game, device, a_lower=a_lower, a_upper=a_upper)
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
        self._arm_subspaces, self._arm_M_K = self._compute_arm_subspaces_and_points()
        self._P_ref = self._arm_subspaces[len(self._arms) // 2]
        self._feature_dim = self.GRASSMANN_K + self.K * self.OUTPUT_DIM_C
        self._arm_features = np.stack([
            coalition_feature(P, M_K, self._P_ref)
            for P, M_K in zip(self._arm_subspaces, self._arm_M_K)
        ])

        self._mlp = nn.Sequential(
            nn.Linear(self._feature_dim, _HIDDEN), nn.ReLU(),
            nn.Linear(_HIDDEN, 1),
        ).to(self.device)
        self._opt = torch.optim.Adam(self._mlp.parameters(), lr=_LR)

        self._arm_counts = np.zeros(_K, dtype=float)
        self._history_F: list[np.ndarray] = []
        self._history_r: list[float] = []
        self._last_arm = 0

    def _arm_to_coalition(self, a_vec: np.ndarray):
        M_K = []
        for k in range(self.K):
            b_k = np.asarray(self.game.best_response_k(a_vec, k), dtype=float).reshape(-1)
            b_k = np.clip(b_k, -B_UPPER_STACK_N, B_UPPER_STACK_N)
            a_t = torch.tensor(a_vec[None, :], dtype=torch.float32, device=self.device)
            b_t = torch.tensor(b_k[None, :], dtype=torch.float32, device=self.device)
            with torch.no_grad():
                M = self._flow.map_to_sphere(a_t, b_t).detach().squeeze(0)
            M_K.append(M.cpu().numpy())
        M_K = np.stack(M_K)
        P = project_to_grassmann(M_K, k=self.GRASSMANN_K)
        return P, M_K

    def _compute_arm_subspaces_and_points(self):
        pairs = [self._arm_to_coalition(a) for a in self._arms]
        Ps = np.stack([P for P, _ in pairs])
        M_Ks = np.stack([M for _, M in pairs])
        return Ps, M_Ks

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
        radius_factor = float(np.sqrt(self.GRASSMANN_K * (self.OUTPUT_DIM_C - self.GRASSMANN_K)))
        confidence = _C * radius_factor * gnorms / np.sqrt(np.maximum(self._arm_counts, 1))
        scores = preds + confidence
        i = int(np.argmax(scores))
        self._last_arm = i
        return self._arms[i]

    def update(self, t, a, b_list, p_list, r_leader_total, r_followers_list) -> None:
        self._arm_counts[self._last_arm] += 1
        self._history_F.append(self._arm_features[self._last_arm])
        self._history_r.append(float(r_leader_total))
        self._train_mlp()
