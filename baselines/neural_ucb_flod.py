
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from baselines.base import BaselineLearner
from baselines.adapters import BaselineFor1D, BaselineForND
from common.variables import (
    INPUT_DIM_A_NPG, INPUT_DIM_B_NPG, OUTPUT_DIM_NPG,
    INPUT_DIM_A_R1, INPUT_DIM_B_R1, OUTPUT_DIM_R1,
    INPUT_DIM_A, INPUT_DIM_B, OUTPUT_DIM,
    A_LOWER, A_UPPER,
    A_UPPER_STACK1, B_UPPER_STACK1,
    A_UPPER_STACK_N, B_UPPER_STACK_N,
    STACK_EMB_HIDDEN_DIM_1, FLOW_LENGTH,
    NUM_SAMPLES, BATCH_SIZE, NUM_EPOCHS,
)
from embeddings.nflows_sphere_inv import (
    SphericalMappingNetWithFlows,
    initialize_flow_model,
    train_flow_minibatch,
)
from games.npg import reactive_riskless_follower_strategy



_K = 50
_C = 0.05
_LR = 1e-2
_TRAIN_STEPS = 20
_HIDDEN = 16


def _load_or_train_flow(
    weight_path: str,
    input_dim_A: int, input_dim_B: int, output_dim: int,
    train_a_lo: float, train_a_hi: float,
    train_b_lo: float, train_b_hi: float,
    device,
) -> SphericalMappingNetWithFlows:

    model = SphericalMappingNetWithFlows(
        input_dim_A, input_dim_B, STACK_EMB_HIDDEN_DIM_1,
        restrict_to_positive_quadrant=False,
        output_dim=output_dim,
        flow_layers=FLOW_LENGTH,
    )
    if os.path.isfile(weight_path):
        model.load_state_dict(torch.load(weight_path, weights_only=True))
    else:
        initialize_flow_model(model)
        data_A = torch.FloatTensor(NUM_SAMPLES, input_dim_A).uniform_(train_a_lo, train_a_hi).to(device)
        data_B = torch.FloatTensor(NUM_SAMPLES, input_dim_B).uniform_(train_b_lo, train_b_hi).to(device)
        train_flow_minibatch(model, data_A, data_B, batch_size=BATCH_SIZE, epochs=NUM_EPOCHS)
        model.save_weights(weight_path)
    return model.to(device)



class NeuralUCBFlowNpg(BaselineLearner):
    name = "NeuralUCB-Flow"
    citation = (
        "NeuralUCB (Anonymous, ICML 2020) on the GISA spherical manifold"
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
        self._arm_M: Optional[torch.Tensor] = None
        self._refresh_arm_manifold()

        self._mlp = nn.Sequential(
            nn.Linear(self.OUTPUT_DIM, _HIDDEN), nn.ReLU(),
            nn.Linear(_HIDDEN, 1),
        ).to(self.device)
        self._opt = torch.optim.Adam(self._mlp.parameters(), lr=_LR)

        self._arm_counts = np.zeros(_K, dtype=float)
        self._history_M: list[np.ndarray] = []
        self._history_r: list[float] = []
        self._last_arm = 0


    def _follower_for_arm(self, a: float) -> tuple[float, float]:

        b, p = reactive_riskless_follower_strategy(self.game.get_history(), float(a))
        return float(b), float(p)

    def _refresh_arm_manifold(self) -> None:
        a_list, b_list = [], []
        for a in self._arms:
            b, p = self._follower_for_arm(a)
            a_list.append([float(a)])
            b_list.append([b, p])  # 2-D follower vector
        a_t = torch.tensor(a_list, dtype=torch.float32, device=self.device)
        b_t = torch.tensor(b_list, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            self._arm_M = self._flow.map_to_sphere(a_t, b_t).detach()
            if self._arm_M.dim() == 1:
                self._arm_M = self._arm_M.unsqueeze(0)

    def _action_manifold(self, a: float, b: float, p: float) -> np.ndarray:
        a_t = torch.tensor([[float(a)]], dtype=torch.float32, device=self.device)
        b_t = torch.tensor([[float(b), float(p)]], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            M = self._flow.map_to_sphere(a_t, b_t).detach().squeeze(0)
        return M.cpu().numpy()


    def _train_mlp(self) -> None:
        if not self._history_M:
            return
        x = torch.tensor(np.stack(self._history_M), dtype=torch.float32, device=self.device)
        y = torch.tensor(self._history_r, dtype=torch.float32, device=self.device).unsqueeze(1)
        self._mlp.train()
        for _ in range(_TRAIN_STEPS):
            self._opt.zero_grad()
            loss = nn.functional.mse_loss(self._mlp(x), y)
            loss.backward()
            self._opt.step()

    def _grad_norm(self, m_x: torch.Tensor) -> float:
        self._mlp.zero_grad()
        out = self._mlp(m_x.unsqueeze(0))
        out.backward()
        total = 0.0
        for p in self._mlp.parameters():
            if p.grad is not None:
                total += p.grad.data.norm(2).item() ** 2
        return total ** 0.5

    def select_action(self, t: int) -> float:
        self._mlp.eval()
        with torch.no_grad():
            preds = self._mlp(self._arm_M).squeeze(-1).cpu().numpy()
        gnorms = np.array([self._grad_norm(self._arm_M[i]) for i in range(_K)])
        confidence = _C * gnorms / np.sqrt(np.maximum(self._arm_counts, 1))
        scores = preds + confidence
        i = int(np.argmax(scores))
        self._last_arm = i
        return float(self._arms[i])

    def update(self, t, a, b, p, r_leader, r_follower) -> None:
        self._arm_counts[self._last_arm] += 1

        m_x = self._arm_M[self._last_arm].detach().cpu().numpy()
        self._history_M.append(m_x)
        self._history_r.append(float(r_leader))
        self._train_mlp()



class NeuralUCBFlowStack1(BaselineFor1D):
    name = "NeuralUCB-Flow"
    citation = NeuralUCBFlowNpg.citation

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
        self._refresh_arm_manifold()

        self._mlp = nn.Sequential(
            nn.Linear(self.OUTPUT_DIM, _HIDDEN), nn.ReLU(),
            nn.Linear(_HIDDEN, 1),
        ).to(self.device)
        self._opt = torch.optim.Adam(self._mlp.parameters(), lr=_LR)

        self._arm_counts = np.zeros(_K, dtype=float)
        self._history_M: list[np.ndarray] = []
        self._history_r: list[float] = []
        self._last_arm = 0

    def _follower_for_arm(self, a: float) -> float:
        return float(self.game.best_response(float(a)))

    def _refresh_arm_manifold(self) -> None:
        a_list, b_list = [], []
        for a in self._arms:
            a_list.append([float(a)])
            b_list.append([self._follower_for_arm(a)])
        a_t = torch.tensor(a_list, dtype=torch.float32, device=self.device)
        b_t = torch.tensor(b_list, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            self._arm_M = self._flow.map_to_sphere(a_t, b_t).detach()
            if self._arm_M.dim() == 1:
                self._arm_M = self._arm_M.unsqueeze(0)

    def _train_mlp(self) -> None:
        if not self._history_M:
            return
        x = torch.tensor(np.stack(self._history_M), dtype=torch.float32, device=self.device)
        y = torch.tensor(self._history_r, dtype=torch.float32, device=self.device).unsqueeze(1)
        self._mlp.train()
        for _ in range(_TRAIN_STEPS):
            self._opt.zero_grad()
            loss = nn.functional.mse_loss(self._mlp(x), y)
            loss.backward()
            self._opt.step()

    def _grad_norm(self, m_x: torch.Tensor) -> float:
        self._mlp.zero_grad()
        out = self._mlp(m_x.unsqueeze(0))
        out.backward()
        total = 0.0
        for p in self._mlp.parameters():
            if p.grad is not None:
                total += p.grad.data.norm(2).item() ** 2
        return total ** 0.5

    def select_action(self, t: int) -> float:
        self._mlp.eval()
        with torch.no_grad():
            preds = self._mlp(self._arm_M).squeeze(-1).cpu().numpy()
        gnorms = np.array([self._grad_norm(self._arm_M[i]) for i in range(_K)])
        confidence = _C * gnorms / np.sqrt(np.maximum(self._arm_counts, 1))
        scores = preds + confidence
        i = int(np.argmax(scores))
        self._last_arm = i
        return float(self._arms[i])

    def update(self, t, a, b, p, r_leader, r_follower) -> None:
        self._arm_counts[self._last_arm] += 1
        m_x = self._arm_M[self._last_arm].detach().cpu().numpy()
        self._history_M.append(m_x)
        self._history_r.append(float(r_leader))
        self._train_mlp()



class NeuralUCBFlowStackN(BaselineForND):
    name = "NeuralUCB-Flow"
    citation = NeuralUCBFlowNpg.citation

    INPUT_DIM_A = INPUT_DIM_A
    INPUT_DIM_B = INPUT_DIM_B
    OUTPUT_DIM = OUTPUT_DIM
    WEIGHT_PATH = "saved_models/model_ssg_nflow_sphere.pth"

    def __init__(self, game, device=None, **kwargs):
        super().__init__(game, device, **kwargs)
        self._flow = _load_or_train_flow(
            self.WEIGHT_PATH, self.INPUT_DIM_A, self.INPUT_DIM_B, self.OUTPUT_DIM,
            train_a_lo=-A_UPPER_STACK_N, train_a_hi=A_UPPER_STACK_N,
            train_b_lo=-B_UPPER_STACK_N, train_b_hi=B_UPPER_STACK_N,
            device=self.device,
        )
        self._flow.eval()
        for p in self._flow.parameters():
            p.requires_grad_(False)

        self._arms = self._sample_arms_nd(_K)
        self._refresh_arm_manifold()

        self._mlp = nn.Sequential(
            nn.Linear(self.OUTPUT_DIM, _HIDDEN), nn.ReLU(),
            nn.Linear(_HIDDEN, 1),
        ).to(self.device)
        self._opt = torch.optim.Adam(self._mlp.parameters(), lr=_LR)

        self._arm_counts = np.zeros(_K, dtype=float)
        self._history_M: list[np.ndarray] = []
        self._history_r: list[float] = []
        self._last_arm = 0

    def _follower_for_arm(self, a_vec: np.ndarray) -> np.ndarray:
        b = np.asarray(self.game.best_response(a_vec), dtype=float).reshape(-1)
        return np.clip(b, -B_UPPER_STACK_N, B_UPPER_STACK_N)

    def _refresh_arm_manifold(self) -> None:
        a_list = self._arms
        b_list = np.stack([self._follower_for_arm(a) for a in a_list])
        a_t = torch.tensor(a_list, dtype=torch.float32, device=self.device)
        b_t = torch.tensor(b_list, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            self._arm_M = self._flow.map_to_sphere(a_t, b_t).detach()
            if self._arm_M.dim() == 1:
                self._arm_M = self._arm_M.unsqueeze(0)

    def _train_mlp(self) -> None:
        if not self._history_M:
            return
        x = torch.tensor(np.stack(self._history_M), dtype=torch.float32, device=self.device)
        y = torch.tensor(self._history_r, dtype=torch.float32, device=self.device).unsqueeze(1)
        self._mlp.train()
        for _ in range(_TRAIN_STEPS):
            self._opt.zero_grad()
            loss = nn.functional.mse_loss(self._mlp(x), y)
            loss.backward()
            self._opt.step()

    def _grad_norm(self, m_x: torch.Tensor) -> float:
        self._mlp.zero_grad()
        out = self._mlp(m_x.unsqueeze(0))
        out.backward()
        total = 0.0
        for p in self._mlp.parameters():
            if p.grad is not None:
                total += p.grad.data.norm(2).item() ** 2
        return total ** 0.5

    def select_action(self, t: int):
        self._mlp.eval()
        with torch.no_grad():
            preds = self._mlp(self._arm_M).squeeze(-1).cpu().numpy()
        gnorms = np.array([self._grad_norm(self._arm_M[i]) for i in range(_K)])
        confidence = _C * gnorms / np.sqrt(np.maximum(self._arm_counts, 1))
        scores = preds + confidence
        i = int(np.argmax(scores))
        self._last_arm = i
        return self._arms[i]

    def update(self, t, a, b, p, r_leader, r_follower) -> None:
        self._arm_counts[self._last_arm] += 1
        m_x = self._arm_M[self._last_arm].detach().cpu().numpy()
        self._history_M.append(m_x)
        self._history_r.append(float(r_leader))
        self._train_mlp()
