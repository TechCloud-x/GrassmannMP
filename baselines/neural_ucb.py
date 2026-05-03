
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
from baselines.base import BaselineLearner

K = 50
C = 0.05
LR = 1e-2
TRAIN_STEPS = 20


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NeuralUCB(BaselineLearner):
    name = "NeuralUCB"
    citation = "Anonymous, 'Neural Contextual Bandits with UCB-based Exploration,' ICML 2020"

    def __init__(self, game, device=None, **kwargs):
        super().__init__(game, device, **kwargs)
        self._arms = self._grid(K, self.a_lower, self.a_upper)
        self._arm_counts = np.zeros(K, dtype=float)
        self._model = _MLP().to(self.device)
        self._opt = torch.optim.Adam(self._model.parameters(), lr=LR)

    def _arm_index(self, a: float) -> int:
        return int(np.argmin(np.abs(self._arms - a)))

    def _train(self, prices: np.ndarray, rewards: np.ndarray) -> None:
        if len(prices) == 0:
            return
        x = torch.tensor(prices, dtype=torch.float32, device=self.device).unsqueeze(1)
        y = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        self._model.train()
        for _ in range(TRAIN_STEPS):
            self._opt.zero_grad()
            loss = nn.functional.mse_loss(self._model(x), y)
            loss.backward()
            self._opt.step()

    def _grad_norm(self, a_val: float) -> float:

        self._model.zero_grad()
        x = torch.tensor([[a_val]], dtype=torch.float32, device=self.device)
        out = self._model(x)
        out.backward()
        total = 0.0
        for p in self._model.parameters():
            if p.grad is not None:
                total += p.grad.data.norm(2).item() ** 2
        return total ** 0.5

    def select_action(self, t: int) -> float:
        self._model.eval()
        arm_tensors = torch.tensor(
            self._arms, dtype=torch.float32, device=self.device
        ).unsqueeze(1)

        with torch.no_grad():
            preds = self._model(arm_tensors).squeeze().cpu().numpy()


        gnorms = np.array([self._grad_norm(float(a)) for a in self._arms])
        confidence = C * gnorms / np.sqrt(np.maximum(self._arm_counts, 1))
        scores = preds + confidence
        return float(self._arms[np.argmax(scores)])

    def update(self, t, a, b, p, r_leader, r_follower) -> None:
        self._arm_counts[self._arm_index(a)] += 1
        prices, rewards = self.history_arrays()
        self._train(prices, rewards)
