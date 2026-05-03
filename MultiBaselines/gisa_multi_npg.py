
from __future__ import annotations

import numpy as np
import torch

from MultiBaselines.base_multi import MultiFollowerNpgBase
from baselines.neural_ucb_flod import _load_or_train_flow
from ol.oful_proj import gisa_algorithm, lin_reg
from common.variables import (
    INPUT_DIM_A_NPG, INPUT_DIM_B_NPG, OUTPUT_DIM_NPG,
    A_LOWER, A_UPPER, B_LOWER, B_UPPER,
    C_STACKMAN,
)
import numpy as _np

_C_T = lambda t: C_STACKMAN * _np.sqrt(_np.log(t + 1) / (t + 1))


class GISAMultiNpg(MultiFollowerNpgBase):


    name = "GISA"
    citation = (
        "Riemannian Manifold Learning for Stackelberg Games with "
        "Neural Flow Representations, AAAI 2026"
    )
    INPUT_DIM_A = INPUT_DIM_A_NPG
    INPUT_DIM_B = INPUT_DIM_B_NPG
    OUTPUT_DIM = OUTPUT_DIM_NPG
    WEIGHT_PATH = "saved_models/model_npg_nflow_sphere.pth"

    def __init__(self, game, device=None, **kw):
        super().__init__(game, device, a_lower=A_LOWER, a_upper=A_UPPER, **kw)
        self._flow = _load_or_train_flow(
            self.WEIGHT_PATH,
            self.INPUT_DIM_A, self.INPUT_DIM_B, self.OUTPUT_DIM,
            train_a_lo=A_LOWER, train_a_hi=A_UPPER,
            train_b_lo=B_LOWER, train_b_hi=B_UPPER,
            device=self.device,
        ).to(self.device)


        history = self.game.get_history()
        all_m, all_lr, all_fr = [], [], []
        for h in history:
            a_val = float(h['leader_action'])
            a_t = torch.tensor([[a_val]], dtype=torch.float32, device=self.device)
            r_lead = float(h['leader_reward'])
            for rec in h['follower_actions']:
                b_k = float(rec['b'])
                p_k = float(rec['p'])
                b_t = torch.tensor([[b_k, p_k]], dtype=torch.float32, device=self.device)
                m = self._flow.map_to_sphere(a_t, b_t)
                if m.dim() == 1:
                    m = m.unsqueeze(0)
                all_m.append(m)
                all_lr.append(r_lead)
                all_fr.append(float(rec['follower_reward']))

        self._manifold_pts = torch.cat(all_m, dim=0) if all_m else \
            torch.zeros((1, self.OUTPUT_DIM), dtype=torch.float32, device=self.device)
        self._leader_rew = torch.tensor(all_lr, dtype=torch.float32, device=self.device)
        self._follower_rew = torch.tensor(all_fr, dtype=torch.float32, device=self.device)

        self._next_a: float = (A_LOWER + A_UPPER) / 2.0

    def select_action(self, t: int):
        theta_A = lin_reg(self._manifold_pts, self._leader_rew).detach().cpu().numpy()
        theta_B = lin_reg(self._manifold_pts, self._follower_rew).detach().cpu().numpy()
        joint_m, _, _ = gisa_algorithm(t, theta_A, theta_B, _C_T)
        m_t = torch.tensor(joint_m, dtype=torch.float32, device=self.device).unsqueeze(0)
        leader_inv, _ = self._flow.decode(m_t)
        leader_a = float(leader_inv[0].detach().cpu().numpy()[0])
        leader_a = float(np.clip(leader_a, A_LOWER, A_UPPER))
        self._next_a = leader_a

        self._last_m = m_t
        return leader_a

    def update(self, t, a, b_list, p_list, r_leader_total, r_followers_list):
        a_t = torch.tensor([[float(a)]], dtype=torch.float32, device=self.device)
        new_ms = []
        new_lr = []
        new_fr = []
        for k in range(self.K):
            b_t = torch.tensor([[float(b_list[k]), float(p_list[k])]],
                               dtype=torch.float32, device=self.device)
            m_k = self._flow.map_to_sphere(a_t, b_t)
            if m_k.dim() == 1:
                m_k = m_k.unsqueeze(0)
            new_ms.append(m_k)
            new_lr.append(float(r_leader_total))
            new_fr.append(float(r_followers_list[k]))

        self._manifold_pts = torch.cat([self._manifold_pts] + new_ms, dim=0)
        self._leader_rew = torch.cat(
            [self._leader_rew,
             torch.tensor(new_lr, dtype=torch.float32, device=self.device)])
        self._follower_rew = torch.cat(
            [self._follower_rew,
             torch.tensor(new_fr, dtype=torch.float32, device=self.device)])
