
from __future__ import annotations

from baselines.rmsi import RegretMinimizationSideInfo
from baselines.adapters import RMSI_StackN
from MultiBaselines._wrappers import (
    _NpgMultiMixin, _Stack1MultiMixin, _StackNMultiMixin,
)


class RMSIMultiNpg(_NpgMultiMixin, RegretMinimizationSideInfo):
    name = "Anonymous NeurIPS 2024"


class RMSIMultiStack1(_Stack1MultiMixin, RegretMinimizationSideInfo):
    name = "Anonymous NeurIPS 2024"


class RMSIMultiStackN(_StackNMultiMixin, RMSI_StackN):
    name = "Anonymous NeurIPS 2024"
