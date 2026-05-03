
from __future__ import annotations

from baselines.salc import StrategyAwareLinearClassifier
from baselines.adapters import SALC_StackN
from MultiBaselines._wrappers import (
    _NpgMultiMixin, _Stack1MultiMixin, _StackNMultiMixin,
)


class SALCMultiNpg(_NpgMultiMixin, StrategyAwareLinearClassifier):
    name = "Grinder"


class SALCMultiStack1(_Stack1MultiMixin, StrategyAwareLinearClassifier):
    name = "Grinder"


class SALCMultiStackN(_StackNMultiMixin, SALC_StackN):
    name = "Grinder"
