
from __future__ import annotations

from baselines.of_ucb import OmniscientFollowerUCB
from baselines.adapters import OFUCB_StackN
from MultiBaselines._wrappers import (
    _NpgMultiMixin, _Stack1MultiMixin, _StackNMultiMixin,
)


class OFUCBMultiNpg(_NpgMultiMixin, OmniscientFollowerUCB):
    name = "Anonymous ICML 2023"


class OFUCBMultiStack1(_Stack1MultiMixin, OmniscientFollowerUCB):
    name = "Anonymous ICML 2023"


class OFUCBMultiStackN(_StackNMultiMixin, OFUCB_StackN):
    name = "Anonymous ICML 2023"
