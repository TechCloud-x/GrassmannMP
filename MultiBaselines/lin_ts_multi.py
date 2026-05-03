
from __future__ import annotations

from baselines.lin_ts import LinearThompsonSampling
from baselines.adapters import LinTS_StackN
from MultiBaselines._wrappers import (
    _NpgMultiMixin, _Stack1MultiMixin, _StackNMultiMixin,
)


class LinTSMultiNpg(_NpgMultiMixin, LinearThompsonSampling):
    name = "Anonymous ICML 2013"


class LinTSMultiStack1(_Stack1MultiMixin, LinearThompsonSampling):
    name = "Anonymous. ICML 2013"


class LinTSMultiStackN(_StackNMultiMixin, LinTS_StackN):
    name = "Anonymous ICML 2013"
