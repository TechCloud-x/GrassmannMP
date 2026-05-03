
from __future__ import annotations

from baselines.gats import GeometryAwareThompsonSampling
from baselines.adapters import GATS_StackN
from MultiBaselines._wrappers import (
    _NpgMultiMixin, _Stack1MultiMixin, _StackNMultiMixin,
)


class GATSMultiNpg(_NpgMultiMixin, GeometryAwareThompsonSampling):
    name = "Anonymous. ICLR 2025"


class GATSMultiStack1(_Stack1MultiMixin, GeometryAwareThompsonSampling):
    name = "Anonymous. ICLR 2025"


class GATSMultiStackN(_StackNMultiMixin, GATS_StackN):
    name = "Anonymous. ICLR 2025"
