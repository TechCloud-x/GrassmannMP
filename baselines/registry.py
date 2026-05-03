
from baselines.of_ucb import OmniscientFollowerUCB
from baselines.salc import StrategyAwareLinearClassifier
from baselines.lin_ts import LinearThompsonSampling
from baselines.neural_ucb import NeuralUCB
from baselines.rmsi import RegretMinimizationSideInfo
from baselines.nobls import NearlyOptimalBanditStackelberg
from baselines.gats import GeometryAwareThompsonSampling
from baselines.gisa_npg import GISANpg
from baselines.grassmann_mp_variant import GrassmannMPVariantNpg

ALL_BASELINES = [
    GISANpg,
    OmniscientFollowerUCB,
    StrategyAwareLinearClassifier,
    LinearThompsonSampling,
    NeuralUCB,
    RegretMinimizationSideInfo,
    NearlyOptimalBanditStackelberg,
    GeometryAwareThompsonSampling,
    GrassmannMPVariantNpg,
]
