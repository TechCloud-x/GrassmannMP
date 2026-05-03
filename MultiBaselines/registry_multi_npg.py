

from MultiBaselines.of_ucb_multi import OFUCBMultiNpg
from MultiBaselines.neural_ucb_multi import NeuralUCBMultiNpg
from MultiBaselines.salc_multi import SALCMultiNpg
from MultiBaselines.rmsi_multi import RMSIMultiNpg
from MultiBaselines.nobls_multi import NOBLSMultiNpg
from MultiBaselines.gats_multi import GATSMultiNpg
from MultiBaselines.gisa_multi_npg import GISAMultiNpg
from MultiBaselines.neural_ucb_grassmann import NeuralUCBGrassmannNpg

ALL_BASELINES_MULTI_NPG = [

    OFUCBMultiNpg,
    NeuralUCBMultiNpg,
    SALCMultiNpg,

    RMSIMultiNpg,
    NOBLSMultiNpg,
    GATSMultiNpg,
    GISAMultiNpg,
    NeuralUCBGrassmannNpg,
]
