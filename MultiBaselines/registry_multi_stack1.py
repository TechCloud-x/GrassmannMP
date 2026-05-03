
from MultiBaselines.of_ucb_multi import OFUCBMultiStack1
from MultiBaselines.neural_ucb_multi import NeuralUCBMultiStack1
from MultiBaselines.salc_multi import SALCMultiStack1
from MultiBaselines.rmsi_multi import RMSIMultiStack1
from MultiBaselines.gisa_multi_stack1 import GISAMultiStack1
from MultiBaselines.neural_ucb_grassmann import NeuralUCBGrassmannStack1

ALL_BASELINES_MULTI_STACK1 = [

    OFUCBMultiStack1,
    NeuralUCBMultiStack1,
    SALCMultiStack1,

    RMSIMultiStack1,

    GISAMultiStack1,
    NeuralUCBGrassmannStack1,
]
