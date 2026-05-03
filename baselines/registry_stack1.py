
from baselines.adapters import (
    UCBStack1Baseline,
    OFUCB_Stack1,
    SALC_Stack1,
    LinTS_Stack1,
    NeuralUCB_Stack1,
    RMSI_Stack1,
    NOBLS_Stack1,
    GATS_Stack1,
)
from baselines.gisa_stack1 import GISAStack1
from baselines.grassmann_mp_variant import GrassmannMPVariantStack1

ALL_BASELINES_STACK1 = [
    UCBStack1Baseline,
    GISAStack1,
    OFUCB_Stack1,
    SALC_Stack1,
    LinTS_Stack1,
    NeuralUCB_Stack1,
    RMSI_Stack1,
    NOBLS_Stack1,
    GATS_Stack1,
    GrassmannMPVariantStack1,
]
