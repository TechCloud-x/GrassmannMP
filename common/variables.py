import torch
import numpy as np
import pickle


SEED = 31

STACK_EMB_HIDDEN_DIM_1 = 1024
COMMON_DIM = 8


FLOW_LENGTH = 6



INPUT_DIM_A = 5
INPUT_DIM_B = 5
OUTPUT_DIM = 10


INPUT_DIM_A_R1 = 1
INPUT_DIM_B_R1 = 1
OUTPUT_DIM_R1 = 3


INPUT_DIM_A_NPG = 1
INPUT_DIM_B_NPG = 2
OUTPUT_DIM_NPG = 3
ORTHOG_VECTOR = torch.tensor(np.ones(OUTPUT_DIM), dtype=torch.float32) 
assert OUTPUT_DIM == ORTHOG_VECTOR.shape[0]
PROJ_STYLE = 'convex_boundary_norm'

AMB_LOWER_BOUND_A = -1.0
AMB_UPPER_BOUND_A = 1.0
AMB_LOWER_BOUND_B = -1.0
AMB_UPPER_BOUND_B = 1.0


OUTPUT_MASK=None

NUM_SAMPLES=int(2e4)


NUM_EPOCHS = 800
BATCH_SIZE = 2048

AUTOENCODER_BALANCE = [1.0, 1.0]
NFLOW_LOSS_DICT = {
    'nll_loss': 0.5,
    'lipschitz_loss': 1.5,
    'perturb_loss': 0.5,
    'geodesic_repulsion_loss': 1.0,
    'isoline_loss': 1.0,
    'inv_loss': 1.0,
}

SIGMA_REPULSION = 0.08
NF_LEARN_RATE = 5e-4
LAMBDA_LIPSCHITZ = 0.5

EARLY_STOPPING_PATIENCE = 100
EARLY_STOPPING_MIN_DELTA = 1.0e-4



BURN_IN_T = 20
BANDIT_T = 200

C_STACKMAN = 1.0
C_T = lambda t: C_STACKMAN*np.sqrt(np.log(t+1) / (t+1))


KAPPA_LIU_RONG = 8.0

GAMMA_0 = 1.0
GAMMA_1 = -1.0
SIGMA_DEMAND_NPG = 0.3

A_LOWER = 0.0
A_UPPER = 1.0
B_LOWER = 0.0
B_UPPER = 1.0
P_LOWER = A_LOWER
P_UPPER = np.inf

A_UPPER_RAND = 1.0
B_UPPER_RAND = 1.0

# Stack1 game
A_UPPER_STACK1 = 1
B_UPPER_STACK1 = 1
STDEV_R1 = 6.0

THETA_1_S1 = 4.0
THETA_2_S1 = 1.0
ALPHA_1_S1 = 1.0
ALPHA_1_S1 = 2.0
LAMBDA_S1 = 0.9


THETA_A = np.array([-0.59865848, -0.95071431, 0.15601864, -0.73199394, 0.37454012])
THETA_B = np.array([-0.86617615, 0.70807258, -0.15599452, 0.60111501, -0.05808361])

STDEV_RN = 25
A_UPPER_STACK_N = 1
B_UPPER_STACK_N = 1

C_A = 5.0
C_B = 5.0


UCB_EXPLORE = 1e-2
UCB_DISCRETIZATION = 200

UCB_DISCRETIZATION_N = 1000


MC_DISPLAY = 5000
MC_NPG = 1000

def is_pickleable(obj):
    try:
        pickle.dumps(obj)
    except (pickle.PicklingError, TypeError):
        return False
    return True