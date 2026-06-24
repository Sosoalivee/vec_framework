# config.py — Single source of truth for ALL methods
# ─────────────────────────────────────────────────────────────────────────────

# Network
N_VEHICLES   = 30
N_RSU        = 4
EPISODES     = 100
T_STEPS      = 100
SEED         = 42

# Task sweep (x-axis for Graphs 2,3,4)
TASK_COUNTS  = [250, 500, 750, 1000]

# Learning rates (Graph 1)
LEARNING_RATES = [0.001, 0.005, 0.01, 0.05]
LR_DEFAULT     = 0.01

# Physical Channel & Power Constants
BW           = 10e6      # Hz (Bandwidth)
SIGMA2       = 1e-13     # W  noise
GAMMA_MIN    = 1.0       # min SINR
P_MAX        = 0.5       # W  max tx power
P_LOC_VEH    = 2.0       # W  local compute power
P_MEC_RSU    = 50.0      # W  MEC server power
F_MIN_VEH    = 0.5e9     # cycles/s
RHO_BASE     = 0.02      # $/MB base price
DELTA_POA    = 1.5       # PoA threshold

# Objective weights  (C6: W1+W2=1)
W1 = 0.5
W2 = 0.5

# NGTO game-theory params
NGTO_RHO     = 0.3       # pricing factor ρ
NGTO_IOTA    = 0.5       # task arrival rate ι
NGTO_MAXITER = 50        # max best-response iterations

# ─────────────────────────────────────────────────────────────────────────────
# 🔥 FIXED/ADDED MISSING CONSTANTS (Required by Baselines & Scenarios)
# ─────────────────────────────────────────────────────────────────────────────
EVAL_SEEDS   = [7, 21, 84, 123, 2026]  # The 5 environment seeds mapping results1/
ALGORITHMS   = ['MADDPG', 'MAD4PG-RIS', 'NGTO', 'Random', 'FCFS']

# Required by scenario.py / compute_cost() to catch local fallback penalties
# (If your baselines fallback to local processing, they need these weights)
# cost = W1*T + W2*E
# Already covered by global W1 and W2 above.

# Paths
DATASET_PATH   = 'dataset/scenario_seed42.json'
ML_RESULTS     = 'results/ml_results.json'
RESULTS_DIR    = 'results1'             # Updated to 'results1' to match your real tree directory!
MODELS_DIR     = 'models'