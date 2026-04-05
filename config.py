"""
Configuration for the two-phase humanoid training curriculum.

Phase 1 — learn to WALK   (Humanoid-v5 locomotion, padded obs)
Phase 2 — learn to NAVIGATE (goal-conditioned, fine-tuned from Phase 1)
"""

# Shared PPO hyperparameters

NUM_ENVS = 8
N_STEPS = 2048                       # rollout length per env before each PPO update
BATCH_SIZE = 512
N_EPOCHS = 5
GAE_LAMBDA = 0.95
GAMMA = 0.99
CLIP_RANGE = 0.2
VF_COEF = 0.5
MAX_GRAD_NORM = 0.5
TARGET_KL = 0.03                     # early-stop SGD if KL divergence exceeds this

# Network architecture (same in both phases so weights transfer)

POLICY_NET_ARCH = [256, 256]

# Diagnostics callback

DIAG_CONSOLE_EVERY = 10              # print episode line every N episodes
DIAG_SUMMARY_EVERY = 50              # print rolling summary every N episodes
DIAG_ROLLING_WINDOW = 100            # window size for rolling statistics

# =============================================================================
#  PHASE 1 — Locomotion
# =============================================================================

P1_TOTAL_TIMESTEPS = 50_000_000
P1_LEARNING_RATE = 3e-4               # linearly decayed to 0 over training
P1_ENT_COEF = 0.003

P1_FORWARD_REWARD_WEIGHT = 1.25
P1_HEALTHY_REWARD = 5.0
P1_CTRL_COST_WEIGHT = 0.1
P1_CONTACT_COST_WEIGHT = 5e-7
P1_MAX_EPISODE_STEPS = 1000

P1_LOG_DIR = "./phase1_locomotion_logs"
P1_MODEL_DIR = "./phase1_locomotion_models"

P1_CHECKPOINT_FREQ = 2_000_000        # save a checkpoint every N total timesteps
P1_EVAL_FREQ = 200_000                # run deterministic eval every N timesteps
P1_EVAL_EPISODES = 10

# =============================================================================
#  PHASE 2 – Goal-reaching (fine-tune)
# =============================================================================

P2_TOTAL_TIMESTEPS = 20_000_000
P2_LEARNING_RATE = 1e-4               # lower than Phase 1 for stable fine-tuning
P2_ENT_COEF = 0.005                   # slightly more exploration for new goal space

# Goal environment settings
ENV_TARGET_MIN_DIST = 1.0             # closest a goal can spawn (meters)
ENV_TARGET_MAX_DIST = 3.0             # farthest a goal can spawn (meters)
ENV_TARGET_REACH_THRESHOLD = 0.5      # distance to count as "reached" (meters)
ENV_MAX_EPISODE_STEPS = 2000

# Reward weights
REWARD_HEALTHY = 1.0                  # low so the agent doesn't learn to just stand
REWARD_TARGET = 100.0                 # one-time bonus on reaching the goal
REWARD_PROGRESS_SCALE = 50.0          # dense reward for closing distance each step
REWARD_CTRL_WEIGHT = 0.01             # light action penalty
REWARD_DIST_PENALTY = 0.1             # per-step cost proportional to distance

P2_LOG_DIR = "./phase2_goal_logs"
P2_MODEL_DIR = "./phase2_goal_models"

P2_CHECKPOINT_FREQ = 1_000_000
P2_EVAL_FREQ = 100_000
P2_EVAL_EPISODES = 10
