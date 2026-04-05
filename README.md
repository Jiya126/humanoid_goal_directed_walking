# Humanoid Goal-Directed Walking

Teaching a simulated humanoid to walk to target locations using reinforcement learning.


<p align="center">
  <video src="eval.mp4" width="600" controls>
    Your browser does not support the video tag.
  </video>
</p>


Built with [MuJoCo](https://mujoco.readthedocs.io/) (Humanoid-v5), [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) (PPO), and [Gymnasium](https://gymnasium.farama.org/).

---

## What This Project Does

A two-phase curriculum trains a 17-joint humanoid to navigate to random goal positions:

1. **Phase 1 — Learn to walk.** The humanoid trains on forward locomotion until it can stay upright and move consistently.
2. **Phase 2 — Learn to navigate.** The Phase 1 policy is fine-tuned on a goal-conditioned environment where a target (x, y) is sampled at each episode. The agent must walk *toward* it.

The observation space is kept identical across both phases (Phase 1 pads 3 zeros where Phase 2 puts goal info), so weights transfer directly — no network surgery required.

---

## Project Structure

```
.
├── config.py                          # All hyperparameters in one place
├── callbacks.py                       # Training diagnostics (console + log + jsonl)
│
├── envs/
│   ├── humanoid_locomotion_env.py     # Phase 1: Humanoid-v5 with padded obs
│   └── humanoid_goal_env.py           # Phase 2: goal-conditioned wrapper
│
├── train/
│   ├── train_phase1_locomotion.py     # Train forward walking
│   └── train_phase2_goal.py           # Fine-tune on goal reaching
│
├── eval/
│   ├── eval_phase1_locomotion.py      # Render Phase 1 policy
│   └── eval_humanoid_ppo.py           # Render Phase 2 policy
│
└── requirements.txt
```

Training artifacts (models, logs, TensorBoard events) are saved to `phase1_locomotion_models/`, `phase1_locomotion_logs/`, `phase2_goal_models/`, `phase2_goal_logs/`

---

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/humanoid_goal_directed_walking.git
cd humanoid_goal_directed_walking

# 2. Create a virtual environment
python3 -m venv venv
source venv/bin/activate    # Linux/macOS
# venv\Scripts\activate     # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Training

### Phase 1 — Locomotion (learn to walk)

```bash
python3 train/train_phase1_locomotion.py
```

This trains PPO on Humanoid-v5 for 50M timesteps (configurable in `config.py`). The agent learns to stay upright and walk forward. Outputs:

- `phase1_locomotion_models/` — checkpoints + `vecnormalize.pkl`
- `phase1_locomotion_logs/` — TensorBoard events, `diagnostics.log`, `episodes.jsonl`

### Phase 2 — Goal Reaching (learn to navigate)

```bash
python3 train/train_phase2_goal.py
```

Loads the best Phase 1 model, transfers weights into the goal-conditioned environment, and fine-tunes for 20M timesteps. Outputs go to `phase2_goal_models/` and `phase2_goal_logs/`.

Phase 2 automatically:
- Loads Phase 1 observation normalization stats
- Resets the goal-observation dimensions (which were zero-padded in Phase 1)
- Resets reward normalization (different reward structure)
- Uses a lower learning rate for stable fine-tuning

---

## Evaluation

```bash
# Watch the Phase 1 locomotion policy
python3 eval/eval_phase1_locomotion.py --episodes 10

# Watch the Phase 2 goal-reaching policy
python3 eval/eval_humanoid_ppo.py
```

## Iterations

**Environment:** Ubuntu 22.04 / Python 3.10.12 / NVIDIA RTX 3070 Laptop (8 GB) / CUDA 12.8

How the current approach came to be:

### Iteration 1 — Single-phase goal training (didn't work)

Tried training goal-directed walking end-to-end on the base Humanoid-v5 environment. The agent had to learn three things simultaneously: balance, walk, and navigate to a target.

It couldn't. The humanoid kept falling over within the first few hundred steps. Increasing `total_timesteps`, adjusting `learning_rate`, `n_steps`, `batch_size`, and `entropy_coef` didn't help. The agent simply couldn't discover walking behavior while also being penalized for not reaching a goal it had no idea how to walk toward.

**Takeaway:** Too many objectives at once. The agent needs to learn *how* to walk before it can learn *where* to walk.

### Iteration 2 — Reward redesign (still single-phase)

Stayed with the single-phase setup but tried different reward formulations — heavier progress rewards, larger target bonuses, different penalty scales. Some configurations led to `VecNormalize` reward statistics exploding because the raw reward magnitude grew too large (e.g., a high `progress_scale` combined with a large `target_reward` pushed per-step returns to extreme values, and the running mean/variance couldn't keep up).

Even when the normalization stayed stable, the fundamental problem remained: the agent would learn to flail in the general direction of the target without ever developing a stable gait.

**Takeaway:** No reward function can teach walking if the agent falls before collecting any meaningful reward signal. The curriculum matters more than the reward shape.

### Iteration 3 — Two-phase curriculum (current approach)

Split the problem in two. Phase 1 trains pure forward locomotion using the [standard Humanoid-v5 reward weights](https://gymnasium.farama.org/environments/mujoco/humanoid/) (`forward_reward_weight=1.25`, `healthy_reward=5.0`, etc.) — these are defaults from the Gymnasium benchmarks. The agent learned to walk reliably within ~50M steps.

Phase 2 loaded the Phase 1 weights and fine-tuned on the goal environment. Initial issues included:
- **Observation normalization mismatch** — the last 3 obs dims (goal info) were always zero in Phase 1, so their variance was near-zero. Feeding real goal values through this caused normalized observations to spike. Fixed by resetting those dims to neutral stats (mean=0, var=1).
- **Reward scale clash** — Phase 2 has a completely different reward structure. Keeping Phase 1's reward normalization stats made early returns look artificially small. Fixed by resetting `ret_rms` to fresh running stats.
- **Healthy reward too high** — initially kept `healthy_reward=5.0` from Phase 1. The agent learned to just stand still — survival alone was worth more than the risk of walking. Dropped it to 1.0.

After addressing these, Phase 2 converged and the agent walks to random targets.

---

## Reward Design

The reward function went through multiple iterations (see above) before landing on the current design. The key challenge: the humanoid must walk *toward a goal* without forgetting how to walk at all.

### Phase 1 Reward (Locomotion)

Phase 1 uses the stock Humanoid-v5 reward. The agent simply learns to walk forward:

| Component | Formula | Weight | Purpose |
|---|---|---|---|
| Forward velocity | `x_velocity` | 1.25 | Walk forward |
| Healthy bonus | constant per step | 5.0 | Stay upright |
| Control penalty | `-sum(action^2)` | 0.1 | Use small actions |
| Contact penalty | `-sum(contact_forces^2)` | 5e-7 | Avoid harsh ground contact |

### Phase 2 Reward (Goal Reaching)

Phase 2 replaces the forward velocity reward with goal-directed terms. The full reward at each timestep is:

```
reward = progress_scale * progress
       + healthy_bonus
       - ctrl_cost_weight * sum(action^2)
       - dist_penalty_weight * distance_to_target
       + target_bonus  (if reached)
```

| Component | Formula | Weight | Purpose |
|---|---|---|---|
| **Progress** | `prev_dist - curr_dist` | 50.0 | Reward every step that moves closer to the target. This is the main learning signal. |
| **Healthy bonus** | constant per step (0 if fallen) | 1.0 | Keep upright, but lower than Phase 1 so it doesn't dominate and encourage standing still. |
| **Control penalty** | `-sum(action^2)` | 0.01 | Penalize large actions. Lower than Phase 1 because we want the agent to focus on reaching the goal. |
| **Distance penalty** | `-distance_to_target` | 0.1 | Constant pressure toward the goal. Prevents the agent from learning to just stay alive. |
| **Target bonus** | one-time on arrival | 100.0 | Large sparse reward when within 0.5m of the goal. Terminates the episode. |

### Why this balance works

- **Progress** is the dense signal that teaches *direction*. It fires every step.
- **Healthy bonus** is low (1.0 vs 5.0 in Phase 1) — a high survival reward taught the agent to stand still instead of walking.
- **Distance penalty** creates urgency. Without it, the agent has no reason to move quickly.
- **Target bonus** is large but sparse. The dense progress reward bridges the gap, making this reachable.
- **Control penalty** is small. Heavy control penalties caused the agent to learn a low-energy shuffle instead of a proper gait.

### Observation Space

Both phases share the same observation:

```
[base_humanoid_obs (376 dims), delta_x, delta_y, distance_to_target]
```

In Phase 1, the last 3 dims are zeros. In Phase 2, they carry actual goal information. This means the Phase 1 policy can be loaded directly into Phase 2 — the network architecture is identical.

---

## Configuration

All hyperparameters live in `config.py`. Key values:

| Parameter | Phase 1 | Phase 2 | Notes |
|---|---|---|---|
| Total timesteps | 50M | 20M | Phase 2 needs fewer since it starts from a good policy |
| Learning rate | 3e-4 (linear decay) | 1e-4 (constant) | Lower LR for stable fine-tuning |
| Entropy coeff | 0.003 | 0.005 | Slightly more exploration in Phase 2 for new goal space |
| Network | [256, 256] | [256, 256] | Same architecture for weight transfer |
| Parallel envs | 8 | 8 | — |
| Target distance | — | 1.0–3.0m | Random goal placement radius |
| Reach threshold | — | 0.5m | How close counts as "reached" |

---