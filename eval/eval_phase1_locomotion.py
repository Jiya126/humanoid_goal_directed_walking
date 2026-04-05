"""
Evaluate a Phase-1 locomotion policy with rendering.

    python3 eval/eval_phase1_locomotion.py
"""

import os
import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs import HumanoidLocomotionEnv
import config as cfg


def make_eval_env():
    def _init():
        return HumanoidLocomotionEnv(
            render_mode="human",
            forward_reward_weight=cfg.P1_FORWARD_REWARD_WEIGHT,
            healthy_reward=cfg.P1_HEALTHY_REWARD,
            ctrl_cost_weight=cfg.P1_CTRL_COST_WEIGHT,
            contact_cost_weight=cfg.P1_CONTACT_COST_WEIGHT,
            max_episode_steps=cfg.P1_MAX_EPISODE_STEPS,
        )
    return _init


def evaluate(model_path: str, norm_path: str, num_episodes: int = 20):
    venv = DummyVecEnv([make_eval_env()])

    if os.path.exists(norm_path):
        venv = VecNormalize.load(norm_path, venv)
        venv.training = False
        venv.norm_reward = False
        print(f"Loaded normalization stats from {norm_path}")
    else:
        print("WARNING: no vecnormalize.pkl found — running without normalization")

    model = PPO.load(model_path)

    survived = 0
    total_returns = []
    total_velocities = []

    for ep in range(num_episodes):
        obs = venv.reset()
        print(f"\n--- Episode {ep + 1}/{num_episodes} ---")

        total_reward = 0.0
        steps = 0
        done = False
        ep_fwd = 0.0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, dones, infos = venv.step(action)
            total_reward += float(reward[0])
            steps += 1
            done = dones[0]

            info = infos[0]
            ep_fwd += info.get("reward_forward", info.get("reward_linvel", 0.0))

        is_survived = steps >= cfg.P1_MAX_EPISODE_STEPS
        status = "SURVIVED" if is_survived else "FELL"
        avg_vel = ep_fwd / (steps * cfg.P1_FORWARD_REWARD_WEIGHT) if steps > 0 else 0.0

        if is_survived:
            survived += 1
        total_returns.append(total_reward)
        total_velocities.append(avg_vel)

        print(f"  {status}  |  Steps: {steps:4d}/{cfg.P1_MAX_EPISODE_STEPS}  |  "
              f"Return: {total_reward:+.1f}  |  Avg vel: {avg_vel:+.2f} m/s")

    venv.close()

    avg_ret = sum(total_returns) / len(total_returns)
    avg_vel = sum(total_velocities) / len(total_velocities)
    pct = survived / num_episodes * 100

    print(f"\n{'='*60}")
    print(f"  {num_episodes} episodes  |  Survived {survived}/{num_episodes} ({pct:.0f}%)")
    print(f"  Avg return: {avg_ret:+.1f}  |  Avg velocity: {avg_vel:+.2f} m/s")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Phase-1 locomotion policy")
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()

    best = os.path.join(cfg.P1_MODEL_DIR, "best", "best_model.zip")
    final = os.path.join(cfg.P1_MODEL_DIR, "ppo_locomotion_final.zip")
    norm = os.path.join(cfg.P1_MODEL_DIR, "vecnormalize.pkl")

    if os.path.exists(best):
        path = best
    elif os.path.exists(final):
        path = final
    else:
        print(f"ERROR: No Phase-1 model found. Looked for:\n  {best}\n  {final}\n"
              f"Run train_phase1_locomotion.py first.")
        raise SystemExit(1)

    print(f"Model: {path}")
    evaluate(path, norm, num_episodes=args.episodes)
