"""
Evaluate a Phase-2 goal-reaching policy with rendering.

    python3 eval/eval_humanoid_ppo.py
"""

import os

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs import HumanoidGoalEnv
import config as cfg


def make_eval_env():
    def _init():
        return HumanoidGoalEnv(
            render_mode="human",
            min_target_dist=cfg.ENV_TARGET_MIN_DIST,
            max_target_dist=cfg.ENV_TARGET_MAX_DIST,
            target_reach_threshold=cfg.ENV_TARGET_REACH_THRESHOLD,
            healthy_reward=cfg.REWARD_HEALTHY,
            target_reward=cfg.REWARD_TARGET,
            ctrl_cost_weight=cfg.REWARD_CTRL_WEIGHT,
            progress_scale=cfg.REWARD_PROGRESS_SCALE,
            dist_penalty_weight=cfg.REWARD_DIST_PENALTY,
            max_episode_steps=cfg.ENV_MAX_EPISODE_STEPS,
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

    for ep in range(num_episodes):
        obs = venv.reset()
        print(f"\n--- Episode {ep + 1} ---")

        total_reward = 0.0
        steps = 0
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, dones, infos = venv.step(action)
            total_reward += float(reward[0])
            steps += 1
            done = dones[0]

        info = infos[0]
        reached = info.get("target_reached", False)
        status = "REACHED" if reached else ("FELL" if steps < cfg.ENV_MAX_EPISODE_STEPS else "TIMEOUT")
        dist = info.get("distance_to_target", -1)
        target = info.get("target_pos", [0, 0])
        print(f"  Target : ({target[0]:+.2f}, {target[1]:+.2f})")
        print(f"  Result : {status}  |  Steps: {steps}  |  "
              f"Reward: {total_reward:.1f}  |  Final dist: {dist:.2f} m")

    venv.close()


if __name__ == "__main__":
    p2_best = os.path.join(cfg.P2_MODEL_DIR, "best", "best_model.zip")
    p2_final = os.path.join(cfg.P2_MODEL_DIR, "ppo_goal_final.zip")
    p2_norm = os.path.join(cfg.P2_MODEL_DIR, "vecnormalize.pkl")

    if os.path.exists(p2_best):
        path, norm = p2_best, p2_norm
    elif os.path.exists(p2_final):
        path, norm = p2_final, p2_norm

    print(f"Model: {path}")
    evaluate(path, norm)
