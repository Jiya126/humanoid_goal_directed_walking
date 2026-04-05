"""
Phase 2 – Learn to NAVIGATE to goals.

Loads the Phase-1 locomotion policy and fine-tunes on the goal-conditioned HumanoidGoalEnv.  
"""

import os
import sys

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.utils import constant_fn

from envs import HumanoidGoalEnv
from callbacks import DiagnosticsCallback
import config as cfg


def make_env(rank: int, render: bool = False):
    def _init():
        env = HumanoidGoalEnv(
            render_mode="human" if render else None,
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
        env = Monitor(env, filename=os.path.join(cfg.P2_LOG_DIR, f"monitor_{rank}.csv"))
        return env

    return _init


def _resolve_phase1_paths():
    """Find best or final Phase-1 model and its VecNormalize stats."""
    best = os.path.join(cfg.P1_MODEL_DIR, "best", "best_model.zip")
    final = os.path.join(cfg.P1_MODEL_DIR, "ppo_locomotion_final.zip")
    norm = os.path.join(cfg.P1_MODEL_DIR, "vecnormalize.pkl")

    model_path = best if os.path.exists(best) else final
    if not os.path.exists(model_path):
        print(f"ERROR: No Phase-1 model found.  Looked for:\n"
              f"  {best}\n  {final}\n"
              f"Run train_phase1_locomotion.py first.")
        sys.exit(1)

    return model_path, norm


if __name__ == "__main__":
    p1_model_path, p1_norm_path = _resolve_phase1_paths()
    print(f"  Phase 1 model : {p1_model_path}")
    print(f"  Phase 1 norm  : {p1_norm_path}")

    os.makedirs(cfg.P2_LOG_DIR, exist_ok=True)
    os.makedirs(cfg.P2_MODEL_DIR, exist_ok=True)

    # parallel training envs
    env = SubprocVecEnv([make_env(i) for i in range(cfg.NUM_ENVS)])

    if os.path.exists(p1_norm_path):
        env = VecNormalize.load(p1_norm_path, env)
        env.obs_rms.mean[-3:] = 0.0
        env.obs_rms.var[-3:] = 1.0

        env.ret_rms = RunningMeanStd(shape=())
        env.training = True
        env.norm_reward = True
        print("  Loaded Phase-1 obs normalization (reset goal dims + reward stats)")
    else:
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)
        print("  WARNING: No Phase-1 vecnormalize.pkl — starting fresh")

    # eval env
    eval_env = SubprocVecEnv([make_env(0)])
    eval_env = VecNormalize(
        eval_env, norm_obs=True, norm_reward=False,
        clip_obs=10.0, training=False,
    )

    # callbacks
    checkpoint_cb = CheckpointCallback(
        save_freq=cfg.P2_CHECKPOINT_FREQ // cfg.NUM_ENVS,
        save_path=cfg.P2_MODEL_DIR,
        name_prefix="ppo_goal",
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(cfg.P2_MODEL_DIR, "best"),
        log_path=cfg.P2_LOG_DIR,
        eval_freq=cfg.P2_EVAL_FREQ // cfg.NUM_ENVS,
        n_eval_episodes=cfg.P2_EVAL_EPISODES,
        deterministic=True,
    )

    diag_cb = DiagnosticsCallback(
        log_dir=cfg.P2_LOG_DIR,
        max_episode_steps=cfg.ENV_MAX_EPISODE_STEPS,
        console_every=cfg.DIAG_CONSOLE_EVERY,
        summary_every=cfg.DIAG_SUMMARY_EVERY,
        rolling_window=cfg.DIAG_ROLLING_WINDOW,
    )

    # Load Phase-1 policy into Phase-2 env
    model = PPO.load(
        p1_model_path,
        env=env,
        tensorboard_log=cfg.P2_LOG_DIR,
    )

    # Override hyperparameters for fine-tuning
    # learning_rate and clip_range must be callables (schedule functions)
    model.learning_rate = constant_fn(cfg.P2_LEARNING_RATE)
    model.ent_coef = cfg.P2_ENT_COEF
    model.n_steps = cfg.N_STEPS
    model.batch_size = cfg.BATCH_SIZE
    model.n_epochs = cfg.N_EPOCHS
    model.gamma = cfg.GAMMA
    model.gae_lambda = cfg.GAE_LAMBDA
    model.clip_range = constant_fn(cfg.CLIP_RANGE)
    model.vf_coef = cfg.VF_COEF
    model.max_grad_norm = cfg.MAX_GRAD_NORM
    model.target_kl = cfg.TARGET_KL

    print(f"\n  Fine-tuning with lr={cfg.P2_LEARNING_RATE}, "
          f"ent_coef={cfg.P2_ENT_COEF}, "
          f"timesteps={cfg.P2_TOTAL_TIMESTEPS:,}")

    model.learn(
        total_timesteps=cfg.P2_TOTAL_TIMESTEPS,
        callback=[checkpoint_cb, eval_cb, diag_cb],
        reset_num_timesteps=True,
    )

    # save final model + normalization stats
    model.save(os.path.join(cfg.P2_MODEL_DIR, "ppo_goal_final"))
    env.save(os.path.join(cfg.P2_MODEL_DIR, "vecnormalize.pkl"))
    env.close()
    eval_env.close()

    print(f"\n  Phase 2 model saved to {cfg.P2_MODEL_DIR}/")
    print(f"  Evaluate: python eval_humanoid_ppo.py")
