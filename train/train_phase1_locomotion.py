"""
Phase 1 – Learn to WALK.

Trains the humanoid on forward locomotion.
"""

import os

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import get_linear_fn

from envs import HumanoidLocomotionEnv
from callbacks import LocomotionDiagnosticsCallback
import config as cfg


def make_env(rank: int, render: bool = False):
    def _init():
        env = HumanoidLocomotionEnv(
            render_mode="human" if render else None,
            forward_reward_weight=cfg.P1_FORWARD_REWARD_WEIGHT,
            healthy_reward=cfg.P1_HEALTHY_REWARD,
            ctrl_cost_weight=cfg.P1_CTRL_COST_WEIGHT,
            contact_cost_weight=cfg.P1_CONTACT_COST_WEIGHT,
            max_episode_steps=cfg.P1_MAX_EPISODE_STEPS,
        )
        env = Monitor(env, filename=os.path.join(cfg.P1_LOG_DIR, f"monitor_{rank}.csv"))
        return env

    return _init


if __name__ == "__main__":
    os.makedirs(cfg.P1_LOG_DIR, exist_ok=True)
    os.makedirs(cfg.P1_MODEL_DIR, exist_ok=True)

    # parallel training envs
    env = SubprocVecEnv([make_env(i) for i in range(cfg.NUM_ENVS)])
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    # eval env
    eval_env = SubprocVecEnv([make_env(0)])
    eval_env = VecNormalize(
        eval_env, norm_obs=True, norm_reward=False,
        clip_obs=10.0, training=False,
    )

    # callbacks
    checkpoint_cb = CheckpointCallback(
        save_freq=cfg.P1_CHECKPOINT_FREQ // cfg.NUM_ENVS,
        save_path=cfg.P1_MODEL_DIR,
        name_prefix="ppo_locomotion",
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(cfg.P1_MODEL_DIR, "best"),
        log_path=cfg.P1_LOG_DIR,
        eval_freq=cfg.P1_EVAL_FREQ // cfg.NUM_ENVS,
        n_eval_episodes=cfg.P1_EVAL_EPISODES,
        deterministic=True,
    )

    diag_cb = LocomotionDiagnosticsCallback(
        log_dir=cfg.P1_LOG_DIR,
        max_episode_steps=cfg.P1_MAX_EPISODE_STEPS,
        console_every=cfg.DIAG_CONSOLE_EVERY,
        summary_every=cfg.DIAG_SUMMARY_EVERY,
        rolling_window=cfg.DIAG_ROLLING_WINDOW,
    )

    # PPO agent
    lr_schedule = get_linear_fn(cfg.P1_LEARNING_RATE, 0.0, 1.0)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        n_steps=cfg.N_STEPS,
        batch_size=cfg.BATCH_SIZE,
        gae_lambda=cfg.GAE_LAMBDA,
        gamma=cfg.GAMMA,
        n_epochs=cfg.N_EPOCHS,
        ent_coef=cfg.P1_ENT_COEF,
        vf_coef=cfg.VF_COEF,
        max_grad_norm=cfg.MAX_GRAD_NORM,
        learning_rate=lr_schedule,
        clip_range=cfg.CLIP_RANGE,
        target_kl=cfg.TARGET_KL,
        policy_kwargs=dict(
            net_arch=cfg.POLICY_NET_ARCH,
            log_std_init=-0.5,
        ),
        tensorboard_log=cfg.P1_LOG_DIR,
    )

    model.learn(
        total_timesteps=cfg.P1_TOTAL_TIMESTEPS,
        callback=[checkpoint_cb, eval_cb, diag_cb],
    )

    # save final model + normalization stats
    model.save(os.path.join(cfg.P1_MODEL_DIR, "ppo_locomotion_final"))
    env.save(os.path.join(cfg.P1_MODEL_DIR, "vecnormalize.pkl"))
    env.close()
    eval_env.close()

    print(f"\n  Phase 1 model saved to {cfg.P1_MODEL_DIR}/")
    print(f"  Next: python3 train/train_phase2_goal.py \n")
