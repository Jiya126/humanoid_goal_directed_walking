import numpy as np
import gymnasium as gym
from gymnasium import spaces


class HumanoidLocomotionEnv(gym.Wrapper):
    """Humanoid-v5 locomotion with obs padded to match HumanoidGoalEnv.

    Appends 3 zeros to every observation, filling the slots that HumanoidGoalEnv uses for [delta_x, delta_y, distance_to_target].
    This makes the observation (and therefore policy network) identical across both training phases, so Phase 1 weights transfer directly into Phase 2 without any network surgery.

    Reward is the stock Humanoid-v5 reward:
        forward_velocity + healthy_bonus - ctrl_cost - contact_cost
    """

    GOAL_OBS_PAD = 3

    def __init__(
        self,
        render_mode=None,
        forward_reward_weight: float = 1.25,
        healthy_reward: float = 5.0,
        ctrl_cost_weight: float = 0.1,
        contact_cost_weight: float = 5e-7,
        max_episode_steps: int = 1000,
    ):
        base_env = gym.make(
            "Humanoid-v5",
            render_mode=render_mode,
            max_episode_steps=max_episode_steps,
            forward_reward_weight=forward_reward_weight,
            ctrl_cost_weight=ctrl_cost_weight,
            healthy_reward=healthy_reward,
            contact_cost_weight=contact_cost_weight,
            terminate_when_unhealthy=True,
        )
        super().__init__(base_env)

        base_obs = self.env.observation_space
        pad_low = np.array([-np.inf, -np.inf, 0.0])
        pad_high = np.array([np.inf, np.inf, np.inf])
        self.observation_space = spaces.Box(
            low=np.concatenate([base_obs.low, pad_low]),
            high=np.concatenate([base_obs.high, pad_high]),
            dtype=np.float64,
        )

        self._pad = np.zeros(self.GOAL_OBS_PAD)

    def _pad_obs(self, obs: np.ndarray) -> np.ndarray:
        return np.concatenate([obs, self._pad])

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._pad_obs(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._pad_obs(obs), reward, terminated, truncated, info
