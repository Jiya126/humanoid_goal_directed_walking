import os
import tempfile
import mujoco
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import xml.etree.ElementTree as ET


class HumanoidGoalEnv(gym.Wrapper):
    """Goal-conditioned wrapper around Humanoid-v5.

    At every reset a random target (x, y) is sampled within a configurable distance band.  
    The agent is rewarded for making progress toward the target, staying upright, using small actions, and receives a large bonus on arrival.  
    A per-step distance penalty prevents the agent from learning to stand still.

    Two visual markers are injected into the MuJoCo scene:
      - A red sphere at head-height above the target
      - A green ground disc whose radius matches the reach threshold

    Observation  = base Humanoid obs  +  [Δx, Δy, distance_to_target]
    Termination  = humanoid falls  OR  target reached
    Truncation   = max_episode_steps exceeded  (handled by TimeLimit)
    """

    _MARKER_HEIGHT = 1.0   # z of the floating sphere
    _ZONE_HEIGHT = 0.02    # z of the ground disc

    def __init__(
        self,
        render_mode=None,
        min_target_dist: float = 1.0,
        max_target_dist: float = 3.0,
        target_reach_threshold: float = 0.5,
        healthy_reward: float = 1.0,
        target_reward: float = 100.0,
        ctrl_cost_weight: float = 0.01,
        progress_scale: float = 100.0,
        dist_penalty_weight: float = 1.0,
        max_episode_steps: int = 2000,
    ):
        xml_path = self._build_xml(target_reach_threshold)

        base_env = gym.make(
            "Humanoid-v5",
            xml_file=xml_path,
            render_mode=render_mode,
            max_episode_steps=max_episode_steps,
            forward_reward_weight=0.0,
            ctrl_cost_weight=0.0,
            healthy_reward=0.0,
            contact_cost_weight=0.0,
            terminate_when_unhealthy=True,
        )
        super().__init__(base_env)

        self.min_target_dist = min_target_dist
        self.max_target_dist = max_target_dist
        self.target_reach_threshold = target_reach_threshold
        self._healthy_reward = healthy_reward
        self._target_reward = target_reward
        self._ctrl_cost_weight = ctrl_cost_weight
        self._progress_scale = progress_scale
        self._dist_penalty_weight = dist_penalty_weight

        self._target_pos = np.zeros(2)
        self._prev_dist = 0.0

        model = self.unwrapped.model
        self._marker_site_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, "target_marker"
        )
        self._zone_site_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, "target_zone"
        )

        base_obs = self.env.observation_space
        goal_low = np.array([-np.inf, -np.inf, 0.0])
        goal_high = np.array([np.inf, np.inf, np.inf])
        self.observation_space = spaces.Box(
            low=np.concatenate([base_obs.low, goal_low]),
            high=np.concatenate([base_obs.high, goal_high]),
            dtype=np.float64,
        )

    # XML construction

    @staticmethod
    def _build_xml(reach_radius: float) -> str:
        """Copy the stock humanoid XML and inject visual target markers."""
        import gymnasium.envs.mujoco as _mj_mod

        base_xml = os.path.join(
            os.path.dirname(_mj_mod.__file__), "assets", "humanoid.xml"
        )
        tree = ET.parse(base_xml)
        worldbody = tree.getroot().find("worldbody")

        ET.SubElement(worldbody, "site", {
            "name": "target_marker",
            "type": "sphere",
            "size": "0.2",
            "pos": "0 0 1.0",
            "rgba": "1 0.2 0.2 0.8",
        })
        ET.SubElement(worldbody, "site", {
            "name": "target_zone",
            "type": "cylinder",
            "size": f"{reach_radius} 0.02",
            "pos": "0 0 0.02",
            "rgba": "0.2 0.9 0.2 0.4",
        })

        fd, path = tempfile.mkstemp(suffix=".xml")
        tree.write(path, xml_declaration=True)
        os.close(fd)
        return path

    # helpers

    def _humanoid_xy(self) -> np.ndarray:
        return self.unwrapped.data.qpos[:2].copy()

    def _sample_target(self) -> None:
        angle = self.np_random.uniform(0, 2 * np.pi)
        dist = self.np_random.uniform(self.min_target_dist, self.max_target_dist)
        self._target_pos = np.array([dist * np.cos(angle), dist * np.sin(angle)])

    def _move_target_visuals(self) -> None:
        """Teleport the visual markers to the current target position."""
        model = self.unwrapped.model
        data = self.unwrapped.data
        x, y = self._target_pos
        model.site_pos[self._marker_site_id] = [x, y, self._MARKER_HEIGHT]
        model.site_pos[self._zone_site_id] = [x, y, self._ZONE_HEIGHT]
        mujoco.mj_forward(model, data)

    def _dist_to_target(self) -> float:
        return float(np.linalg.norm(self._target_pos - self._humanoid_xy()))

    def _augment_obs(self, obs: np.ndarray) -> np.ndarray:
        delta = self._target_pos - self._humanoid_xy()
        dist = np.linalg.norm(delta)
        return np.concatenate([obs, delta, [dist]])

    # gym API

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._sample_target()
        self._move_target_visuals()
        self._prev_dist = self._dist_to_target()

        obs = self._augment_obs(obs)
        info["target_pos"] = self._target_pos.copy()
        info["distance_to_target"] = self._prev_dist
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)

        curr_dist = self._dist_to_target()

        # Dense reward: positive when the agent closes the gap to the target.
        progress = self._prev_dist - curr_dist

        # Small per-step bonus for staying upright (0 on fall).
        healthy = self._healthy_reward if not terminated else 0.0

        ctrl_cost = self._ctrl_cost_weight * np.sum(np.square(action))

        # Persistent pressure toward the goal
        dist_penalty = self._dist_penalty_weight * curr_dist

        # Large one-time bonus on arrival; terminates the episode.
        target_reached = curr_dist < self.target_reach_threshold
        target_bonus = self._target_reward if target_reached else 0.0

        reward = (
            self._progress_scale * progress
            + healthy
            - ctrl_cost
            - dist_penalty
            + target_bonus
        )

        if target_reached:
            terminated = True

        self._prev_dist = curr_dist
        obs = self._augment_obs(obs)

        info.update(
            target_pos=self._target_pos.copy(),
            distance_to_target=curr_dist,
            target_reached=target_reached,
            reward_progress=self._progress_scale * progress,
            reward_healthy=healthy,
            reward_ctrl=-ctrl_cost,
            reward_dist=-dist_penalty,
            reward_target=target_bonus,
        )
        return obs, reward, terminated, truncated, info
