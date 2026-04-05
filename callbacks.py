import json
import logging
import os
import time
from collections import deque

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


# ═══════════════════════════════════════════════════════════════════════════════
#  Phase 1 – Locomotion diagnostics
# ═══════════════════════════════════════════════════════════════════════════════


class LocomotionDiagnosticsCallback(BaseCallback):
    """Per-episode diagnostics for vanilla locomotion training (Phase 1).

    Tracks: episode outcome (SURVIVED / FELL), forward velocity,
    reward breakdown, training progress, FPS, and ETA.
    """

    _COMPONENT_KEYS = ("forward", "survive", "ctrl", "contact")

    def __init__(
        self,
        log_dir: str,
        max_episode_steps: int,
        console_every: int = 10,
        summary_every: int = 50,
        rolling_window: int = 100,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.log_dir = log_dir
        self.max_episode_steps = max_episode_steps
        self.console_every = console_every
        self.summary_every = summary_every

        self.episode_count = 0
        self._start_time = None
        self._file_logger = None
        self._jsonl_fh = None
        self._ep_components = None
        self._ep_vel_sum = None

        self._returns = deque(maxlen=rolling_window)
        self._lengths = deque(maxlen=rolling_window)
        self._velocities = deque(maxlen=rolling_window)
        self._outcomes = deque(maxlen=rolling_window)
        self._r_fwd = deque(maxlen=rolling_window)
        self._r_srv = deque(maxlen=rolling_window)
        self._r_ctrl = deque(maxlen=rolling_window)
        self._r_contact = deque(maxlen=rolling_window)

    def _on_training_start(self) -> None:
        self._start_time = time.time()
        n_envs = self.training_env.num_envs
        self._ep_components = [
            {k: 0.0 for k in self._COMPONENT_KEYS} for _ in range(n_envs)
        ]
        self._ep_vel_sum = [0.0] * n_envs

        self._file_logger = logging.getLogger("locomotion_diag")
        self._file_logger.setLevel(logging.DEBUG)
        self._file_logger.handlers.clear()
        self._file_logger.propagate = False
        fh = logging.FileHandler(
            os.path.join(self.log_dir, "diagnostics.log"), mode="a"
        )
        fh.setFormatter(
            logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        )
        self._file_logger.addHandler(fh)

        self._jsonl_fh = open(
            os.path.join(self.log_dir, "episodes.jsonl"), "a"
        )

        total = self.locals.get("total_timesteps", "?")
        header = (
            f"\n{'=' * 120}\n"
            f"  PHASE 1 – LOCOMOTION TRAINING  |  envs = {n_envs}  |  "
            f"total_timesteps = {total:,}\n"
            f"{'=' * 120}"
        )
        print(header)
        self._file_logger.info(header)

    def _on_training_end(self) -> None:
        elapsed = time.time() - self._start_time
        n = max(len(self._returns), 1)
        survived = sum(1 for o in self._outcomes if o == "SURVIVED") / n * 100

        footer = (
            f"\n{'=' * 120}\n"
            f"  PHASE 1 COMPLETE\n"
            f"  Episodes : {self.episode_count:,}\n"
            f"  Steps    : {self.num_timesteps:,}\n"
            f"  Wall time: {elapsed / 3600:.2f} h\n"
            f"  Survival rate (last {n} eps): {survived:.1f}%\n"
            f"  Mean return  : {np.mean(self._returns):>8.1f}\n"
            f"  Mean velocity: {np.mean(self._velocities):>6.2f} m/s\n"
            f"  Mean length  : {np.mean(self._lengths):>6.0f}\n"
            f"{'=' * 120}"
        )
        print(footer)
        self._file_logger.info(footer)
        self._jsonl_fh.close()

    def _on_step(self) -> bool:
        infos = self.locals["infos"]
        dones = self.locals["dones"]

        for env_idx, (info, done) in enumerate(zip(infos, dones)):
            c = self._ep_components[env_idx]
            c["forward"] += info.get("reward_forward", info.get("reward_linvel", 0.0))
            c["survive"] += info.get("reward_survive", info.get("reward_alive", 0.0))
            c["ctrl"] += info.get("reward_ctrl", info.get("reward_quadctrl", 0.0))
            c["contact"] += info.get("reward_contact", 0.0)
            self._ep_vel_sum[env_idx] += info.get("x_velocity", 0.0)

            if not (done and "episode" in info):
                continue

            self.episode_count += 1
            ep_return = float(info["episode"]["r"])
            ep_length = int(info["episode"]["l"])
            mean_vel = self._ep_vel_sum[env_idx] / max(ep_length, 1)

            outcome = "SURVIVED" if ep_length >= self.max_episode_steps else "FELL"

            self._returns.append(ep_return)
            self._lengths.append(ep_length)
            self._velocities.append(mean_vel)
            self._outcomes.append(outcome)
            self._r_fwd.append(c["forward"])
            self._r_srv.append(c["survive"])
            self._r_ctrl.append(c["ctrl"])
            self._r_contact.append(c["contact"])

            total_ts = self.locals.get("total_timesteps", 1)
            pct = self.num_timesteps / total_ts * 100
            elapsed = time.time() - self._start_time
            fps = self.num_timesteps / max(elapsed, 1e-6)
            eta_s = (total_ts - self.num_timesteps) / max(fps, 1e-6)

            ep_line = (
                f"EP {self.episode_count:>6d} | "
                f"Step {self.num_timesteps:>12,d}/{total_ts:,d} "
                f"({pct:5.1f}%) | "
                f"{outcome:>8s} | "
                f"Len {ep_length:>5d} | "
                f"Ret {ep_return:>+9.1f} | "
                f"Vel {mean_vel:>+6.2f} m/s | "
                f"R[ fwd {c['forward']:>+8.1f}  "
                f"srv {c['survive']:>7.1f}  "
                f"ctrl {c['ctrl']:>7.1f}  "
                f"cntct {c['contact']:>7.1f} ]"
            )
            self._file_logger.info(ep_line)
            if self.verbose and self.episode_count % self.console_every == 0:
                print(ep_line)

            record = dict(
                ep=self.episode_count,
                step=self.num_timesteps,
                pct=round(pct, 2),
                outcome=outcome,
                length=ep_length,
                ret=round(ep_return, 3),
                mean_velocity=round(mean_vel, 4),
                r_forward=round(c["forward"], 3),
                r_survive=round(c["survive"], 3),
                r_ctrl=round(c["ctrl"], 3),
                r_contact=round(c["contact"], 3),
                elapsed_s=round(elapsed, 1),
                fps=round(fps),
            )
            self._jsonl_fh.write(json.dumps(record) + "\n")
            self._jsonl_fh.flush()

            self._ep_components[env_idx] = {k: 0.0 for k in self._COMPONENT_KEYS}
            self._ep_vel_sum[env_idx] = 0.0

            if (self.episode_count % self.summary_every == 0
                    and len(self._returns) >= 5):
                self._print_summary(fps, eta_s)

        return True

    def _print_summary(self, fps: float, eta_s: float) -> None:
        n = len(self._returns)
        sr = sum(1 for o in self._outcomes if o == "SURVIVED") / n * 100
        fr = sum(1 for o in self._outcomes if o == "FELL") / n * 100
        eta = f"{eta_s / 60:.0f} min" if eta_s < 3600 else f"{eta_s / 3600:.1f} h"

        block = (
            f"\n{'─' * 120}\n"
            f"  ROLLING {n:>3d} eps  │  "
            f"Survived {sr:5.1f}%   Fell {fr:5.1f}%  │  "
            f"Return {np.mean(self._returns):>+8.1f} ± {np.std(self._returns):<6.1f}  │  "
            f"Len {np.mean(self._lengths):>6.0f}  │  "
            f"Vel {np.mean(self._velocities):>+5.2f} m/s\n"
            f"  Rewards         │  "
            f"forward {np.mean(self._r_fwd):>+8.1f}  │  "
            f"survive {np.mean(self._r_srv):>7.1f}  │  "
            f"ctrl {np.mean(self._r_ctrl):>7.1f}  │  "
            f"contact {np.mean(self._r_contact):>8.1f}  │  "
            f"FPS {fps:>5.0f}  │  ETA {eta}\n"
            f"{'─' * 120}"
        )
        print(block)
        self._file_logger.info(block)


# ═══════════════════════════════════════════════════════════════════════════════
#  Phase 2 – Goal-reaching diagnostics  (original callback, unchanged)
# ═══════════════════════════════════════════════════════════════════════════════


class DiagnosticsCallback(BaseCallback):
    """Per-episode diagnostics -> console + .log + .jsonl

    Tracks: episode outcome (REACHED / FELL / TIMEOUT), reward breakdown,
    distance to target, training progress %, FPS, ETA, and rolling
    success / failure rates.

    Parameters
    ----------
    log_dir : str
        Directory for diagnostics.log and episodes.jsonl.
    max_episode_steps : int
        Used to distinguish FELL from TIMEOUT.
    console_every : int
        Print an episode line to stdout every N episodes.
    summary_every : int
        Print a rolling-window summary every N episodes.
    rolling_window : int
        Number of recent episodes for rolling stats.
    """

    _COMPONENT_KEYS = ("progress", "healthy", "ctrl", "dist", "target")

    def __init__(
        self,
        log_dir: str,
        max_episode_steps: int,
        console_every: int = 10,
        summary_every: int = 50,
        rolling_window: int = 100,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.log_dir = log_dir
        self.max_episode_steps = max_episode_steps
        self.console_every = console_every
        self.summary_every = summary_every

        self.episode_count = 0
        self._start_time = None
        self._file_logger = None
        self._jsonl_fh = None
        self._ep_components = None

        self._returns = deque(maxlen=rolling_window)
        self._lengths = deque(maxlen=rolling_window)
        self._distances = deque(maxlen=rolling_window)
        self._successes = deque(maxlen=rolling_window)
        self._outcomes = deque(maxlen=rolling_window)
        self._r_prog = deque(maxlen=rolling_window)
        self._r_hlth = deque(maxlen=rolling_window)
        self._r_ctrl = deque(maxlen=rolling_window)
        self._r_dist = deque(maxlen=rolling_window)
        self._r_tgt = deque(maxlen=rolling_window)

    # ── lifecycle hooks ──────────────────────────────────────────────────

    def _on_training_start(self) -> None:
        self._start_time = time.time()
        n_envs = self.training_env.num_envs
        self._ep_components = [
            {k: 0.0 for k in self._COMPONENT_KEYS}
            for _ in range(n_envs)
        ]

        self._file_logger = logging.getLogger("humanoid_diag")
        self._file_logger.setLevel(logging.DEBUG)
        self._file_logger.handlers.clear()
        self._file_logger.propagate = False
        fh = logging.FileHandler(
            os.path.join(self.log_dir, "diagnostics.log"), mode="a"
        )
        fh.setFormatter(
            logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        )
        self._file_logger.addHandler(fh)

        self._jsonl_fh = open(
            os.path.join(self.log_dir, "episodes.jsonl"), "a"
        )

        total = self.locals.get("total_timesteps", "?")
        header = (
            f"\n{'=' * 120}\n"
            f"  TRAINING STARTED  |  envs = {n_envs}  |  "
            f"total_timesteps = {total:,}\n"
            f"{'=' * 120}"
        )
        print(header)
        self._file_logger.info(header)

    def _on_training_end(self) -> None:
        elapsed = time.time() - self._start_time
        n = max(len(self._successes), 1)
        sr = sum(self._successes) / n * 100

        footer = (
            f"\n{'=' * 120}\n"
            f"  TRAINING COMPLETE\n"
            f"  Episodes : {self.episode_count:,}\n"
            f"  Steps    : {self.num_timesteps:,}\n"
            f"  Wall time: {elapsed / 3600:.2f} h\n"
            f"  Final success rate (last {n} eps): {sr:.1f}%\n"
            f"  Mean return : {np.mean(self._returns):>8.1f}\n"
            f"  Mean dist   : {np.mean(self._distances):>6.2f} m\n"
            f"{'=' * 120}"
        )
        print(footer)
        self._file_logger.info(footer)
        self._jsonl_fh.close()

    # ── per-step logic ───────────────────────────────────────────────────

    def _on_step(self) -> bool:
        infos = self.locals["infos"]
        dones = self.locals["dones"]

        for env_idx, (info, done) in enumerate(zip(infos, dones)):
            c = self._ep_components[env_idx]
            c["progress"] += info.get("reward_progress", 0.0)
            c["healthy"] += info.get("reward_healthy", 0.0)
            c["ctrl"] += info.get("reward_ctrl", 0.0)
            c["dist"] += info.get("reward_dist", 0.0)
            c["target"] += info.get("reward_target", 0.0)

            if not (done and "episode" in info):
                continue

            self.episode_count += 1
            ep_return = float(info["episode"]["r"])
            ep_length = int(info["episode"]["l"])

            target_reached = bool(info.get("target_reached", False))
            final_dist = float(info.get("distance_to_target", -1.0))
            target_pos = info.get("target_pos", np.zeros(2))

            if target_reached:
                outcome = "REACHED"
            elif ep_length < self.max_episode_steps:
                outcome = "FELL"
            else:
                outcome = "TIMEOUT"

            # ── store in rolling buffers ─────────────────────────────
            self._returns.append(ep_return)
            self._lengths.append(ep_length)
            self._distances.append(final_dist)
            self._successes.append(float(target_reached))
            self._outcomes.append(outcome)
            self._r_prog.append(c["progress"])
            self._r_hlth.append(c["healthy"])
            self._r_ctrl.append(c["ctrl"])
            self._r_dist.append(c["dist"])
            self._r_tgt.append(c["target"])

            # ── compute timing ───────────────────────────────────────
            total_ts = self.locals.get("total_timesteps", 1)
            pct = self.num_timesteps / total_ts * 100
            elapsed = time.time() - self._start_time
            fps = self.num_timesteps / max(elapsed, 1e-6)
            eta_s = (total_ts - self.num_timesteps) / max(fps, 1e-6)

            # ── per-episode line ─────────────────────────────────────
            ep_line = (
                f"EP {self.episode_count:>6d} | "
                f"Step {self.num_timesteps:>10,d}/{total_ts:,d} "
                f"({pct:5.1f}%) | "
                f"{outcome:>7s} | "
                f"Len {ep_length:>5d} | "
                f"Ret {ep_return:>+9.1f} | "
                f"Dist {final_dist:>6.2f}m | "
                f"Tgt ({target_pos[0]:+.1f},{target_pos[1]:+.1f}) | "
                f"R[ prog {c['progress']:>+8.1f}  "
                f"hlth {c['healthy']:>7.1f}  "
                f"ctrl {c['ctrl']:>7.1f}  "
                f"dist {c['dist']:>8.1f}  "
                f"tgt {c['target']:>6.1f} ]"
            )
            self._file_logger.info(ep_line)
            if self.verbose and self.episode_count % self.console_every == 0:
                print(ep_line)

            # ── structured record ────────────────────────────────────
            record = dict(
                ep=self.episode_count,
                step=self.num_timesteps,
                pct=round(pct, 2),
                outcome=outcome,
                length=ep_length,
                ret=round(ep_return, 3),
                dist=round(final_dist, 3),
                target=[round(float(target_pos[0]), 2),
                        round(float(target_pos[1]), 2)],
                r_progress=round(c["progress"], 3),
                r_healthy=round(c["healthy"], 3),
                r_ctrl=round(c["ctrl"], 3),
                r_dist=round(c["dist"], 3),
                r_target=round(c["target"], 3),
                elapsed_s=round(elapsed, 1),
                fps=round(fps),
            )
            self._jsonl_fh.write(json.dumps(record) + "\n")
            self._jsonl_fh.flush()

            # reset accumulator
            self._ep_components[env_idx] = {k: 0.0 for k in self._COMPONENT_KEYS}

            # ── rolling summary ──────────────────────────────────────
            if (self.episode_count % self.summary_every == 0
                    and len(self._returns) >= 5):
                self._print_summary(fps, eta_s)

        return True

    # ── formatting helpers ───────────────────────────────────────────────

    def _print_summary(self, fps: float, eta_s: float) -> None:
        n = len(self._returns)
        sr = sum(self._successes) / n * 100
        fr = sum(1 for o in self._outcomes if o == "FELL") / n * 100
        tr = sum(1 for o in self._outcomes if o == "TIMEOUT") / n * 100
        eta = f"{eta_s / 60:.0f} min" if eta_s < 3600 else f"{eta_s / 3600:.1f} h"

        block = (
            f"\n{'─' * 120}\n"
            f"  ROLLING {n:>3d} eps  │  "
            f"Success {sr:5.1f}%   Fell {fr:5.1f}%   Timeout {tr:5.1f}%  │  "
            f"Return {np.mean(self._returns):>+8.1f} ± {np.std(self._returns):<6.1f}  │  "
            f"Len {np.mean(self._lengths):>6.0f}  │  "
            f"Dist {np.mean(self._distances):>5.2f} m\n"
            f"  Rewards         │  "
            f"progress {np.mean(self._r_prog):>+8.1f}  │  "
            f"healthy {np.mean(self._r_hlth):>7.1f}  │  "
            f"ctrl {np.mean(self._r_ctrl):>7.1f}  │  "
            f"dist {np.mean(self._r_dist):>8.1f}  │  "
            f"target {np.mean(self._r_tgt):>6.1f}  │  "
            f"FPS {fps:>5.0f}  │  ETA {eta}\n"
            f"{'─' * 120}"
        )
        print(block)
        self._file_logger.info(block)
