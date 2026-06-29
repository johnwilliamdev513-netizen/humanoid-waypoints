"""Curriculum terms for the running race task."""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv


def ramp_push_robot(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    *,
    start_step: int = 24000,
    ramp_steps: int = 12000,
    final_xy: float = 0.3,
    final_z: float = 0.1,
    final_rot: float = 0.3,
    final_yaw: float = 0.5,
) -> torch.Tensor:
    """Gradually ramp push disturbances from zero to full magnitude over ``ramp_steps``
    starting at ``start_step``.  Returns ramp progress in [0, 1]."""
    del env_ids
    step = env.common_step_counter
    progress = float(min(max((step - start_step) / max(ramp_steps, 1), 0.0), 1.0))
    xy  = final_xy  * progress
    z   = final_z   * progress
    rot = final_rot * progress
    yaw = final_yaw * progress

    try:
        push_term = env.event_manager.get_term("push_robot")
        vr = push_term.cfg.params["velocity_range"]
        vr["x"]     = (-xy,  xy)
        vr["y"]     = (-xy,  xy)
        vr["z"]     = (-z,   z)
        vr["roll"]  = (-rot, rot)
        vr["pitch"] = (-rot, rot)
        vr["yaw"]   = (-yaw, yaw)
    except (AttributeError, KeyError):
        pass

    return torch.tensor(progress, dtype=torch.float32)


def _path_deviation_termination_rate(env: ManagerBasedRLEnv) -> float:
    """Fraction of envs whose last episode ended via ``path_deviation``."""
    tm = env.termination_manager
    idx = tm._term_name_to_term_idx.get("path_deviation")
    if idx is None:
        return 1.0
    return tm._last_episode_dones[:, idx].float().mean().item()


def ramp_path_curvature(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    *,
    initial_deg: float = 25.0,
    final_deg: float = 60.0,
    min_freeze_steps: int = 12000,
    ramp_steps: int = 4800,
    deviation_gate: float = 0.80,
) -> torch.Tensor:
    """Hold turn angle at ``initial_deg`` until path following improves, then ramp.

    Ramping starts only after ``min_freeze_steps`` **and** the mean
    ``path_deviation`` termination rate drops below ``deviation_gate``.
    """
    del env_ids
    step = env.common_step_counter
    deviation_rate = _path_deviation_termination_rate(env)
    gate_open = step >= min_freeze_steps and deviation_rate < deviation_gate

    if not gate_open:
        angle = initial_deg
    else:
        ramp_start = getattr(env, "_curriculum_curvature_ramp_start_step", None)
        if ramp_start is None:
            env._curriculum_curvature_ramp_start_step = step
            ramp_start = step
        ramp_progress = min((step - ramp_start) / max(ramp_steps, 1), 1.0)
        angle = initial_deg + ramp_progress * (final_deg - initial_deg)

    env._curriculum_max_turn_deg = angle
    return torch.tensor(angle / final_deg, dtype=torch.float32)
