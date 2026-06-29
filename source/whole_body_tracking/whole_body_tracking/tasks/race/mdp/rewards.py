"""Reward functions for the waypoint-based running race task."""

from __future__ import annotations

import math

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ManagerTermBase, RewardTermCfg

from .waypoints import get_waypoint_manager


class waypoint_distance_progress(ManagerTermBase):
    """Reward reduction in distance to the current target waypoint."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._manager = get_waypoint_manager(env)

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        self._manager.update(env)
        delta = self._manager.prev_dist_to_target - self._manager.dist_to_target
        return delta.clamp(min=0.0)


def segment_forward_velocity(
    env: ManagerBasedRLEnv,
    lateral_std: float = 0.5,
) -> torch.Tensor:
    """Reward forward velocity gated by proximity to the segment centerline."""
    manager = get_waypoint_manager(env)
    manager.update(env)
    robot = env.scene["robot"]
    lin_vel_xy = robot.data.root_lin_vel_w[:, :2]

    seg_progress = (lin_vel_xy * manager.segment_dir).sum(dim=-1)
    target_pos = manager._gather_target_positions(slice(None))
    robot_xy = manager._robot_xy()
    to_target = target_pos - robot_xy
    to_target_dir = to_target / to_target.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    target_progress = (lin_vel_xy * to_target_dir).sum(dim=-1)

    forward = torch.where(manager.has_active_segment, seg_progress, target_progress)
    lateral = manager.lateral_offset.abs()
    centerline_gate = torch.exp(-(lateral ** 2) / (lateral_std ** 2))
    return forward * centerline_gate


def corridor_alignment(env: ManagerBasedRLEnv, std: float = 0.5) -> torch.Tensor:
    """Exponential reward for staying near the segment centerline (apply positive weight)."""
    manager = get_waypoint_manager(env)
    manager.update(env)
    lateral = manager.lateral_offset
    aligned = torch.exp(-(lateral ** 2) / (std ** 2))
    return torch.where(manager.has_active_segment, aligned, torch.ones_like(aligned))


def corridor_margin_penalty(env: ManagerBasedRLEnv, margin: float = 0.7) -> torch.Tensor:
    """Penalty that grows when approaching the corridor boundary."""
    manager = get_waypoint_manager(env)
    manager.update(env)
    excess = (manager.lateral_offset.abs() - margin).clamp(min=0.0)
    return torch.where(manager.has_active_segment, excess, torch.zeros_like(excess))


class waypoint_reached_bonus(ManagerTermBase):
    """Sparse bonus per waypoint captured (counted when multiple are reached in one step)."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._manager = get_waypoint_manager(env)

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        self._manager.update(env)
        return self._manager.waypoint_reached_count


class mission_complete_bonus(ManagerTermBase):
    """Sparse bonus when all waypoints have been reached in order."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._manager = get_waypoint_manager(env)

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        self._manager.update(env)
        return self._manager.mission_complete.float()


def velocity_smoothness(env: ManagerBasedRLEnv) -> torch.Tensor:
    """L2 penalty on the change in velocity commands between consecutive steps."""
    diff = env.action_manager.action - env.action_manager.prev_action
    return (diff * diff).sum(dim=-1)


def timeout_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize episodes that end because the time limit was reached."""
    return (
        env.termination_manager.time_outs & env.termination_manager.terminated
    ).float()


def heading_alignment(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Absolute yaw error (rad) between robot heading and active segment direction.

    Apply with a negative weight.  Returns zero on non-active segments so the
    penalty only fires when there is a well-defined path to follow.
    """
    manager = get_waypoint_manager(env)
    manager.update(env)
    robot = env.scene["robot"]
    q = robot.data.root_quat_w  # [w, x, y, z]
    robot_yaw = torch.atan2(
        2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]),
        1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2),
    )
    seg_yaw = torch.atan2(manager.segment_dir[:, 1], manager.segment_dir[:, 0])
    err = ((seg_yaw - robot_yaw + math.pi) % (2.0 * math.pi) - math.pi).abs()
    return torch.where(manager.has_active_segment, err, torch.zeros_like(err))
