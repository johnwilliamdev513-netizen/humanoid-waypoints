"""Observation functions for the running race task.

Waypoint-specific terms access ``env._waypoint_manager`` (a ``WaypointManager``
instance attached by ``FrozenLocoChainAction.__init__``).

All functions conform to the Isaac Lab ObsTerm signature:
    func(env: ManagerBasedRLEnv, **params) -> Tensor[num_envs, dim]
"""

from __future__ import annotations

import math

import torch

from isaaclab.envs import ManagerBasedRLEnv

from .waypoints import get_waypoint_manager


def next_waypoints_b(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Body-frame XY offsets to the next ``lookahead_obs_count`` waypoints.

    Shape: (num_envs, lookahead_obs_count * 2).
    """
    manager = get_waypoint_manager(env)
    return manager.get_next_waypoints_body()


def segment_heading_error(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Signed yaw error (rad) between robot heading and active segment direction.

    Positive = robot is turned left of the segment; negative = turned right.
    Returns zero on non-active segments (final leg or mission complete).
    Shape: (num_envs, 1).
    """
    manager = get_waypoint_manager(env)
    manager.update(env)
    robot = env.scene["robot"]
    # root_quat_w layout: [w, x, y, z]
    q = robot.data.root_quat_w
    robot_yaw = torch.atan2(
        2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]),
        1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2),
    )
    seg_yaw = torch.atan2(manager.segment_dir[:, 1], manager.segment_dir[:, 0])
    err = (seg_yaw - robot_yaw + math.pi) % (2.0 * math.pi) - math.pi
    result = torch.where(manager.has_active_segment, err, torch.zeros_like(err))
    return result.unsqueeze(-1)


def normalized_lateral_offset(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Lateral offset normalized by corridor half-width.

    +1 = at left corridor boundary, -1 = at right boundary, 0 = centerline.
    Clamped to [-3, 3] so values outside the corridor are still informative.
    Returns zero on non-active segments.
    Shape: (num_envs, 1).
    """
    manager = get_waypoint_manager(env)
    manager.update(env)
    norm = manager.lateral_offset / max(env.cfg.path_corridor_half_width, 1e-6)
    result = torch.where(manager.has_active_segment, norm, torch.zeros_like(norm))
    return result.clamp(-3.0, 3.0).unsqueeze(-1)
