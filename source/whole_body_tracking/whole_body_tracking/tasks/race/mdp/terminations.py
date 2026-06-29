"""Termination functions for the waypoint-based running race task."""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ManagerTermBase, TerminationTermCfg

from .waypoints import get_waypoint_manager


def robot_fallen(
    env: ManagerBasedRLEnv,
    min_height: float = 0.45,
    max_tilt_angle: float = 0.78,
) -> torch.Tensor:
    """Terminate when the robot has fallen over or collapsed."""
    robot = env.scene["robot"]
    too_low = robot.data.root_pos_w[:, 2] < min_height
    upright_cos = (-robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)
    too_tilted = torch.acos(upright_cos) > max_tilt_angle
    return too_low | too_tilted


class mission_complete(ManagerTermBase):
    """Success termination when all waypoints are reached in order."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._manager = get_waypoint_manager(env)

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        self._manager.update(env)
        return self._manager.mission_complete


class path_deviation(ManagerTermBase):
    """Failure when lateral offset from the active segment exceeds the corridor."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._manager = get_waypoint_manager(env)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        max_lateral: float | None = None,
    ) -> torch.Tensor:
        manager = self._manager
        manager.update(env)
        threshold = max_lateral if max_lateral is not None else env.cfg.path_corridor_half_width
        off_path = manager.lateral_offset.abs() > threshold
        return manager.has_active_segment & off_path
