"""Reset events for waypoint-based race navigation."""

from __future__ import annotations

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg

from .waypoints import get_waypoint_manager


def sample_waypoint_path(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Procedurally sample a new waypoint path for the given environments."""
    del asset_cfg  # unused; kept for EventTermCfg signature compatibility
    manager = get_waypoint_manager(env)
    max_turn = getattr(env, "_curriculum_max_turn_deg", None)
    if max_turn is None:
        max_turn = env.cfg.max_turn_angle_deg
    manager.sample_random_path(env_ids, max_turn_angle_deg=max_turn)
    manager.reset_state(env_ids)


def reset_robot_at_path_start(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    pose_range: dict[str, tuple[float, float]] | None = None,
    velocity_range: dict[str, tuple[float, float]] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    spawn_height: float = 0.76,
) -> None:
    """Place the robot at waypoint 0, facing waypoint 1, with optional noise."""
    asset: Articulation = env.scene[asset_cfg.name]
    manager = get_waypoint_manager(env)

    if pose_range is None:
        pose_range = {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "yaw": (-0.05, 0.05)}
    if velocity_range is None:
        velocity_range = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }

    root_states = asset.data.default_root_state[env_ids].clone()
    wp0 = manager.positions[env_ids, 0]

    range_list = [pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=asset.device)
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=asset.device)

    base_yaw = manager.get_start_yaw(env_ids) + rand_samples[:, 5]
    orientations = math_utils.quat_from_euler_xyz(
        rand_samples[:, 3], rand_samples[:, 4], base_yaw
    )

    positions = root_states[:, 0:3].clone()
    positions[:, 0] = wp0[:, 0] + rand_samples[:, 0]
    positions[:, 1] = wp0[:, 1] + rand_samples[:, 1]
    positions[:, 2] = spawn_height + rand_samples[:, 2]
    positions += env.scene.env_origins[env_ids]

    range_list = [velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    vel_ranges = torch.tensor(range_list, device=asset.device)
    vel_samples = math_utils.sample_uniform(
        vel_ranges[:, 0], vel_ranges[:, 1], (len(env_ids), 6), device=asset.device
    )
    velocities = root_states[:, 7:13] + vel_samples

    asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(velocities, env_ids=env_ids)

    manager._sync_distances(env_ids)
