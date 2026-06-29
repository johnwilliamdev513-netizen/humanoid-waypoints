"""Waypoint path management for the running race task.

Provides procedural path generation, per-env navigation state, and batched
geometry queries (segment lateral offset, reach tests).
"""

from __future__ import annotations

import math

import torch

from isaaclab.envs import ManagerBasedRLEnv


def env_local_xy(pos_w: torch.Tensor, env_origins: torch.Tensor) -> torch.Tensor:
    """Robot XY position in env-local frame."""
    return pos_w[:, :2] - env_origins[:, :2]


def unit_segment_direction(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Unit direction from ``a`` to ``b``, shape (N, 2)."""
    vec = b - a
    return vec / vec.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def point_to_segment_signed_distance_xy(
    pos: torch.Tensor, seg_a: torch.Tensor, seg_b: torch.Tensor
) -> torch.Tensor:
    """Signed perpendicular distance from ``pos`` to segment ``seg_a``→``seg_b``.

    Positive = left of the segment direction.  Projection is clamped to the
    segment endpoints.  Result is in the same units as the input coordinates
    (metres), independent of segment length.
    """
    ab = seg_b - seg_a
    ab_len_sq = (ab * ab).sum(dim=-1).clamp(min=1e-8)
    ab_len = ab_len_sq.sqrt()
    ap = pos - seg_a
    t = (ap * ab).sum(dim=-1) / ab_len_sq
    t = t.clamp(0.0, 1.0)
    closest = seg_a + t.unsqueeze(-1) * ab
    rel = pos - closest
    # Divide by ab_len so the result is true perpendicular distance in metres,
    # not distance × segment_length (which was the previous, incorrect behaviour).
    return (ab[:, 0] * rel[:, 1] - ab[:, 1] * rel[:, 0]) / ab_len


class WaypointManager:
    """Per-env waypoint navigation state and geometry updates."""

    def __init__(self, env: ManagerBasedRLEnv) -> None:
        self._env = env
        self._device = env.device
        self._num_envs = env.num_envs
        cfg = env.cfg

        max_wp = cfg.waypoint_max_count
        self.positions = torch.zeros((self._num_envs, max_wp, 2), device=self._device)
        self.num_waypoints = torch.full(
            (self._num_envs,), cfg.num_waypoints, dtype=torch.long, device=self._device
        )
        self.target_idx = torch.zeros(self._num_envs, dtype=torch.long, device=self._device)
        self.prev_dist_to_target = torch.zeros(self._num_envs, device=self._device)
        self.dist_to_target = torch.zeros(self._num_envs, device=self._device)
        self.lateral_offset = torch.zeros(self._num_envs, device=self._device)
        self.segment_dir = torch.zeros((self._num_envs, 2), device=self._device)
        self.has_active_segment = torch.zeros(
            self._num_envs, dtype=torch.bool, device=self._device
        )
        self.waypoint_reached_event = torch.zeros(
            self._num_envs, dtype=torch.bool, device=self._device
        )
        self.waypoint_reached_count = torch.zeros(self._num_envs, device=self._device)
        self.mission_complete = torch.zeros(
            self._num_envs, dtype=torch.bool, device=self._device
        )
        self._last_update_step = -1

    def _initial_target_idx(self, env_ids: torch.Tensor | slice) -> torch.Tensor:
        """First navigation target index (wp0 is spawn-only when num_waypoints > 1)."""
        if isinstance(env_ids, slice):
            n_wp = self.num_waypoints
        else:
            n_wp = self.num_waypoints[env_ids]
        return (n_wp > 1).long()

    def sample_random_path(
        self,
        env_ids: torch.Tensor,
        *,
        num_waypoints: int | None = None,
        spacing_range: tuple[float, float] | None = None,
        max_turn_angle_deg: float | None = None,
        bounds: float = 40.0,
    ) -> None:
        """Generate a new procedural path for ``env_ids``."""
        cfg = self._env.cfg
        n_wp = num_waypoints if num_waypoints is not None else cfg.num_waypoints
        spacing = spacing_range if spacing_range is not None else cfg.waypoint_spacing_range
        theta_max = (
            math.radians(max_turn_angle_deg)
            if max_turn_angle_deg is not None
            else math.radians(cfg.max_turn_angle_deg)
        )
        lo, hi = spacing

        n = len(env_ids)
        self.num_waypoints[env_ids] = n_wp
        self.target_idx[env_ids] = 1 if n_wp > 1 else 0
        self.mission_complete[env_ids] = False
        self.waypoint_reached_event[env_ids] = False
        self.waypoint_reached_count[env_ids] = 0.0

        paths = torch.zeros((n, cfg.waypoint_max_count, 2), device=self._device)
        paths[:, 0, :] = 0.0

        heading = torch.zeros(n, device=self._device)
        # Initial heading toward +X for the first segment.
        if n_wp > 1:
            heading[:] = 0.0

        for k in range(1, n_wp):
            length = torch.empty(n, device=self._device).uniform_(lo, hi)
            dtheta = torch.empty(n, device=self._device).uniform_(-theta_max, theta_max)
            heading = heading + dtheta
            step = torch.stack([torch.cos(heading), torch.sin(heading)], dim=-1) * length.unsqueeze(-1)
            paths[:, k, :] = paths[:, k - 1, :] + step

        # Clamp to bounding box (scale entire path if needed).
        max_abs = paths[:, :n_wp, :].abs().amax(dim=(1, 2))
        scale = torch.where(max_abs > bounds, bounds / max_abs.clamp(min=1e-6), torch.ones_like(max_abs))
        paths[:, :n_wp, :] = paths[:, :n_wp, :] * scale.unsqueeze(-1).unsqueeze(-1)

        self.positions[env_ids] = paths
        self._sync_distances(env_ids)

    def reset_state(self, env_ids: torch.Tensor | slice) -> None:
        """Reset navigation progress without regenerating the path."""
        if isinstance(env_ids, slice):
            ids = env_ids
        else:
            ids = env_ids
        self.target_idx[ids] = self._initial_target_idx(ids)
        self.mission_complete[ids] = False
        self.waypoint_reached_event[ids] = False
        self.waypoint_reached_count[ids] = 0.0
        self.lateral_offset[ids] = 0.0
        self.has_active_segment[ids] = False
        self._last_update_step = -1
        self._sync_distances(ids)

    def _sync_distances(self, env_ids: torch.Tensor | slice) -> None:
        """Refresh distance-to-target after path or index change."""
        robot_xy = self._robot_xy()
        if isinstance(env_ids, slice):
            idx = env_ids
        else:
            idx = env_ids
        target_pos = self._gather_target_positions(idx)
        dist = (robot_xy[idx] - target_pos).norm(dim=-1)
        self.dist_to_target[idx] = dist
        self.prev_dist_to_target[idx] = dist

    def _robot_xy(self) -> torch.Tensor:
        robot = self._env.scene["robot"]
        return env_local_xy(robot.data.root_pos_w, self._env.scene.env_origins)

    def _gather_target_positions(self, env_ids: torch.Tensor | slice) -> torch.Tensor:
        if isinstance(env_ids, slice):
            idx = self.target_idx
            pos = self.positions
        else:
            idx = self.target_idx[env_ids]
            pos = self.positions[env_ids]
        wp_idx = idx.clamp(max=self.positions.shape[1] - 1)
        if isinstance(env_ids, slice):
            return pos[torch.arange(self._num_envs, device=self._device), wp_idx]
        return pos[torch.arange(len(env_ids), device=self._device), wp_idx]

    def _gather_waypoint(self, env_ids: torch.Tensor | slice, wp_indices: torch.Tensor) -> torch.Tensor:
        """Gather waypoint XY for each env at ``wp_indices`` (N,)."""
        if isinstance(env_ids, slice):
            pos = self.positions
            env_idx = torch.arange(self._num_envs, device=self._device)
        else:
            pos = self.positions[env_ids]
            env_idx = torch.arange(len(env_ids), device=self._device)
        wp_indices = wp_indices.clamp(0, self.positions.shape[1] - 1)
        return pos[env_idx, wp_indices]

    def update(self, env: ManagerBasedRLEnv | None = None) -> None:
        """Advance navigation state once per RL step."""
        if env is None:
            env = self._env
        step = env.common_step_counter
        if self._last_update_step == step:
            return
        self._last_update_step = step

        self.waypoint_reached_event[:] = False
        self.waypoint_reached_count[:] = 0.0
        self.mission_complete[:] = False

        robot_xy = self._robot_xy()
        reach_r = env.cfg.waypoint_reach_radius

        # Distance to current target before any advancement.
        target_pos = self._gather_target_positions(slice(None))
        self.prev_dist_to_target.copy_(self.dist_to_target)
        self.dist_to_target = (robot_xy - target_pos).norm(dim=-1)

        # Reach test: advance target index while within capture radius.
        for _ in range(env.cfg.waypoint_max_count):
            active = self.target_idx < self.num_waypoints
            if not active.any():
                break
            reached = active & (self.dist_to_target < reach_r)
            if not reached.any():
                break
            self.waypoint_reached_event |= reached
            self.waypoint_reached_count += reached.float()
            self.target_idx = torch.where(
                reached, self.target_idx + 1, self.target_idx
            )
            target_pos = self._gather_target_positions(slice(None))
            self.dist_to_target = (robot_xy - target_pos).norm(dim=-1)

        # Mission complete when all waypoints have been reached.
        done = self.target_idx >= self.num_waypoints
        self.mission_complete = done

        # Active segment: previous waypoint → current target (corridor not on final leg).
        final_leg = self.target_idx >= (self.num_waypoints - 1)
        self.has_active_segment = (
            ~final_leg & (self.target_idx < self.num_waypoints) & (self.target_idx > 0)
        )

        seg_start_idx = (self.target_idx - 1).clamp(min=0)
        seg_a = self._gather_waypoint(slice(None), seg_start_idx)
        seg_b = self._gather_waypoint(slice(None), self.target_idx)

        lateral = point_to_segment_signed_distance_xy(robot_xy, seg_a, seg_b)
        self.lateral_offset = torch.where(self.has_active_segment, lateral, torch.zeros_like(lateral))
        seg_dir = unit_segment_direction(seg_a, seg_b)
        self.segment_dir = torch.where(
            self.has_active_segment.unsqueeze(-1),
            seg_dir,
            torch.zeros_like(seg_dir),
        )

    def get_next_waypoints_body(self, count: int | None = None) -> torch.Tensor:
        """Return body-frame XY offsets to the next ``count`` waypoints, shape (N, count*2)."""
        if count is None:
            count = self._env.cfg.lookahead_obs_count
        self.update()

        robot = self._env.scene["robot"]
        robot_xy = self._robot_xy()
        from isaaclab.utils.math import quat_rotate_inverse

        offsets: list[torch.Tensor] = []
        for k in range(count):
            # Pad with last valid waypoint when past end.
            last_idx = (self.num_waypoints - 1).clamp(min=0)
            wp_idx = torch.where(
                self.target_idx + k < self.num_waypoints,
                self.target_idx + k,
                last_idx,
            )
            wp_xy = self._gather_waypoint(slice(None), wp_idx)
            delta_w = torch.zeros((self._num_envs, 3), device=self._device)
            delta_w[:, 0] = wp_xy[:, 0] - robot_xy[:, 0]
            delta_w[:, 1] = wp_xy[:, 1] - robot_xy[:, 1]
            delta_b = quat_rotate_inverse(robot.data.root_quat_w, delta_w)
            offsets.append(delta_b[:, :2])
        return torch.cat(offsets, dim=-1)

    def get_start_yaw(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Yaw angle (rad) from wp0 toward wp1 for robot spawn."""
        n = len(env_ids)
        if n == 0:
            return torch.zeros(0, device=self._device)
        wp0 = self.positions[env_ids, 0]
        wp1 = self.positions[env_ids, 1]
        multi = self.num_waypoints[env_ids] > 1
        delta = wp1 - wp0
        yaw = torch.atan2(delta[:, 1], delta[:, 0])
        return torch.where(multi, yaw, torch.zeros_like(yaw))


def get_waypoint_manager(env: ManagerBasedRLEnv) -> WaypointManager:
    """Return the env-attached waypoint manager, creating it on first use."""
    manager = getattr(env, "_waypoint_manager", None)
    if manager is None:
        manager = WaypointManager(env)
        env._waypoint_manager = manager
    return manager
