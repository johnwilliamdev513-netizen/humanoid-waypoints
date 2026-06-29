"""MDP components for the running race task."""

from .actions import FrozenLocoChainAction, FrozenLocoChainActionCfg
from .curriculums import ramp_path_curvature, ramp_push_robot
from .events import reset_robot_at_path_start, sample_waypoint_path
from .observations import next_waypoints_b, normalized_lateral_offset, segment_heading_error
from .rewards import (
    corridor_alignment,
    corridor_margin_penalty,
    heading_alignment,
    mission_complete_bonus,
    segment_forward_velocity,
    timeout_penalty,
    velocity_smoothness,
    waypoint_distance_progress,
    waypoint_reached_bonus,
)
from .terminations import mission_complete, path_deviation, robot_fallen
from .waypoints import WaypointManager, get_waypoint_manager

from isaaclab.envs.mdp import (
    base_ang_vel,
    base_lin_vel,
    flat_orientation_l2,
    is_alive,
    is_terminated_term,
    last_action,
    projected_gravity,
    push_by_setting_velocity,
    randomize_rigid_body_com,
    randomize_rigid_body_material,
    reset_joints_by_scale,
    time_out,
)
