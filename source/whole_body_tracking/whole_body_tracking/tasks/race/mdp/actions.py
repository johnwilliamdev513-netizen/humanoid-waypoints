"""Frozen locomotion chain action term for the running race task.

Implements a dual-rate 3-level hierarchy inside a single ActionTerm so
the rest of the env remains a plain ManagerBasedRLEnv:

  Race policy (3-dim velocity cmd, env decimation e.g. 20 → 10 Hz)
    → Frozen AMP locomotion actor  (99-dim obs → 64-dim HL action, 50 Hz)
    → Frozen tracking policy       (160-dim obs → 29-dim joint targets, 50 Hz)
    → Physics (200 Hz)

The race policy updates velocity commands once per RL step.  The frozen AMP
and tracking policies re-infer every ``frozen_chain_decimation`` physics
substeps (default 4 → 50 Hz at sim.dt=0.005), matching their training rate.

The AMP actor is loaded from a skrl ``agent_*.pt`` checkpoint or a TorchScript
export (``exported/policy.pt``).
The tracking policy is loaded via the existing FrozenTracker class.
"""

from __future__ import annotations

import os
from dataclasses import MISSING

import isaaclab.sim as sim_utils
import torch
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
import isaaclab.utils.string as string_utils
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from whole_body_tracking.robots.g1 import G1_ACTION_SCALE
from whole_body_tracking.tasks.locomotion.frozen_amp_actor import load_frozen_amp_actor
from whole_body_tracking.tasks.locomotion.frozen_tracker import FrozenTracker
from .waypoints import WaypointManager


WAYPOINT_VIS_MARKER_CFG = VisualizationMarkersCfg(
    prim_path="/Visuals/Waypoints",
    markers={
        "inactive": sim_utils.SphereCfg(
            radius=0.08,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
        ),
        "active": sim_utils.SphereCfg(
            radius=0.10,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
        ),
    },
)


# ---------------------------------------------------------------------------
# Axis-angle → 6-D rotation (columns of rotation matrix)
# Matches the layout used in amp_env.py._rotvec_to_6d exactly.
# ---------------------------------------------------------------------------

def _rotvec_to_6d(rotvec: torch.Tensor) -> torch.Tensor:
    """Convert axis-angle (N, 3) to 6-D rotation (N, 6) matching tracker training."""
    angle = rotvec.norm(dim=-1, keepdim=True)
    near_zero = angle.squeeze(-1) < 1e-7

    safe_angle = angle.clamp(min=1e-7)
    axis = rotvec / safe_angle

    c = torch.cos(safe_angle)
    s = torch.sin(safe_angle)
    t = 1.0 - c

    x, y, z = axis[:, 0:1], axis[:, 1:2], axis[:, 2:3]

    r00 = t * x * x + c;  r01 = t * x * y - s * z
    r10 = t * x * y + s * z;  r11 = t * y * y + c
    r20 = t * x * z - s * y;  r21 = t * y * z + s * x

    rot6d = torch.cat([r00, r01, r10, r11, r20, r21], dim=-1)

    identity = rot6d.new_zeros(rot6d.shape)
    identity[:, 0] = 1.0
    identity[:, 3] = 1.0
    rot6d[near_zero] = identity[near_zero]
    return rot6d


# ---------------------------------------------------------------------------
# ActionTerm (defined first so ActionTermCfg can reference it directly)
# ---------------------------------------------------------------------------

class FrozenLocoChainAction(ActionTerm):
    """ActionTerm that chains two frozen policies at 50 Hz.

    Receives 3-dim velocity commands from the race policy (10 Hz) and
    internally runs at 50 Hz:
      1. Frozen AMP loco actor  (skrl or TorchScript, 99-dim obs → 64-dim HL action)
      2. Frozen tracker         (rsl_rl checkpoint, 160-dim obs → 29-dim joints)

    ``process_actions`` stores/clamps the velocity command once per RL step.
    ``apply_actions`` re-runs the frozen chain every ``frozen_chain_decimation``
    physics substeps and applies cached joint targets on every substep.
    """

    cfg: FrozenLocoChainActionCfg

    def __init__(self, cfg: FrozenLocoChainActionCfg, env):
        super().__init__(cfg, env)

        robot = env.scene["robot"]
        self._robot = robot
        self._num_envs: int = env.num_envs
        self._device = env.device

        # ------------------------------------------------------------------
        # Load frozen AMP locomotion actor (skrl agent_*.pt or TorchScript)
        # ------------------------------------------------------------------
        loco_path = cfg.loco_policy_path
        if not os.path.isabs(loco_path):
            loco_path = os.path.abspath(loco_path)
        self._amp_actor = load_frozen_amp_actor(loco_path, self._device)

        # ------------------------------------------------------------------
        # Load frozen tracking policy (rsl_rl checkpoint via FrozenTracker)
        # ------------------------------------------------------------------
        tracking_path = cfg.tracking_checkpoint
        if not os.path.isabs(tracking_path):
            tracking_path = os.path.abspath(tracking_path)
        self._frozen_tracker = FrozenTracker(tracking_path, self._device)

        # Decode scales
        self._hl_anchor_pos_scale = cfg.hl_anchor_pos_scale
        self._hl_anchor_rot_scale = cfg.hl_anchor_rot_scale
        self._hl_joint_pos_scale = cfg.hl_joint_pos_scale
        self._hl_joint_vel_scale = cfg.hl_joint_vel_scale

        # Per-joint action scale (matches JointPositionAction + G1_ACTION_SCALE)
        joint_names = robot.data.joint_names
        index_list, _, value_list = string_utils.resolve_matching_names_values(
            G1_ACTION_SCALE, joint_names
        )
        self._joint_scale = torch.ones(len(joint_names), device=self._device)
        self._joint_scale[index_list] = torch.tensor(value_list, device=self._device)

        # Velocity command clamp ranges (N, 3) — broadcast per env
        vx_lo, vx_hi = cfg.vx_range
        vy_lo, vy_hi = cfg.vy_range
        wz_lo, wz_hi = cfg.wz_range
        self._vel_lo = torch.tensor([vx_lo, vy_lo, wz_lo], device=self._device)
        self._vel_hi = torch.tensor([vx_hi, vy_hi, wz_hi], device=self._device)

        # Persistent buffers
        self._raw_vel_cmd = torch.zeros((self._num_envs, 3), device=self._device)
        self._processed_vel_cmd = torch.zeros((self._num_envs, 3), device=self._device)
        self._last_joint_action = torch.zeros(
            (self._num_envs, self._frozen_tracker.num_actions), device=self._device
        )
        self._cached_joint_targets = robot.data.default_joint_pos.clone()
        self._physics_step_counter = 0

        # ------------------------------------------------------------------
        # Waypoint navigation manager (obs / reward / termination terms)
        # ------------------------------------------------------------------
        env._waypoint_manager = WaypointManager(env)
        self._waypoint_manager = env._waypoint_manager
        env._curriculum_max_turn_deg = env.cfg.max_turn_angle_deg

        env_decimation = env.cfg.decimation
        chain_decimation = cfg.frozen_chain_decimation
        print(
            f"[FrozenLocoChainAction] Ready — "
            f"AMP actor: {loco_path}\n"
            f"  Tracker:  {tracking_path}  "
            f"({self._frozen_tracker.num_obs}-dim obs, "
            f"{self._frozen_tracker.num_actions}-dim act)\n"
            f"  Rates: race env decimation={env_decimation}, "
            f"frozen chain decimation={chain_decimation} "
            f"({env_decimation // chain_decimation} chain updates per RL step)\n"
            f"  Waypoints: num={env.cfg.num_waypoints}, "
            f"spacing={env.cfg.waypoint_spacing_range}, "
            f"lookahead={env.cfg.lookahead_obs_count}"
        )

    # ------------------------------------------------------------------
    # ActionTerm interface
    # ------------------------------------------------------------------

    @property
    def action_dim(self) -> int:
        return 3  # vx, vy, ω_z

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_vel_cmd

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_vel_cmd

    def process_actions(self, actions: torch.Tensor) -> None:
        """Clamp and store velocity commands (race-policy rate)."""
        self._raw_vel_cmd[:] = actions
        self._processed_vel_cmd[:] = actions.clamp(
            self._vel_lo, self._vel_hi
        )

    def apply_actions(self) -> None:
        """Run frozen chain on schedule and apply joint targets every substep."""
        if self._physics_step_counter % self.cfg.frozen_chain_decimation == 0:
            self._update_frozen_chain()
            self._physics_step_counter = 0
        self._robot.set_joint_position_target(self._cached_joint_targets)
        self._physics_step_counter += 1

    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset per-env buffers on episode reset."""
        self._raw_vel_cmd[env_ids] = 0.0
        self._processed_vel_cmd[env_ids] = 0.0
        self._last_joint_action[env_ids] = 0.0
        self._cached_joint_targets[env_ids] = self._robot.data.default_joint_pos[env_ids]
        self._physics_step_counter = 0
        self._update_frozen_chain()

    def _update_frozen_chain(self) -> None:
        """Run AMP + tracker and cache processed joint position targets."""
        robot = self._robot

        with torch.inference_mode():
            joint_pos_rel = robot.data.joint_pos - robot.data.default_joint_pos
            joint_vel_rel = robot.data.joint_vel - robot.data.default_joint_vel
            amp_obs = torch.cat(
                [
                    robot.data.root_lin_vel_b,      # 3
                    robot.data.root_ang_vel_b,       # 3
                    robot.data.projected_gravity_b,  # 3
                    self._processed_vel_cmd,         # 3
                    joint_pos_rel,                   # 29
                    joint_vel_rel,                   # 29
                    self._last_joint_action,         # 29
                ],
                dim=-1,
            )  # (N, 99)

            hl_action = self._amp_actor.act(amp_obs).clamp(-2.5, 2.5)  # (N, 64)

            anchor_pos_b = hl_action[:, 0:3] * self._hl_anchor_pos_scale
            anchor_ori_6d = _rotvec_to_6d(hl_action[:, 3:6] * self._hl_anchor_rot_scale)
            ref_jpos = robot.data.default_joint_pos + self._hl_joint_pos_scale * hl_action[:, 6:35]
            ref_jvel = self._hl_joint_vel_scale * hl_action[:, 35:64]

            tracker_obs = torch.cat(
                [
                    ref_jpos,                          # 29
                    ref_jvel,                          # 29
                    anchor_pos_b,                      # 3
                    anchor_ori_6d,                     # 6
                    robot.data.root_lin_vel_b,         # 3
                    robot.data.root_ang_vel_b,         # 3
                    joint_pos_rel,                     # 29
                    robot.data.joint_vel,              # 29
                    self._last_joint_action,           # 29
                ],
                dim=-1,
            )  # (N, 160)

            raw_tracker_action = self._frozen_tracker.act(tracker_obs)  # (N, 29)

        self._last_joint_action.copy_(raw_tracker_action)
        self._cached_joint_targets = (
            robot.data.default_joint_pos + self._joint_scale.unsqueeze(0) * raw_tracker_action
        )

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "_waypoint_visualizer"):
                self._waypoint_visualizer = VisualizationMarkers(WAYPOINT_VIS_MARKER_CFG)
            self._waypoint_visualizer.set_visibility(True)
        elif hasattr(self, "_waypoint_visualizer"):
            self._waypoint_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        del event
        if not self._robot.is_initialized:
            return

        manager = self._waypoint_manager
        manager.update(self._env)

        num_envs = self._num_envs
        n_wp_max = int(manager.num_waypoints.max().item())
        if n_wp_max <= 0:
            return

        z = getattr(self._env.cfg, "waypoint_vis_height", 0.15)
        origins = self._env.scene.env_origins

        wp_idx = torch.arange(n_wp_max, device=self._device).unsqueeze(0)
        valid = wp_idx < manager.num_waypoints.unsqueeze(1)

        target_idx = torch.minimum(manager.target_idx, manager.num_waypoints - 1).clamp(min=0)
        marker_indices = ((wp_idx == target_idx.unsqueeze(1)) & valid).long()

        translations = torch.zeros(num_envs, n_wp_max, 3, device=self._device)
        translations[:, :, 0] = manager.positions[:, :n_wp_max, 0] + origins[:, 0:1]
        translations[:, :, 1] = manager.positions[:, :n_wp_max, 1] + origins[:, 1:2]
        translations[:, :, 2] = z + origins[:, 2:3]

        valid_flat = valid.reshape(-1)
        self._waypoint_visualizer.visualize(
            translations=translations.reshape(-1, 3)[valid_flat],
            marker_indices=marker_indices.reshape(-1)[valid_flat],
        )


# ---------------------------------------------------------------------------
# ActionTermCfg (defined after ActionTerm so class_type can be set inline)
# ---------------------------------------------------------------------------

@configclass
class FrozenLocoChainActionCfg(ActionTermCfg):
    """Configuration for FrozenLocoChainAction.

    The action input is a 3-dim velocity command (vx, vy, ω_z).
    Both frozen policy paths may be absolute or relative to the CWD at launch.
    """

    class_type: type[ActionTerm] = FrozenLocoChainAction

    # Path to skrl AMP checkpoint (agent_*.pt) or TorchScript export (policy.pt).
    loco_policy_path: str = MISSING

    # Path to the rsl_rl tracking checkpoint (.pt).
    tracking_checkpoint: str = MISSING

    # Name of the anchor body used by the tracker (must match training config).
    tracker_anchor_body_name: str = "torso_link"

    # HL action decode scales (must match amp_env_cfg.py values).
    hl_anchor_pos_scale: float = 0.2
    hl_anchor_rot_scale: float = 0.5
    hl_joint_pos_scale: float = 0.2
    hl_joint_vel_scale: float = 0.5

    # Physics substeps between AMP+tracker inferences (4 → 50 Hz at sim.dt=0.005).
    frozen_chain_decimation: int = 4

    # Velocity command clamp range applied before feeding the AMP actor.
    vx_range: tuple[float, float] = (-1.0, 3.0)
    vy_range: tuple[float, float] = (-0.5, 0.5)
    wz_range: tuple[float, float] = (-2.0, 2.0)
