"""Robot-agnostic base configuration for the running race task.

The robot asset and frozen policy paths must be provided by a robot-specific
subclass (e.g. G1RaceEnvCfg).

Scene layout
------------
- Flat ground plane
- G1 robot (set by subclass)
- Distant + dome lights
- Contact sensor on all robot bodies

Policy hierarchy (inside FrozenLocoChainAction)
------------------------------------------------
Race policy (3-dim velocity cmd, 10 Hz on G1)
  → Frozen AMP loco actor  (skrl or TorchScript, 99-dim → 64-dim, 50 Hz)
  → Frozen tracker         (rsl_rl .pt, 160-dim → 29-dim joints, 50 Hz)
  → Physics @ 200 Hz
"""

from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import whole_body_tracking.tasks.race.mdp as mdp


def sync_waypoint_debug_vis(cfg: RaceEnvCfg) -> None:
    """Enable action-term debug vis when waypoint markers are requested."""
    if cfg.debug_vis_waypoints:
        cfg.actions.frozen_loco_chain.debug_vis = True


##
# Scene definition
##


@configclass
class RaceSceneCfg(InteractiveSceneCfg):
    """Scene for the waypoint race task."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )

    robot: ArticulationCfg = MISSING

    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(color=(0.13, 0.13, 0.13), intensity=1000.0),
    )

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
        force_threshold=10.0,
        debug_vis=False,
    )


##
# MDP settings
##


@configclass
class ActionsCfg:
    """Action specifications: frozen 2-level policy chain receiving 3-dim velocity cmds."""

    frozen_loco_chain = mdp.FrozenLocoChainActionCfg(
        asset_name="robot",
        loco_policy_path=MISSING,
        tracking_checkpoint=MISSING,
        frozen_chain_decimation=4,
        vx_range=(0.0, 2.0),
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the race policy."""

    @configclass
    class PolicyCfg(ObsGroup):
        """20-dim policy observations (race-policy input).

        Breakdown:
          next_waypoints_b        6  (3 lookahead × 2-D body-frame XY)
          base_lin_vel            3
          base_ang_vel            3
          projected_gravity       3
          actions                 3
          segment_heading_error   1  (signed yaw error to segment, rad)
          normalized_lateral_offset 1 (lateral offset / corridor_half_width)
        """

        next_waypoints_b = ObsTerm(func=mdp.next_waypoints_b)

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05)
        )

        actions = ObsTerm(func=mdp.last_action)

        segment_heading_error = ObsTerm(
            func=mdp.segment_heading_error, noise=Unoise(n_min=-0.05, n_max=0.05)
        )
        normalized_lateral_offset = ObsTerm(
            func=mdp.normalized_lateral_offset, noise=Unoise(n_min=-0.05, n_max=0.05)
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Same obs without noise for the critic."""

        next_waypoints_b = ObsTerm(func=mdp.next_waypoints_b)
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        actions = ObsTerm(func=mdp.last_action)
        segment_heading_error = ObsTerm(func=mdp.segment_heading_error)
        normalized_lateral_offset = ObsTerm(func=mdp.normalized_lateral_offset)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    """Domain randomisation and reset events."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.4, 1.4),
            "dynamic_friction_range": (0.4, 1.2),
            "restitution_range": (0.0, 0.3),
            "num_buckets": 64,
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "com_range": {"x": (-0.02, 0.02), "y": (-0.04, 0.04), "z": (-0.04, 0.04)},
        },
    )

    sample_waypoint_path = EventTerm(
        func=mdp.sample_waypoint_path,
        mode="reset",
    )
    reset_robot_at_path_start = EventTerm(
        func=mdp.reset_robot_at_path_start,
        mode="reset",
        params={
            "pose_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "yaw": (-0.05, 0.05)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
            "spawn_height": 0.76,
        },
    )
    reset_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.8, 1.2), "velocity_range": (0.0, 0.0)},
    )

    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(8.0, 20.0),
        params={
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            }
        },
    )


@configclass
class RewardsCfg:
    """Reward terms for the waypoint race MDP."""

    waypoint_distance_progress = RewTerm(
        func=mdp.waypoint_distance_progress,
        weight=5.0,
    )
    segment_forward_velocity = RewTerm(
        func=mdp.segment_forward_velocity,
        weight=1.25,
        # Wider gate: at 0.7 m offset reward is exp(-1)=0.37 instead of exp(-4)=0.02
        # with the old std=0.35.  The policy still gets gradient when off-center.
        params={"lateral_std": 0.70},
    )
    corridor_alignment = RewTerm(
        func=mdp.corridor_alignment,
        weight=3.5,
        # Wider Gaussian keeps the gradient alive further from centerline.
        # At 0.5 m offset: old exp(-1.0)=0.37, new exp(-0.31)=0.74.
        params={"std": 0.9},
    )
    corridor_margin_penalty = RewTerm(
        func=mdp.corridor_margin_penalty,
        weight=-1.5,
        params={"margin": 0.5},
    )
    heading_alignment = RewTerm(
        func=mdp.heading_alignment,
        # Penalise yaw misalignment with the active segment; complements
        # corridor_alignment which is purely position-based.
        weight=-0.3,
    )
    waypoint_reached_bonus = RewTerm(
        func=mdp.waypoint_reached_bonus,
        weight=10.0,
    )
    mission_complete_bonus = RewTerm(
        func=mdp.mission_complete_bonus,
        weight=50.0,
    )
    velocity_smoothness = RewTerm(
        func=mdp.velocity_smoothness,
        weight=-0.01,
    )
    flat_orientation_l2 = RewTerm(
        func=mdp.flat_orientation_l2,
        weight=-0.5,
    )
    time_penalty = RewTerm(
        func=mdp.is_alive,
        weight=-0.05,
    )
    fall_penalty = RewTerm(
        func=mdp.is_terminated_term,
        weight=-10.0,
        params={"term_keys": ["robot_fallen"]},
    )
    timeout_penalty = RewTerm(
        func=mdp.timeout_penalty,
        weight=-5.0,
    )
    deviation_penalty = RewTerm(
        func=mdp.is_terminated_term,
        weight=-5.0,
        params={"term_keys": ["path_deviation"]},
    )


@configclass
class TerminationsCfg:
    """Termination terms for the waypoint race MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    mission_complete = DoneTerm(func=mdp.mission_complete, time_out=True)
    robot_fallen = DoneTerm(
        func=mdp.robot_fallen,
        params={"min_height": 0.45, "max_tilt_angle": 0.78},
    )
    path_deviation = DoneTerm(func=mdp.path_deviation)


@configclass
class CurriculumCfg:
    """Training curriculum for the race task.

    Timing reference (4096 envs, 24 steps/env → 24 common_step_counter ticks/iter):
      250 iter → step  6 000
      500 iter → step 12 000  (ramp_push_robot finishes)
      ramp_steps=12000 → ~500 iterations for curvature to reach final value
    """

    ramp_push_robot = CurrTerm(
        func=mdp.ramp_push_robot,
        params={
            # Start at iteration ~250, ramp over ~500 iterations.
            "start_step": 6000,
            "ramp_steps": 12000,
            "final_xy": 0.3,
            "final_z": 0.1,
            "final_rot": 0.3,
            "final_yaw": 0.5,
        },
    )
    ramp_path_curvature = CurrTerm(
        func=mdp.ramp_path_curvature,
        params={
            "initial_deg": 25.0,
            "final_deg": 180.0,
            # Don't consider ramping before iteration ~250.
            "min_freeze_steps": 6000,
            # Ramp over ~500 iterations.
            "ramp_steps": 12000,
            # Only ramp when path_deviation termination rate is below 35 %,
            # i.e. the robot completes 65 %+ of episodes without deviation.
            "deviation_gate": 0.35,
        },
    )


##
# Environment configuration
##


@configclass
class RaceEnvCfg(ManagerBasedRLEnvCfg):
    """Base configuration for the waypoint running race task."""

    scene: RaceSceneCfg = RaceSceneCfg(num_envs=256, env_spacing=20.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    num_waypoints: int = 10
    waypoint_max_count: int = 64
    waypoint_spacing_range: tuple[float, float] = (1.5, 5.0)
    waypoint_reach_radius: float = 1.0
    path_corridor_half_width: float = 1.5
    lookahead_obs_count: int = 3
    max_turn_angle_deg: float = 60.0
    debug_vis_waypoints: bool = False
    waypoint_vis_height: float = 0.15

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 60.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.viewer.eye = (8.0, 8.0, 6.0)
        self.viewer.lookat = (0.0, 0.0, 0.5)
        self.viewer.origin_type = "env"
        self.viewer.env_index = 0
        sync_waypoint_debug_vis(self)
