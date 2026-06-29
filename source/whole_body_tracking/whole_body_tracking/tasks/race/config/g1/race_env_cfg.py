"""G1 running race environment configuration.

Resolves asset paths relative to the project root so the task works from any
working directory as long as the package is installed (``pip install -e``).
"""

from __future__ import annotations

import os

from isaaclab.utils import configclass

from whole_body_tracking.robots.g1 import G1_CYLINDER_CFG
from whole_body_tracking.tasks.race.race_env_cfg import RaceEnvCfg, sync_waypoint_debug_vis

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_HERE, "../../../../../../../"))
_ASSETS_DIR = os.path.join(_PROJECT_ROOT, "assets")

LL_POLICY_PATH = os.path.join(_ASSETS_DIR, "policy", "ll_policy", "agent_38500.pt")
TRACKING_POLICY_PATH = os.path.join(_ASSETS_DIR, "policy", "tracking", "walk_run_sprint.pt")

FROZEN_CHAIN_DECIMATION = 4
RACE_CONTROL_FREQ_SCALE = 0.2


@configclass
class G1RaceEnvCfg(RaceEnvCfg):
    """G1-specific waypoint race environment."""

    def __post_init__(self):
        super().__post_init__()

        self.decimation = round(self.decimation / RACE_CONTROL_FREQ_SCALE)
        self.sim.render_interval = self.decimation
        self.rewards.velocity_smoothness.weight *= RACE_CONTROL_FREQ_SCALE
        self.actions.frozen_loco_chain.frozen_chain_decimation = FROZEN_CHAIN_DECIMATION
        assert self.decimation % FROZEN_CHAIN_DECIMATION == 0, (
            f"env decimation {self.decimation} must be divisible by "
            f"frozen_chain_decimation {FROZEN_CHAIN_DECIMATION}"
        )

        self.scene.robot = G1_CYLINDER_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot",
        )

        self.actions.frozen_loco_chain.loco_policy_path = LL_POLICY_PATH
        self.actions.frozen_loco_chain.tracking_checkpoint = TRACKING_POLICY_PATH

        self.num_waypoints = 10


@configclass
class G1RaceEnvCfg_PLAY(G1RaceEnvCfg):
    """Evaluation variant: fewer environments, longer paths, full push DR."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 20.0
        self.num_waypoints = 40
        self.episode_length_s = float(max(60, int(self.num_waypoints * 5.0 / 1.0)))
        self.debug_vis_waypoints = True
        sync_waypoint_debug_vis(self)

        # Full push disturbances from step 0 (training ramps via ramp_push_robot).
        push_xy, push_z, push_rot, push_yaw = 0.3, 0.1, 0.3, 0.5
        self.events.push_robot.params["velocity_range"] = {
            "x": (-push_xy, push_xy),
            "y": (-push_xy, push_xy),
            "z": (-push_z, push_z),
            "roll": (-push_rot, push_rot),
            "pitch": (-push_rot, push_rot),
            "yaw": (-push_yaw, push_yaw),
        }
        self.curriculum.ramp_push_robot = None
        self.curriculum.ramp_path_curvature = None
