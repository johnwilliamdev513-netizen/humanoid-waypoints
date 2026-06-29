"""Play-only smooth-path track mesh rendering for the race task."""

from __future__ import annotations

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.sim.schemas import define_collision_properties
from isaaclab.sim.utils import bind_visual_material, create_prim, get_current_stage
from pxr import UsdPhysics

from .running_track_geometry import (
    TrackGeometryConfig,
    build_track_surface_mesh,
    generate_centerline,
    track_boundary_points,
)
from .waypoints import get_waypoint_manager

TRACK_VIS_ROOT = "/World/TrackVisuals"
TRACK_MATERIAL = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0))
COLLISION_PROPS = sim_utils.CollisionPropertiesCfg()


def _track_root_path(env_id: int) -> str:
    return f"{TRACK_VIS_ROOT}/env_{env_id}"


def _ensure_track_vis_root(stage) -> None:
    if not stage.GetPrimAtPath(TRACK_VIS_ROOT).IsValid():
        create_prim(TRACK_VIS_ROOT, prim_type="Xform", stage=stage)


def _delete_track_if_exists(env_id: int, stage) -> None:
    track_root = _track_root_path(env_id)
    if stage.GetPrimAtPath(track_root).IsValid():
        sim_utils.delete_prim(track_root, stage=stage)


def _spawn_track_mesh(
    prim_path: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    stage,
) -> None:
    """Spawn one static track mesh with visual material and collision (make_running_track style)."""
    create_prim(prim_path, prim_type="Xform", stage=stage)

    geom_prim_path = f"{prim_path}/geometry"
    mesh_prim_path = f"{geom_prim_path}/mesh"

    mesh_prim = create_prim(
        mesh_prim_path,
        prim_type="Mesh",
        attributes={
            "points": vertices,
            "faceVertexIndices": faces.flatten(),
            "faceVertexCounts": np.asarray([3] * len(faces)),
            "subdivisionScheme": "bilinear",
        },
        stage=stage,
    )

    UsdPhysics.CollisionAPI.Apply(mesh_prim)
    mesh_collision_api = UsdPhysics.MeshCollisionAPI.Apply(mesh_prim)
    mesh_collision_api.GetApproximationAttr().Set("none")
    define_collision_properties(mesh_prim_path, COLLISION_PROPS, stage=stage)

    material_path = f"{geom_prim_path}/material"
    TRACK_MATERIAL.func(material_path, TRACK_MATERIAL)
    bind_visual_material(mesh_prim_path, material_path, stage=stage)


def build_track_mesh_from_waypoints(
    waypoints: np.ndarray,
    *,
    half_width: float,
    surface_thickness: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build track surface vertices and faces in env-local coordinates."""
    cfg = TrackGeometryConfig(
        waypoints=waypoints,
        half_width=half_width,
        surface_thickness=surface_thickness,
        closed=False,
    )
    centerline, closed = generate_centerline(cfg)
    left_boundary, right_boundary = track_boundary_points(
        centerline,
        half_width=cfg.half_width,
        closed=closed,
        miter_limit=cfg.miter_limit,
    )
    return build_track_surface_mesh(
        left_boundary,
        right_boundary,
        closed=closed,
        thickness=cfg.surface_thickness,
    )


class WaypointTrackRenderer:
    """Spawns collidable track meshes from sampled waypoints (play-only)."""

    def __init__(self, env: ManagerBasedRLEnv) -> None:
        self._env = env

    def update_tracks(self, env_ids: torch.Tensor) -> None:
        """Rebuild track meshes for the given environments."""
        manager = get_waypoint_manager(self._env)
        cfg = self._env.cfg
        stage = get_current_stage()
        thickness = cfg.track_surface_thickness

        if isinstance(env_ids, torch.Tensor):
            env_id_list = env_ids.detach().cpu().tolist()
        else:
            env_id_list = list(env_ids)

        for env_id in env_id_list:
            n_wp = int(manager.num_waypoints[env_id].item())
            if n_wp < 2:
                continue

            waypoints = manager.positions[env_id, :n_wp].detach().cpu().numpy()
            vertices, faces = build_track_mesh_from_waypoints(
                waypoints,
                half_width=cfg.path_corridor_half_width,
                surface_thickness=thickness,
            )

            # Meshes live outside /World/envs/* so env cloning does not replicate them.
            # Geometry places the running surface at local z=thickness; shift down so the
            # top face is flush with the ground plane (z=0) where the policy expects contact.
            origin = self._env.scene.env_origins[env_id].detach().cpu().numpy()
            vertices_world = vertices.copy()
            vertices_world[:, 0] += origin[0]
            vertices_world[:, 1] += origin[1]
            vertices_world[:, 2] += origin[2] - thickness

            track_root = _track_root_path(env_id)
            _ensure_track_vis_root(stage)
            _delete_track_if_exists(env_id, stage)
            _spawn_track_mesh(f"{track_root}/Surface", vertices_world, faces, stage=stage)

        sim_utils.update_stage()


def get_waypoint_track_renderer(env: ManagerBasedRLEnv) -> WaypointTrackRenderer:
    """Return the env-attached track renderer, creating it on first use."""
    renderer = getattr(env, "_waypoint_track_renderer", None)
    if renderer is None:
        renderer = WaypointTrackRenderer(env)
        env._waypoint_track_renderer = renderer
    return renderer
