"""2D geometry helpers for waypoint-based running tracks.

Mirrors ``make_running_track.running_track.geometry`` so play-mode track
rendering does not require the separate extension to be installed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class TrackGeometryConfig:
    """Parameters for generating a track centerline and surface mesh."""

    waypoints: np.ndarray | list[tuple[float, float]]
    half_width: float = 1.5
    surface_thickness: float = 0.05
    closed: bool | None = False
    closed_distance_threshold: float = 0.5
    samples_per_segment: int = 32
    sample_spacing: float = 0.25
    miter_limit: float = 4.0
    start_leeway: float = 1.0
    end_leeway: float = 1.0

    def resolve_closed(self, waypoints: np.ndarray) -> bool:
        if self.closed is not None:
            return self.closed
        if waypoints.shape[0] < 3:
            return False
        return float(np.linalg.norm(waypoints[0] - waypoints[-1])) <= self.closed_distance_threshold


def _as_waypoints(waypoints: np.ndarray | list[tuple[float, float]]) -> np.ndarray:
    points = np.asarray(waypoints, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Waypoints must be an array of shape (N, 2).")
    if points.shape[0] < 2:
        raise ValueError("At least two waypoints are required.")
    return points


def _catmull_rom_segment(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    num_samples: int,
) -> np.ndarray:
    if num_samples <= 0:
        return np.empty((0, 2), dtype=np.float64)

    t = np.linspace(0.0, 1.0, num_samples + 1, dtype=np.float64)[1:]
    t2 = t * t
    t3 = t2 * t

    return (
        0.5
        * (
            (2.0 * p1)
            + (-p0 + p2) * t[:, None]
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2[:, None]
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3[:, None]
        )
    )


def sample_catmull_rom_spline(
    waypoints: np.ndarray,
    *,
    closed: bool,
    samples_per_segment: int,
) -> np.ndarray:
    num_waypoints = waypoints.shape[0]

    def control_point(index: int) -> np.ndarray:
        if closed:
            return waypoints[index % num_waypoints]
        return waypoints[max(0, min(index, num_waypoints - 1))]

    segments: list[np.ndarray] = [waypoints[0:1]]
    num_segments = num_waypoints if closed else num_waypoints - 1
    for segment_index in range(num_segments):
        p0 = control_point(segment_index - 1)
        p1 = control_point(segment_index)
        p2 = control_point(segment_index + 1)
        p3 = control_point(segment_index + 2)
        segments.append(_catmull_rom_segment(p0, p1, p2, p3, samples_per_segment))

    return _deduplicate_points(np.vstack(segments))


def _deduplicate_points(points: np.ndarray, *, tolerance: float = 1e-6) -> np.ndarray:
    if points.shape[0] <= 1:
        return points
    keep = [0]
    for index in range(1, points.shape[0]):
        if np.linalg.norm(points[index] - points[keep[-1]]) > tolerance:
            keep.append(index)
    return points[keep]


def resample_polyline_by_arc_length(
    points: np.ndarray,
    *,
    closed: bool,
    spacing: float,
) -> np.ndarray:
    if points.shape[0] < 2:
        return points

    loop = np.vstack([points, points[0:1]]) if closed else points

    segment_vectors = np.diff(loop, axis=0)
    segment_lengths = np.linalg.norm(segment_vectors, axis=1)
    total_length = float(np.sum(segment_lengths))
    if total_length < 1e-8:
        return points[:1]

    num_samples = max(int(math.ceil(total_length / spacing)), 2)
    target_lengths = np.linspace(0.0, total_length, num_samples, dtype=np.float64)
    if closed:
        target_lengths = target_lengths[:-1]

    cumulative = np.zeros(loop.shape[0], dtype=np.float64)
    cumulative[1:] = np.cumsum(segment_lengths)

    resampled: list[np.ndarray] = []
    segment_index = 0
    for target in target_lengths:
        while segment_index < len(segment_lengths) - 1 and cumulative[segment_index + 1] < target:
            segment_index += 1

        segment_start = cumulative[segment_index]
        segment_end = cumulative[segment_index + 1]
        if segment_end - segment_start < 1e-8:
            resampled.append(loop[segment_index].copy())
            continue

        alpha = (target - segment_start) / (segment_end - segment_start)
        resampled.append(loop[segment_index] + alpha * segment_vectors[segment_index])

    return np.asarray(resampled, dtype=np.float64)


def _unit_vector(vector: np.ndarray) -> np.ndarray | None:
    length = float(np.linalg.norm(vector))
    if length < 1e-8:
        return None
    return vector / length


def _left_normal(tangent: np.ndarray) -> np.ndarray:
    return np.array([-tangent[1], tangent[0]], dtype=np.float64)


def _line_intersection(
    origin_a: np.ndarray,
    direction_a: np.ndarray,
    origin_b: np.ndarray,
    direction_b: np.ndarray,
) -> np.ndarray | None:
    determinant = direction_a[0] * direction_b[1] - direction_a[1] * direction_b[0]
    if abs(determinant) < 1e-10:
        return None

    delta = origin_b - origin_a
    parameter = (delta[0] * direction_b[1] - delta[1] * direction_b[0]) / determinant
    return origin_a + parameter * direction_a


def offset_polyline(
    points: np.ndarray,
    *,
    distance: float,
    closed: bool,
    miter_limit: float = 4.0,
) -> np.ndarray:
    num_points = points.shape[0]
    if num_points < 2:
        return points.copy()

    indices = list(range(num_points))
    offset_points: list[np.ndarray] = []
    for index in indices:
        if closed:
            prev_index = (index - 1) % num_points
            next_index = (index + 1) % num_points
        else:
            prev_index = max(index - 1, 0)
            next_index = min(index + 1, num_points - 1)

        incoming = points[index] - points[prev_index]
        outgoing = points[next_index] - points[index]
        incoming_dir = _unit_vector(incoming)
        outgoing_dir = _unit_vector(outgoing)

        if incoming_dir is None and outgoing_dir is None:
            offset_points.append(points[index].copy())
            continue

        if incoming_dir is None:
            normal = _left_normal(outgoing_dir)
            offset_points.append(points[index] + normal * distance)
            continue

        if outgoing_dir is None:
            normal = _left_normal(incoming_dir)
            offset_points.append(points[index] + normal * distance)
            continue

        normal_in = _left_normal(incoming_dir)
        normal_out = _left_normal(outgoing_dir)

        line_a_origin = points[index] + normal_in * distance
        line_b_origin = points[index] + normal_out * distance
        intersection = _line_intersection(line_a_origin, incoming_dir, line_b_origin, outgoing_dir)

        if intersection is None:
            averaged = _unit_vector(normal_in + normal_out)
            if averaged is None:
                averaged = normal_in
            offset_points.append(points[index] + averaged * distance)
            continue

        miter_vector = intersection - points[index]
        miter_length = float(np.linalg.norm(miter_vector))
        if miter_length > abs(distance) * miter_limit:
            averaged = _unit_vector(normal_in + normal_out)
            if averaged is None:
                averaged = normal_in
            offset_points.append(points[index] + averaged * distance)
        else:
            offset_points.append(intersection)

    return np.asarray(offset_points, dtype=np.float64)


def apply_centerline_leeway(
    centerline: np.ndarray,
    *,
    closed: bool,
    start_leeway: float,
    end_leeway: float,
) -> tuple[np.ndarray, bool]:
    if centerline.shape[0] < 2:
        return centerline, closed
    if start_leeway <= 0.0 and end_leeway <= 0.0:
        return centerline, closed

    points = centerline
    extensions: list[np.ndarray] = []

    if start_leeway > 0.0:
        start_forward = _unit_vector(points[1] - points[0])
        if start_forward is not None:
            extensions.append(points[0:1] - start_forward * start_leeway)

    extensions.append(points)

    if end_leeway > 0.0:
        if closed:
            end_forward = _unit_vector(points[0] - points[-1])
        else:
            end_forward = _unit_vector(points[-1] - points[-2])
        if end_forward is not None:
            extensions.append(points[-1:] + end_forward * end_leeway)

    extended = _deduplicate_points(np.vstack(extensions))
    return extended, False


def generate_centerline(cfg: TrackGeometryConfig) -> tuple[np.ndarray, bool]:
    waypoints = _as_waypoints(cfg.waypoints)
    closed = cfg.resolve_closed(waypoints)

    centerline = sample_catmull_rom_spline(
        waypoints,
        closed=closed,
        samples_per_segment=cfg.samples_per_segment,
    )
    centerline = resample_polyline_by_arc_length(
        centerline,
        closed=closed,
        spacing=cfg.sample_spacing,
    )
    centerline, closed = apply_centerline_leeway(
        centerline,
        closed=closed,
        start_leeway=cfg.start_leeway,
        end_leeway=cfg.end_leeway,
    )
    if cfg.start_leeway > 0.0 or cfg.end_leeway > 0.0:
        centerline = resample_polyline_by_arc_length(
            centerline,
            closed=closed,
            spacing=cfg.sample_spacing,
        )
    return centerline, closed


def track_boundary_points(
    centerline: np.ndarray,
    *,
    half_width: float,
    closed: bool,
    miter_limit: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    left = offset_polyline(centerline, distance=half_width, closed=closed, miter_limit=miter_limit)
    right = offset_polyline(centerline, distance=-half_width, closed=closed, miter_limit=miter_limit)
    return left, right


def build_track_surface_mesh(
    left_boundary: np.ndarray,
    right_boundary: np.ndarray,
    *,
    closed: bool,
    thickness: float,
) -> tuple[np.ndarray, np.ndarray]:
    if left_boundary.shape != right_boundary.shape:
        raise ValueError("Left and right boundaries must have the same number of points.")
    if left_boundary.shape[0] < 2:
        raise ValueError("At least two boundary samples are required.")

    num_samples = left_boundary.shape[0]
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []

    for index in range(num_samples):
        left = left_boundary[index]
        right = right_boundary[index]
        vertices.extend(
            [
                (left[0], left[1], 0.0),
                (right[0], right[1], 0.0),
                (left[0], left[1], thickness),
                (right[0], right[1], thickness),
            ]
        )

    def corner_index(sample_index: int, corner: int) -> int:
        return sample_index * 4 + corner

    segment_count = num_samples if closed else num_samples - 1
    for index in range(segment_count):
        next_index = (index + 1) % num_samples
        bottom_left = corner_index(index, 0)
        bottom_right = corner_index(index, 1)
        top_left = corner_index(index, 2)
        top_right = corner_index(index, 3)
        next_bottom_left = corner_index(next_index, 0)
        next_bottom_right = corner_index(next_index, 1)
        next_top_left = corner_index(next_index, 2)
        next_top_right = corner_index(next_index, 3)

        faces.extend(
            [
                (top_left, next_top_left, next_top_right),
                (top_left, next_top_right, top_right),
            ]
        )
        faces.extend(
            [
                (bottom_left, next_bottom_right, next_bottom_left),
                (bottom_left, bottom_right, next_bottom_right),
            ]
        )
        faces.extend(
            [
                (bottom_right, next_bottom_right, next_top_right),
                (bottom_right, next_top_right, top_right),
            ]
        )
        faces.extend(
            [
                (bottom_left, next_top_left, next_bottom_left),
                (bottom_left, top_left, next_top_left),
            ]
        )

    if not closed:
        start_top_left = corner_index(0, 2)
        start_top_right = corner_index(0, 3)
        start_bottom_left = corner_index(0, 0)
        start_bottom_right = corner_index(0, 1)
        faces.extend(
            [
                (start_bottom_left, start_top_left, start_top_right),
                (start_bottom_left, start_top_right, start_bottom_right),
            ]
        )

        end_index = num_samples - 1
        end_top_left = corner_index(end_index, 2)
        end_top_right = corner_index(end_index, 3)
        end_bottom_left = corner_index(end_index, 0)
        end_bottom_right = corner_index(end_index, 1)
        faces.extend(
            [
                (end_bottom_right, end_top_right, end_top_left),
                (end_bottom_right, end_top_left, end_bottom_left),
            ]
        )

    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def build_track_top_collision_mesh(
    left_boundary: np.ndarray,
    right_boundary: np.ndarray,
    *,
    closed: bool,
    thickness: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a thin collision mesh from the top running surface only."""
    if left_boundary.shape != right_boundary.shape:
        raise ValueError("Left and right boundaries must have the same number of points.")
    if left_boundary.shape[0] < 2:
        raise ValueError("At least two boundary samples are required.")

    num_samples = left_boundary.shape[0]
    vertices: list[tuple[float, float, float]] = []
    for index in range(num_samples):
        left = left_boundary[index]
        right = right_boundary[index]
        vertices.append((left[0], left[1], thickness))
        vertices.append((right[0], right[1], thickness))

    faces: list[tuple[int, int, int]] = []
    segment_count = num_samples if closed else num_samples - 1
    for index in range(segment_count):
        next_index = (index + 1) % num_samples
        top_left = index * 2
        top_right = index * 2 + 1
        next_top_left = next_index * 2
        next_top_right = next_index * 2 + 1
        faces.extend(
            [
                (top_left, next_top_left, next_top_right),
                (top_left, next_top_right, top_right),
            ]
        )

    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int32)
