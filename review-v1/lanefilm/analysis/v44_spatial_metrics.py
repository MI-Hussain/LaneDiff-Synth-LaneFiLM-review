"""Auditable metrics for LaneDiff-Synth Spatial V4.4.

The benchmark trajectory is parameterized by normalized arc length, not time.
Consequently this module intentionally exposes no velocity, acceleration, jerk,
time-to-collision, or dynamic-feasibility metric.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SpatialThresholds:
    endpoint_error_m: float = 3.0
    collision_fraction: float = 0.0
    offroad_fraction: float = 0.05
    mean_lane_deviation_m: float = 2.0
    final_target_waypoints: int = 8
    target_lane_fraction: float = 1.0
    turn_discontinuity_p95_rad: float = 0.5


def metric_definition(thresholds: SpatialThresholds | None = None) -> dict[str, Any]:
    thresholds = thresholds or SpatialThresholds()
    return {
        "benchmark": "LaneDiff-Synth-Spatial-v4.4",
        "trajectory_parameterization": "normalized_arc_length",
        "temporal_semantics": "none",
        "primary_binary_metric": "strict_success",
        "strict_success_definition": (
            "endpoint_valid AND collision_free AND road_contained AND "
            "lane_adherent AND route_correct AND continuity_valid"
        ),
        "collision": (
            "swept full ego rectangle against present-state actor rectangles/circles; "
            "trajectory is densified to at most 0.20 m spacing"
        ),
        "road_containment": (
            "fraction of densified trajectory centers outside the union of lane polygons; "
            "the ego footprint is not used because synthetic lane polylines terminate at "
            "the start and goal"
        ),
        "route_correctness": (
            "all final N waypoint centers lie inside the target-lane centerline corridor; "
            "the corridor radius is half the recorded lane width and therefore forms a "
            "natural cap at each centerline terminal"
        ),
        "continuity": "95th percentile absolute heading change between adjacent segments",
        "reported_imitation_metrics": ["ade_m", "fde_m"],
        "excluded_metrics": [
            "velocity", "acceleration", "jerk", "time_to_collision", "dynamic_feasibility"
        ],
        "thresholds": asdict(thresholds),
    }


def _polyline_min_distances(points: np.ndarray, centerline: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    centerline = np.asarray(centerline, dtype=float)
    if points.ndim != 2 or points.shape[1] < 2:
        return np.empty(0, dtype=float)
    if centerline.ndim != 2 or centerline.shape[1] < 2 or len(centerline) < 2:
        return np.full(len(points), np.inf, dtype=float)
    points, centerline = points[:, :2], centerline[:, :2]
    a, b = centerline[:-1], centerline[1:]
    segment = b - a
    denom = np.maximum(np.sum(segment * segment, axis=1), 1e-12)
    delta = points[:, None, :] - a[None, :, :]
    alpha = np.clip(np.sum(delta * segment[None, :, :], axis=2) / denom[None, :], 0.0, 1.0)
    projection = a[None, :, :] + alpha[:, :, None] * segment[None, :, :]
    return np.linalg.norm(points[:, None, :] - projection, axis=2).min(axis=1)


def _lane_polygon(lane: dict[str, Any]) -> np.ndarray | None:
    left = np.asarray(lane.get("left_boundary", []), dtype=float)
    right = np.asarray(lane.get("right_boundary", []), dtype=float)
    if (
        left.ndim != 2 or right.ndim != 2 or left.shape[1] < 2 or right.shape[1] < 2
        or len(left) < 2 or len(right) < 2
    ):
        return None
    polygon = np.vstack([right[:, :2], left[::-1, :2]])
    return polygon if np.isfinite(polygon).all() else None


def _points_in_polygon(points: np.ndarray, polygon: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    points = np.asarray(points, dtype=float)[:, :2]
    polygon = np.asarray(polygon, dtype=float)[:, :2]
    if len(polygon) < 3:
        return np.zeros(len(points), dtype=bool)
    a, b = polygon, np.roll(polygon, -1, axis=0)
    edge = b - a
    denom = np.maximum(np.sum(edge * edge, axis=1), 1e-12)
    delta = points[:, None, :] - a[None, :, :]
    alpha = np.clip(np.sum(delta * edge[None, :, :], axis=2) / denom[None, :], 0.0, 1.0)
    projection = a[None, :, :] + alpha[:, :, None] * edge[None, :, :]
    boundary = (np.linalg.norm(points[:, None, :] - projection, axis=2) <= eps).any(axis=1)
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    for i in range(len(polygon)):
        j = (i - 1) % len(polygon)
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        crossing = ((yi > y) != (yj > y)) & (
            x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi
        )
        inside ^= crossing
    return inside | boundary


def _lane_support(points: np.ndarray, lane: dict[str, Any], default_width: float) -> np.ndarray:
    polygon = _lane_polygon(lane)
    if polygon is not None:
        return _points_in_polygon(points, polygon)
    centerline = np.asarray(lane.get("centerline", []), dtype=float)
    width = float(lane.get("width", lane.get("lane_width", default_width)))
    return _polyline_min_distances(points, centerline) <= width * 0.5 + 1e-6


def _densify(path: np.ndarray, spacing_m: float = 0.20) -> np.ndarray:
    path = np.asarray(path, dtype=float)[:, :2]
    if len(path) < 2:
        return path.copy()
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    keep = np.r_[True, np.diff(distance) > 1e-9]
    path, distance = path[keep], distance[keep]
    if len(path) < 2 or distance[-1] <= 1e-9:
        return path.copy()
    query = np.linspace(0.0, distance[-1], max(2, int(math.ceil(distance[-1] / spacing_m)) + 1))
    return np.stack([
        np.interp(query, distance, path[:, 0]),
        np.interp(query, distance, path[:, 1]),
    ], axis=1)


def _path_headings(path: np.ndarray) -> np.ndarray:
    if len(path) < 2:
        return np.zeros(len(path), dtype=float)
    tangent = np.gradient(path, axis=0)
    return np.arctan2(tangent[:, 1], tangent[:, 0])


def _rectangle(center: np.ndarray, heading: float, length: float, width: float) -> np.ndarray:
    c, s = math.cos(float(heading)), math.sin(float(heading))
    rotation = np.asarray([[c, -s], [s, c]], dtype=float)
    local = np.asarray([
        [length / 2.0, width / 2.0], [length / 2.0, -width / 2.0],
        [-length / 2.0, -width / 2.0], [-length / 2.0, width / 2.0],
    ])
    return local @ rotation.T + np.asarray(center, dtype=float)


def _rectangles_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    for polygon in (a, b):
        for i in range(2):
            edge = polygon[(i + 1) % 4] - polygon[i]
            axis = np.asarray([-edge[1], edge[0]], dtype=float)
            axis /= max(float(np.linalg.norm(axis)), 1e-12)
            projection_a, projection_b = a @ axis, b @ axis
            if projection_a.max() < projection_b.min() or projection_b.max() < projection_a.min():
                return False
    return True


def _actor_rectangle(actor: dict[str, Any]) -> np.ndarray | None:
    if "x" not in actor or "y" not in actor:
        return None
    yaw = actor.get("yaw_rad")
    if yaw is None:
        yaw = math.radians(float(actor.get("yaw_deg", 0.0)))
    return _rectangle(
        np.asarray([actor["x"], actor["y"]], dtype=float),
        float(yaw),
        float(actor.get("length", 4.8)),
        float(actor.get("width", 2.0)),
    )


def _circle_rectangle_overlap(center: np.ndarray, radius: float, rectangle: np.ndarray) -> bool:
    origin = rectangle.mean(axis=0)
    x_axis = rectangle[0] - rectangle[3]
    y_axis = rectangle[0] - rectangle[1]
    half_length = np.linalg.norm(x_axis) * 0.5
    half_width = np.linalg.norm(y_axis) * 0.5
    x_axis /= max(float(np.linalg.norm(x_axis)), 1e-12)
    y_axis /= max(float(np.linalg.norm(y_axis)), 1e-12)
    local = np.asarray([(center - origin) @ x_axis, (center - origin) @ y_axis])
    outside = np.maximum(np.abs(local) - np.asarray([half_length, half_width]), 0.0)
    return float(np.linalg.norm(outside)) <= float(radius)


def swept_collision_fraction(path: np.ndarray, scenario: dict[str, Any]) -> float:
    dense = _densify(path)
    if len(dense) == 0:
        return 1.0
    headings = _path_headings(dense)
    footprint = scenario.get("ego_footprint_m", {}) or {}
    length = float(footprint.get("length", 4.5))
    width = float(footprint.get("width", 2.0))
    margin = float(scenario.get("spatial_actor_margin_m", 0.20))
    actor_rectangles = []
    for collection in ("static_obstacles", "dynamic_obstacles"):
        for actor in scenario.get(collection, []) or []:
            rectangle = _actor_rectangle(actor)
            if rectangle is not None:
                actor_rectangles.append(rectangle)
    pedestrians = [
        (np.asarray([actor["x"], actor["y"]], dtype=float), float(actor.get("radius", 0.45)))
        for actor in scenario.get("pedestrians", []) or []
        if "x" in actor and "y" in actor
    ]
    collisions = []
    for point, heading in zip(dense, headings):
        ego = _rectangle(point, heading, length + 2.0 * margin, width + 2.0 * margin)
        hit = any(_rectangles_overlap(ego, actor) for actor in actor_rectangles)
        if not hit:
            hit = any(_circle_rectangle_overlap(center, radius, ego) for center, radius in pedestrians)
        collisions.append(hit)
    return float(np.mean(collisions))


def center_offroad_fraction(path: np.ndarray, scenario: dict[str, Any]) -> float:
    dense = _densify(path)
    if len(dense) == 0:
        return 1.0
    lanes = scenario.get("lanes", []) or []
    default_width = float(scenario.get("lane_width", 3.5))
    supported = np.zeros(len(dense), dtype=bool)
    for lane in lanes:
        supported |= _lane_support(dense, lane, default_width)
    return float(np.mean(~supported))


def mean_lane_deviation(path: np.ndarray, lanes: list[dict[str, Any]]) -> float:
    if len(path) == 0:
        return float("inf")
    distances = []
    for lane in lanes:
        centerline = np.asarray(lane.get("centerline", []), dtype=float)
        if centerline.ndim == 2 and centerline.shape[1] >= 2 and len(centerline) >= 2:
            distances.append(_polyline_min_distances(path, centerline))
    return float(np.stack(distances).min(axis=0).mean()) if distances else float("inf")


def final_target_lane_fraction(path: np.ndarray, scenario: dict[str, Any], final_n: int = 8) -> float:
    lanes = scenario.get("lanes", []) or []
    target_id = int(scenario.get("target_lane_id", -10**9))
    target = next((lane for lane in lanes if int(lane.get("lane_id", -10**8)) == target_id), None)
    if target is None or len(path) == 0:
        return 0.0
    points = np.asarray(path, dtype=float)[-min(int(final_n), len(path)):]
    centerline = np.asarray(target.get("centerline", []), dtype=float)
    default_width = float(scenario.get("lane_width", 3.5))
    width = float(target.get("width", target.get("lane_width", default_width)))
    support = _polyline_min_distances(points, centerline) <= width * 0.5 + 1e-6
    return float(np.mean(support))


def heading_change_metrics(path: np.ndarray, trim: int = 3) -> tuple[float, float]:
    path = np.asarray(path, dtype=float)
    if len(path) < 3:
        return float("inf"), float("inf")
    step = np.linalg.norm(np.diff(path, axis=0), axis=1)
    path = path[np.r_[True, step > 1e-3]]
    if len(path) < 3:
        return float("inf"), float("inf")
    segment = np.diff(path, axis=0)
    heading = np.arctan2(segment[:, 1], segment[:, 0])
    change = np.abs(np.arctan2(np.sin(np.diff(heading)), np.cos(np.diff(heading))))
    if len(change) > 2 * trim:
        change = change[trim:-trim]
    if len(change) == 0:
        return float("inf"), float("inf")
    return float(change.mean()), float(np.percentile(change, 95))


def compute_spatial_metrics(
    prediction: np.ndarray,
    expert: np.ndarray,
    scenario: dict[str, Any],
    thresholds: SpatialThresholds | None = None,
) -> dict[str, float | int]:
    thresholds = thresholds or SpatialThresholds()
    prediction = np.asarray(prediction, dtype=float)
    expert = np.asarray(expert, dtype=float)
    if prediction.ndim != 2 or prediction.shape[1] < 2 or len(prediction) == 0:
        raise ValueError("prediction must have shape (H, 2) with H > 0")
    if expert.ndim != 2 or expert.shape[1] < 2 or len(expert) == 0:
        raise ValueError("expert must have shape (H, 2) with H > 0")
    if not np.isfinite(prediction).all():
        raise ValueError("prediction contains non-finite coordinates")
    n = min(len(prediction), len(expert))
    ade = float(np.linalg.norm(prediction[:n, :2] - expert[:n, :2], axis=1).mean())
    goal = np.asarray(scenario.get("goal", expert[-1]), dtype=float)[:2]
    fde = float(np.linalg.norm(prediction[-1, :2] - goal))
    collision = swept_collision_fraction(prediction, scenario)
    offroad = center_offroad_fraction(prediction, scenario)
    lane_deviation = mean_lane_deviation(prediction, scenario.get("lanes", []) or [])
    target_fraction = final_target_lane_fraction(
        prediction, scenario, thresholds.final_target_waypoints
    )
    heading_mean, turn_p95 = heading_change_metrics(prediction)
    component = {
        "endpoint_valid": int(fde <= thresholds.endpoint_error_m),
        "collision_free": int(collision <= thresholds.collision_fraction),
        "road_contained": int(offroad <= thresholds.offroad_fraction),
        "lane_adherent": int(lane_deviation <= thresholds.mean_lane_deviation_m),
        "route_correct": int(target_fraction >= thresholds.target_lane_fraction),
        "continuity_valid": int(turn_p95 <= thresholds.turn_discontinuity_p95_rad),
    }
    strict_success = int(all(component.values()))
    return {
        "strict_success": strict_success,
        **component,
        "ade_m": ade,
        "fde_m": fde,
        "full_footprint_collision_fraction": collision,
        "center_offroad_fraction": offroad,
        "mean_lane_deviation_m": lane_deviation,
        "final_target_lane_fraction": target_fraction,
        "heading_change_mean_rad": heading_mean,
        "turn_discontinuity_p95_rad": turn_p95,
    }
