#!/usr/bin/env python3
"""
LaneDiff-Synth v3 generator and visualizer.

Purpose:
  Build a richer diagnostic synthetic dataset for lane-aware diffusion planning.

Compared with v2/v2.1, v3 adds:
  - richer lane geometry: straight, curve, s-curve, merge, split, lane-drop
  - static and dynamic obstacle metadata
  - blocked-target and no-feasible-gap cases
  - slow/stop expert behavior
  - difficulty labels
  - feasibility/action labels
  - preview images and contact sheets

Output format:
  Each scenario JSON contains:
    scenario_type
    lane_geometry_type
    difficulty
    start
    goal
    expert / path / trajectory
    lanes
    obstacles
    dynamic_agents
    source_lane_idx
    target_lane_idx
    feasible_actions
    metadata
    map: 13 x H x W float list

The 13 map channels match the current v2/v2.1 model:
  0  obstacle occupancy
  1  start Gaussian
  2  goal Gaussian
  3  drivable area
  4  all lane centerline heatmap
  5  lane boundary heatmap
  6  lane tangent cos(theta)
  7  lane tangent sin(theta)
  8  lane curvature
  9  target lane mask
  10 source lane mask
  11 lane-change / obstacle-trigger zone mask
  12 lane-change direction map

Example:
  python scripts/generate_lane_diff_synth_v3.py \
    --output_dir lane_diff_synth_v3_smoke \
    --new_train 200 \
    --new_eval 50 \
    --include_existing none \
    --preview_count 24 \
    --overwrite

Full v3 including copied v2.1:
  python scripts/generate_lane_diff_synth_v3.py \
    --output_dir lane_diff_synth_v3 \
    --include_existing lane_diff_synth_v2_1 \
    --new_train 24000 \
    --new_eval 6000 \
    --preview_count 64 \
    --seed 31 \
    --overwrite
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

HORIZON = 48
MAP_RES = 96
BOUNDS_MIN = np.array([-8.0, -110.0], dtype=np.float32)
BOUNDS_MAX = np.array([128.0, 110.0], dtype=np.float32)

# Use broad y bounds to remain compatible with prior cached bounds.
X_MIN, Y_MIN = float(BOUNDS_MIN[0]), float(BOUNDS_MIN[1])
X_MAX, Y_MAX = float(BOUNDS_MAX[0]), float(BOUNDS_MAX[1])

DEFAULT_LANE_WIDTH = 3.7

SCENARIO_TYPES = [
    "lane_follow_clear",
    "lane_follow_curve",
    "lane_follow_slow_lead",
    "lane_change_route",
    "lane_change_obstacle_static",
    "lane_change_obstacle_dynamic",
    "lane_change_blocked_target",
    "lane_change_no_feasible_gap",
    "lane_merge",
    "lane_split",
    "lane_drop",
    "curve_obstacle_avoidance",
]

# Weights emphasize the current bottleneck: obstacle-triggered lane changes.
SCENARIO_WEIGHTS_TRAIN = {
    "lane_follow_clear": 0.06,
    "lane_follow_curve": 0.08,
    "lane_follow_slow_lead": 0.08,
    "lane_change_route": 0.08,
    "lane_change_obstacle_static": 0.18,
    "lane_change_obstacle_dynamic": 0.14,
    "lane_change_blocked_target": 0.10,
    "lane_change_no_feasible_gap": 0.10,
    "lane_merge": 0.06,
    "lane_split": 0.04,
    "lane_drop": 0.04,
    "curve_obstacle_avoidance": 0.04,
}

SCENARIO_WEIGHTS_EVAL = {
    "lane_follow_clear": 0.04,
    "lane_follow_curve": 0.06,
    "lane_follow_slow_lead": 0.06,
    "lane_change_route": 0.08,
    "lane_change_obstacle_static": 0.18,
    "lane_change_obstacle_dynamic": 0.16,
    "lane_change_blocked_target": 0.12,
    "lane_change_no_feasible_gap": 0.12,
    "lane_merge": 0.06,
    "lane_split": 0.04,
    "lane_drop": 0.04,
    "curve_obstacle_avoidance": 0.04,
}


# ---------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------

@dataclass
class Obstacle:
    center: List[float]
    radius: float
    kind: str
    length: float
    width: float
    lane_idx: Optional[int] = None
    speed: float = 0.0
    heading: float = 0.0
    time_range: Optional[List[float]] = None


@dataclass
class Lane:
    lane_id: int
    width: float
    centerline: List[List[float]]
    left_boundary: List[List[float]]
    right_boundary: List[List[float]]
    lane_type: str
    is_route: bool = False


# ---------------------------------------------------------------------
# Geometry utilities
# ---------------------------------------------------------------------

def smoothstep(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, 0.0, 1.0)
    return z * z * (3.0 - 2.0 * z)


def gaussian_1d(x: np.ndarray, center: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - center) / max(sigma, 1e-6)) ** 2)


def base_curve(x: np.ndarray, geom: str, amp: float, phase: float, x_len: float) -> np.ndarray:
    u = (x - X_MIN) / max(x_len, 1e-6)
    if geom == "straight":
        return np.zeros_like(x)
    if geom == "curve_left":
        return amp * (u ** 2)
    if geom == "curve_right":
        return -amp * (u ** 2)
    if geom == "s_curve":
        return amp * np.sin(2.0 * math.pi * u + phase)
    if geom == "curve_obstacle":
        return amp * np.sin(math.pi * u + phase)
    if geom in ("merge", "split", "lane_drop"):
        return 0.4 * amp * np.sin(math.pi * u + phase)
    return np.zeros_like(x)


def base_curve_derivatives(x: np.ndarray, geom: str, amp: float, phase: float, x_len: float) -> Tuple[np.ndarray, np.ndarray]:
    u = (x - X_MIN) / max(x_len, 1e-6)
    dxdu = 1.0 / max(x_len, 1e-6)
    if geom == "straight":
        dy = np.zeros_like(x)
        ddy = np.zeros_like(x)
    elif geom == "curve_left":
        dy = amp * 2.0 * u * dxdu
        ddy = amp * 2.0 * dxdu * dxdu * np.ones_like(x)
    elif geom == "curve_right":
        dy = -amp * 2.0 * u * dxdu
        ddy = -amp * 2.0 * dxdu * dxdu * np.ones_like(x)
    elif geom == "s_curve":
        dy = amp * np.cos(2.0 * math.pi * u + phase) * 2.0 * math.pi * dxdu
        ddy = -amp * np.sin(2.0 * math.pi * u + phase) * (2.0 * math.pi * dxdu) ** 2
    elif geom == "curve_obstacle":
        dy = amp * np.cos(math.pi * u + phase) * math.pi * dxdu
        ddy = -amp * np.sin(math.pi * u + phase) * (math.pi * dxdu) ** 2
    elif geom in ("merge", "split", "lane_drop"):
        dy = 0.4 * amp * np.cos(math.pi * u + phase) * math.pi * dxdu
        ddy = -0.4 * amp * np.sin(math.pi * u + phase) * (math.pi * dxdu) ** 2
    else:
        dy = np.zeros_like(x)
        ddy = np.zeros_like(x)
    return dy, ddy


def curvature_from_derivatives(dy: np.ndarray, ddy: np.ndarray) -> np.ndarray:
    return ddy / np.maximum((1.0 + dy ** 2) ** 1.5, 1e-6)


def interp_path(points: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    """Resample a polyline to fixed horizon by arc length."""
    points = np.asarray(points, dtype=np.float32)
    if len(points) == 1:
        return np.repeat(points, horizon, axis=0)
    diffs = np.diff(points, axis=0)
    seg = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total < 1e-6:
        return np.repeat(points[:1], horizon, axis=0)
    target = np.linspace(0.0, total, horizon)
    out = np.zeros((horizon, 2), dtype=np.float32)
    out[:, 0] = np.interp(target, cum, points[:, 0])
    out[:, 1] = np.interp(target, cum, points[:, 1])
    return out


def make_lane_function(geom: str, lane_offset: float, amp: float, phase: float, x_len: float, special_shift: float = 0.0):
    def f(x: np.ndarray) -> np.ndarray:
        return base_curve(x, geom, amp, phase, x_len) + lane_offset + special_shift
    return f


def lane_y(x: np.ndarray, lane_idx: int, geom: str, lane_offsets: List[float], amp: float, phase: float, x_len: float) -> np.ndarray:
    return base_curve(x, geom, amp, phase, x_len) + lane_offsets[lane_idx]


def effective_lane_y(x: np.ndarray, lane_idx: int, geom: str, lane_offsets: List[float], amp: float, phase: float, x_len: float) -> np.ndarray:
    """Lane centerline used consistently by expert path, obstacles, and rasterization."""
    y = lane_y(x, lane_idx, geom, lane_offsets, amp, phase, x_len)

    width = DEFAULT_LANE_WIDTH
    if len(lane_offsets) >= 2:
        width = float(abs(lane_offsets[1] - lane_offsets[0]))

    if geom == "merge" and lane_idx == len(lane_offsets) - 1:
        z = smoothstep((x - 45.0) / 45.0)
        y_adjacent = lane_y(x, max(0, lane_idx - 1), geom, lane_offsets, amp, phase, x_len)
        y = (1.0 - z) * y + z * y_adjacent

    elif geom == "split" and lane_idx == len(lane_offsets) - 1:
        z = smoothstep((x - 40.0) / 50.0)
        y = y + z * width * 0.75

    return y


def build_lanes(num_lanes: int, geom: str, width: float, amp: float, phase: float) -> List[Lane]:
    x_len = X_MAX - X_MIN
    xs = np.linspace(0.0, 115.0, 180, dtype=np.float32)

    offsets = [(i - (num_lanes - 1) / 2.0) * width for i in range(num_lanes)]

    lanes: List[Lane] = []
    for i, off in enumerate(offsets):
        y = lane_y(xs, i, geom, offsets, amp, phase, x_len)

        if geom == "merge" and i == num_lanes - 1:
            # Rightmost lane gradually merges toward adjacent lane.
            z = smoothstep((xs - 45.0) / 45.0)
            y = (1.0 - z) * y + z * lane_y(xs, max(0, i - 1), geom, offsets, amp, phase, x_len)
        elif geom == "split" and i == num_lanes - 1:
            # Rightmost lane gradually splits away.
            z = smoothstep((xs - 40.0) / 50.0)
            y = y + z * width * 0.75
        elif geom == "lane_drop" and i == num_lanes - 1:
            # Lane exists only until x around 80, but keep centerline for raster with metadata.
            pass

        dy, _ = base_curve_derivatives(xs, geom, amp, phase, x_len)
        theta = np.arctan2(dy, np.ones_like(dy))
        nx = -np.sin(theta)
        ny = np.cos(theta)
        center = np.stack([xs, y], axis=1)
        left = np.stack([xs + nx * width * 0.5, y + ny * width * 0.5], axis=1)
        right = np.stack([xs - nx * width * 0.5, y - ny * width * 0.5], axis=1)

        lanes.append(Lane(
            lane_id=i,
            width=float(width),
            centerline=center.round(4).tolist(),
            left_boundary=left.round(4).tolist(),
            right_boundary=right.round(4).tolist(),
            lane_type="driving",
            is_route=False,
        ))
    return lanes


def make_lane_offsets(num_lanes: int, width: float) -> List[float]:
    return [(i - (num_lanes - 1) / 2.0) * width for i in range(num_lanes)]


def make_path_for_lane(
    source_lane: int,
    target_lane: int,
    geom: str,
    lane_offsets: List[float],
    amp: float,
    phase: float,
    x0: float,
    x1: float,
    change_start: float,
    change_end: float,
    stop_x: Optional[float] = None,
    horizon: int = HORIZON,
) -> np.ndarray:
    x_len = X_MAX - X_MIN
    xs = np.linspace(x0, x1, 220, dtype=np.float32)

    if stop_x is not None:
        # Slow/stop: increase density near stop point and then hold.
        x_run = np.linspace(x0, stop_x, 120, dtype=np.float32)
        x_hold = np.full(80, stop_x, dtype=np.float32)
        xs = np.concatenate([x_run, x_hold], axis=0)

    y_src = effective_lane_y(xs, source_lane, geom, lane_offsets, amp, phase, x_len)
    y_tgt = effective_lane_y(xs, target_lane, geom, lane_offsets, amp, phase, x_len)
    alpha = smoothstep((xs - change_start) / max(change_end - change_start, 1e-6))
    y = (1.0 - alpha) * y_src + alpha * y_tgt
    pts = np.stack([xs, y], axis=1)
    return interp_path(pts, horizon=horizon)


def obstacle_rect_mask(X: np.ndarray, Y: np.ndarray, obs: Obstacle) -> np.ndarray:
    cx, cy = obs.center
    heading = float(obs.heading)
    c = math.cos(heading)
    s = math.sin(heading)
    dx = X - cx
    dy = Y - cy
    x_local = c * dx + s * dy
    y_local = -s * dx + c * dy
    return (np.abs(x_local) <= obs.length * 0.5) & (np.abs(y_local) <= obs.width * 0.5)


def obstacle_circle_mask(X: np.ndarray, Y: np.ndarray, obs: Obstacle) -> np.ndarray:
    cx, cy = obs.center
    return ((X - cx) ** 2 + (Y - cy) ** 2) <= obs.radius ** 2


def gaussian_blob(X: np.ndarray, Y: np.ndarray, point: np.ndarray, sigma: float = 2.5) -> np.ndarray:
    return np.exp(-0.5 * (((X - point[0]) ** 2 + (Y - point[1]) ** 2) / (sigma ** 2))).astype(np.float32)


def rasterize_map(
    scenario_type: str,
    geom: str,
    lanes: List[Lane],
    obstacles: List[Obstacle],
    source_lane: int,
    target_lane: int,
    start: np.ndarray,
    goal: np.ndarray,
    amp: float,
    phase: float,
    width: float,
    trigger_x: Optional[float],
    change_direction: int,
    res: int = MAP_RES,
) -> np.ndarray:
    xs = np.linspace(X_MIN, X_MAX, res, dtype=np.float32)
    ys = np.linspace(Y_MIN, Y_MAX, res, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)

    num_lanes = len(lanes)
    lane_offsets = make_lane_offsets(num_lanes, width)
    x_len = X_MAX - X_MIN

    lane_y_stack = []
    for i in range(num_lanes):
        y = lane_y(X, i, geom, lane_offsets, amp, phase, x_len)
        if geom == "merge" and i == num_lanes - 1:
            z = smoothstep((X - 45.0) / 45.0)
            y = (1.0 - z) * y + z * lane_y(X, max(0, i - 1), geom, lane_offsets, amp, phase, x_len)
        elif geom == "split" and i == num_lanes - 1:
            z = smoothstep((X - 40.0) / 50.0)
            y = y + z * width * 0.75
        lane_y_stack.append(y)

    dists = np.stack([np.abs(Y - y) for y in lane_y_stack], axis=0)
    nearest_lane = np.argmin(dists, axis=0)
    min_dist = np.min(dists, axis=0)

    drivable = (min_dist <= width * 0.55).astype(np.float32)

    center_heat = np.exp(-0.5 * (min_dist / 0.55) ** 2).astype(np.float32)

    # boundaries: distance to lane edges
    edge_dist_stack = []
    for y in lane_y_stack:
        edge_dist_stack.append(np.abs(np.abs(Y - y) - width * 0.5))
    edge_dist = np.min(np.stack(edge_dist_stack, axis=0), axis=0)
    boundary_heat = np.exp(-0.5 * (edge_dist / 0.45) ** 2).astype(np.float32)

    dy, ddy = base_curve_derivatives(X, geom, amp, phase, x_len)
    theta = np.arctan2(dy, np.ones_like(dy))
    tangent_cos = (np.cos(theta) * drivable).astype(np.float32)
    tangent_sin = (np.sin(theta) * drivable).astype(np.float32)
    curv = curvature_from_derivatives(dy, ddy)
    curv_norm = np.clip(curv / 0.02, -1.0, 1.0).astype(np.float32) * drivable

    source_mask = ((nearest_lane == source_lane) & (min_dist <= width * 0.55)).astype(np.float32)
    target_mask = ((nearest_lane == target_lane) & (min_dist <= width * 0.55)).astype(np.float32)

    trigger = np.zeros_like(drivable, dtype=np.float32)
    direction = np.zeros_like(drivable, dtype=np.float32)
    if trigger_x is not None:
        trigger_band = gaussian_1d(X, trigger_x, sigma=10.0)
        trigger = (trigger_band * source_mask).astype(np.float32)
        direction = (trigger * float(change_direction)).astype(np.float32)

    obs_occ = np.zeros_like(drivable, dtype=np.float32)
    for obs in obstacles:
        if obs.kind in ("vehicle", "truck", "barrier", "dynamic_vehicle", "stopped_vehicle"):
            mask = obstacle_rect_mask(X, Y, obs)
        else:
            mask = obstacle_circle_mask(X, Y, obs)
        obs_occ[mask] = 1.0

    ch1 = gaussian_blob(X, Y, start, sigma=2.5)
    ch2 = gaussian_blob(X, Y, goal, sigma=2.8)

    m = np.stack([
        obs_occ,
        ch1,
        ch2,
        drivable,
        center_heat,
        boundary_heat,
        tangent_cos,
        tangent_sin,
        curv_norm,
        target_mask,
        source_mask,
        trigger,
        direction,
    ], axis=0).astype(np.float32)
    return m


# ---------------------------------------------------------------------
# Scenario generation
# ---------------------------------------------------------------------

def choose_weighted(rng: random.Random, weights: Dict[str, float]) -> str:
    keys = list(weights.keys())
    vals = np.array([weights[k] for k in keys], dtype=np.float64)
    vals = vals / vals.sum()
    return rng.choices(keys, weights=vals.tolist(), k=1)[0]


def scenario_to_geometry_type(scenario_type: str, rng: random.Random) -> str:
    if scenario_type in ("lane_follow_clear", "lane_change_route", "lane_change_obstacle_static", "lane_change_obstacle_dynamic"):
        return rng.choice(["straight", "curve_left", "curve_right", "s_curve"])
    if scenario_type == "lane_follow_curve":
        return rng.choice(["curve_left", "curve_right", "s_curve"])
    if scenario_type == "curve_obstacle_avoidance":
        return "curve_obstacle"
    if scenario_type == "lane_merge":
        return "merge"
    if scenario_type == "lane_split":
        return "split"
    if scenario_type == "lane_drop":
        return "lane_drop"
    return rng.choice(["straight", "curve_left", "curve_right"])


def difficulty_from_type(scenario_type: str, geom: str, num_obstacles: int) -> str:
    hard_types = {
        "lane_change_obstacle_dynamic",
        "lane_change_blocked_target",
        "lane_change_no_feasible_gap",
        "curve_obstacle_avoidance",
        "lane_drop",
    }
    if scenario_type in hard_types or num_obstacles >= 3:
        return "hard"
    if "obstacle" in scenario_type or geom in ("s_curve", "merge", "split"):
        return "medium"
    return "easy"


def make_obstacle_on_lane(
    x: float,
    lane_idx: int,
    geom: str,
    lane_offsets: List[float],
    amp: float,
    phase: float,
    width: float,
    kind: str,
    speed: float = 0.0,
) -> Obstacle:
    x_len = X_MAX - X_MIN
    y = float(effective_lane_y(np.array([x], dtype=np.float32), lane_idx, geom, lane_offsets, amp, phase, x_len)[0])
    dy, _ = base_curve_derivatives(np.array([x], dtype=np.float32), geom, amp, phase, x_len)
    heading = float(math.atan2(float(dy[0]), 1.0))
    if kind == "cone":
        return Obstacle(center=[float(x), y], radius=1.0, kind="cone", length=1.0, width=1.0, lane_idx=lane_idx, speed=speed, heading=heading)
    if kind == "barrier":
        return Obstacle(center=[float(x), y], radius=1.5, kind="barrier", length=3.0, width=width * 0.9, lane_idx=lane_idx, speed=speed, heading=heading)
    if kind == "dynamic_vehicle":
        return Obstacle(center=[float(x), y], radius=2.5, kind="dynamic_vehicle", length=4.7, width=2.0, lane_idx=lane_idx, speed=speed, heading=heading, time_range=[0.0, 4.8])
    if kind == "stopped_vehicle":
        return Obstacle(center=[float(x), y], radius=2.5, kind="stopped_vehicle", length=4.8, width=2.1, lane_idx=lane_idx, speed=0.0, heading=heading)
    return Obstacle(center=[float(x), y], radius=2.4, kind="vehicle", length=4.6, width=2.0, lane_idx=lane_idx, speed=speed, heading=heading)


def generate_one(idx: int, split: str, rng: random.Random, scenario_type: str) -> Dict:
    num_lanes = rng.choice([2, 3, 3, 4])
    width = rng.uniform(3.3, 4.2)
    lane_offsets = make_lane_offsets(num_lanes, width)

    geom = scenario_to_geometry_type(scenario_type, rng)
    amp = 0.0
    if geom in ("curve_left", "curve_right", "curve_obstacle"):
        amp = rng.uniform(8.0, 24.0)
    elif geom == "s_curve":
        amp = rng.uniform(4.0, 12.0)
    elif geom in ("merge", "split", "lane_drop"):
        amp = rng.uniform(4.0, 10.0)
    phase = rng.uniform(-0.35, 0.35)

    lanes = build_lanes(num_lanes, geom, width, amp, phase)

    source_lane = rng.randrange(num_lanes)
    if scenario_type in ("lane_change_route", "lane_change_obstacle_static", "lane_change_obstacle_dynamic",
                         "lane_change_blocked_target", "lane_change_no_feasible_gap", "curve_obstacle_avoidance"):
        if source_lane == 0:
            target_lane = 1
        elif source_lane == num_lanes - 1:
            target_lane = num_lanes - 2
        else:
            target_lane = source_lane + rng.choice([-1, 1])
    elif scenario_type in ("lane_merge", "lane_drop"):
        source_lane = num_lanes - 1
        target_lane = max(0, num_lanes - 2)
    elif scenario_type == "lane_split":
        source_lane = max(0, num_lanes - 2)
        target_lane = num_lanes - 1
    else:
        target_lane = source_lane

    for lane in lanes:
        lane.is_route = lane.lane_id == target_lane

    x0 = rng.uniform(4.0, 14.0)
    x1 = rng.uniform(88.0, 112.0)
    obstacle_x = rng.uniform(42.0, 66.0)
    # Default lane-change window.
    change_start = max(x0 + 12.0, obstacle_x - rng.uniform(30.0, 40.0))
    change_end = min(x1 - 18.0, obstacle_x + rng.uniform(10.0, 18.0))

    # For obstacle-triggered / lane-end maneuvers, complete the maneuver BEFORE the obstacle.
    # This prevents unsafe expert trajectories that touch the blocking object.
    if scenario_type in (
        "lane_change_obstacle_static",
        "lane_change_obstacle_dynamic",
        "curve_obstacle_avoidance",
        "lane_merge",
        "lane_drop",
    ):
        change_start = max(x0 + 8.0, obstacle_x - rng.uniform(42.0, 52.0))
        change_end = min(x1 - 22.0, obstacle_x - rng.uniform(10.0, 16.0))

    # Keep a minimum smooth transition length.
    if change_end <= change_start + 12.0:
        change_end = change_start + 12.0

    stop_x = None
    feasible_actions = ["follow_lane"]
    obstacles: List[Obstacle] = []
    dynamic_agents: List[Dict] = []

    if scenario_type == "lane_follow_clear":
        feasible_actions = ["follow_lane"]
    elif scenario_type == "lane_follow_curve":
        feasible_actions = ["follow_lane"]
    elif scenario_type == "lane_follow_slow_lead":
        feasible_actions = ["slow_down", "follow_lane"]
        lead_x = rng.uniform(48.0, 72.0)
        obstacles.append(make_obstacle_on_lane(lead_x, source_lane, geom, lane_offsets, amp, phase, width, "dynamic_vehicle", speed=rng.uniform(1.0, 3.0)))
        dynamic_agents.append({
            "agent_id": 0,
            "kind": "slow_lead_vehicle",
            "lane_idx": source_lane,
            "initial_x": lead_x,
            "speed": obstacles[-1].speed,
            "behavior": "slow_lead",
        })
        stop_x = lead_x - rng.uniform(12.0, 18.0)
        target_lane = source_lane
    elif scenario_type == "lane_change_route":
        feasible_actions = ["change_left" if target_lane > source_lane else "change_right"]
    elif scenario_type == "lane_change_obstacle_static":
        feasible_actions = ["change_left" if target_lane > source_lane else "change_right", "slow_down"]
        obstacles.append(make_obstacle_on_lane(obstacle_x, source_lane, geom, lane_offsets, amp, phase, width, rng.choice(["vehicle", "stopped_vehicle", "barrier"])))
    elif scenario_type == "lane_change_obstacle_dynamic":
        feasible_actions = ["change_left" if target_lane > source_lane else "change_right", "slow_down"]
        obstacles.append(make_obstacle_on_lane(obstacle_x, source_lane, geom, lane_offsets, amp, phase, width, "dynamic_vehicle", speed=rng.uniform(0.5, 4.0)))
        dynamic_agents.append({
            "agent_id": 0,
            "kind": "dynamic_vehicle",
            "lane_idx": source_lane,
            "initial_x": obstacle_x,
            "speed": obstacles[-1].speed,
            "behavior": "moving_blocker",
        })
    elif scenario_type == "lane_change_blocked_target":
        feasible_actions = ["slow_down", "stop_safely"]
        obstacles.append(make_obstacle_on_lane(obstacle_x, source_lane, geom, lane_offsets, amp, phase, width, "stopped_vehicle"))
        obstacles.append(make_obstacle_on_lane(obstacle_x + rng.uniform(10.0, 20.0), target_lane, geom, lane_offsets, amp, phase, width, "stopped_vehicle"))
        # Expert slows/stops instead of forcing dangerous target-lane entry.
        target_lane = source_lane
        stop_x = obstacle_x - rng.uniform(10.0, 16.0)
    elif scenario_type == "lane_change_no_feasible_gap":
        feasible_actions = ["slow_down", "stop_safely"]
        obstacles.append(make_obstacle_on_lane(obstacle_x, source_lane, geom, lane_offsets, amp, phase, width, "stopped_vehicle"))
        obstacles.append(make_obstacle_on_lane(obstacle_x - rng.uniform(6.0, 12.0), target_lane, geom, lane_offsets, amp, phase, width, "dynamic_vehicle", speed=rng.uniform(3.0, 6.0)))
        obstacles.append(make_obstacle_on_lane(obstacle_x + rng.uniform(8.0, 16.0), target_lane, geom, lane_offsets, amp, phase, width, "dynamic_vehicle", speed=rng.uniform(2.0, 5.0)))
        dynamic_agents.append({
            "agent_id": 0,
            "kind": "target_lane_front_vehicle",
            "lane_idx": target_lane,
            "initial_x": obstacle_x + 12.0,
            "speed": rng.uniform(2.0, 5.0),
            "behavior": "blocks_gap",
        })
        target_lane = source_lane
        stop_x = obstacle_x - rng.uniform(12.0, 18.0)
    elif scenario_type == "lane_merge":
        feasible_actions = ["merge_left" if target_lane < source_lane else "merge_right"]
        # Add a lane-end marker as barrier near lane end.
        obstacles.append(make_obstacle_on_lane(rng.uniform(88.0, 100.0), source_lane, geom, lane_offsets, amp, phase, width, "barrier"))
    elif scenario_type == "lane_split":
        feasible_actions = ["take_split_lane"]
    elif scenario_type == "lane_drop":
        feasible_actions = ["change_left" if target_lane < source_lane else "change_right"]
        obstacles.append(make_obstacle_on_lane(rng.uniform(82.0, 98.0), source_lane, geom, lane_offsets, amp, phase, width, "barrier"))
    elif scenario_type == "curve_obstacle_avoidance":
        feasible_actions = ["change_left" if target_lane > source_lane else "change_right", "slow_down"]
        obstacles.append(make_obstacle_on_lane(obstacle_x, source_lane, geom, lane_offsets, amp, phase, width, "stopped_vehicle"))

    expert = make_path_for_lane(
        source_lane=source_lane,
        target_lane=target_lane,
        geom=geom,
        lane_offsets=lane_offsets,
        amp=amp,
        phase=phase,
        x0=x0,
        x1=x1,
        change_start=change_start,
        change_end=change_end,
        stop_x=stop_x,
        horizon=HORIZON,
    )

    start = expert[0].astype(np.float32)
    goal = expert[-1].astype(np.float32)

    trigger_x = None
    if "obstacle" in scenario_type or "blocked" in scenario_type or "gap" in scenario_type or scenario_type in ("lane_merge", "lane_drop"):
        trigger_x = obstacle_x if len(obstacles) > 0 else 55.0

    change_direction = 0
    if target_lane > source_lane:
        change_direction = 1
    elif target_lane < source_lane:
        change_direction = -1

    map13 = rasterize_map(
        scenario_type=scenario_type,
        geom=geom,
        lanes=lanes,
        obstacles=obstacles,
        source_lane=source_lane,
        target_lane=target_lane,
        start=start,
        goal=goal,
        amp=amp,
        phase=phase,
        width=width,
        trigger_x=trigger_x,
        change_direction=change_direction,
        res=MAP_RES,
    )

    difficulty = difficulty_from_type(scenario_type, geom, len(obstacles))

    scenario_id = f"{split}_v3_{idx:06d}"
    data = {
        "schema_version": "LaneDiff-Synth-v3.0",
        "scenario_id": scenario_id,
        "scenario_type": scenario_type,
        "lane_geometry_type": geom,
        "difficulty": difficulty,
        "horizon": HORIZON,
        "map_resolution": MAP_RES,
        "bounds_min": BOUNDS_MIN.tolist(),
        "bounds_max": BOUNDS_MAX.tolist(),
        "start": start.round(4).tolist(),
        "goal": goal.round(4).tolist(),
        "source_lane_idx": int(source_lane),
        "target_lane_idx": int(target_lane),
        "required_maneuver": feasible_actions[0],
        "feasible_actions": feasible_actions,
        "lanes": [asdict(l) for l in lanes],
        "obstacles": [asdict(o) for o in obstacles],
        "dynamic_agents": dynamic_agents,
        "expert": expert.round(4).tolist(),
        "path": expert.round(4).tolist(),
        "trajectory": expert.round(4).tolist(),
        "map": np.round(map13, 5).tolist(),
        "metadata": {
            "num_lanes": int(num_lanes),
            "lane_width": float(width),
            "curve_amplitude": float(amp),
            "curve_phase": float(phase),
            "obstacle_count": len(obstacles),
            "trigger_x": None if trigger_x is None else float(trigger_x),
            "change_start_x": float(change_start),
            "change_end_x": float(change_end),
            "stop_x": None if stop_x is None else float(stop_x),
            "has_dynamic_agent": bool(len(dynamic_agents) > 0),
            "v3_new_capabilities": [
                "richer_lane_geometry",
                "dynamic_obstacle_metadata",
                "blocked_target_lane",
                "no_feasible_gap",
                "slow_stop_behavior",
                "difficulty_labels",
                "feasible_action_labels",
            ],
        },
    }
    return data



# ---------------------------------------------------------------------
# Built-in quality check for rejection sampling
# ---------------------------------------------------------------------

def _point_rect_signed_distance(pt, obs):
    x, y = float(pt[0]), float(pt[1])
    cx, cy = obs["center"]
    heading = float(obs.get("heading", 0.0))
    length = float(obs.get("length", obs.get("radius", 1.0) * 2.0))
    width = float(obs.get("width", obs.get("radius", 1.0) * 2.0))

    c = math.cos(heading)
    s = math.sin(heading)
    dx = x - cx
    dy = y - cy
    xl = c * dx + s * dy
    yl = -s * dx + c * dy

    qx = abs(xl) - length * 0.5
    qy = abs(yl) - width * 0.5

    outside = math.hypot(max(qx, 0.0), max(qy, 0.0))
    inside = min(max(qx, qy), 0.0)
    return outside + inside


def _point_circle_signed_distance(pt, obs):
    x, y = float(pt[0]), float(pt[1])
    cx, cy = obs["center"]
    r = float(obs.get("radius", 1.0))
    return math.hypot(x - cx, y - cy) - r


def quick_quality_check(data, ego_radius=1.0, safety_margin=0.5):
    path = np.asarray(data["expert"], dtype=np.float32)
    obstacles = data.get("obstacles", [])

    min_clearance = 999.0
    for pt in path:
        for obs in obstacles:
            kind = obs.get("kind", "vehicle")
            if kind in ["vehicle", "truck", "barrier", "dynamic_vehicle", "stopped_vehicle"]:
                d = _point_rect_signed_distance(pt, obs)
            else:
                d = _point_circle_signed_distance(pt, obs)
            min_clearance = min(min_clearance, d)

    effective_clearance = min_clearance - ego_radius

    map_arr = np.asarray(data["map"], dtype=np.float32)
    bounds_min = np.asarray(data.get("bounds_min", [-8.0, -110.0]), dtype=np.float32)
    bounds_max = np.asarray(data.get("bounds_max", [128.0, 110.0]), dtype=np.float32)

    obs_vals = []
    drv_vals = []

    _, h, w = map_arr.shape
    xmin, ymin = bounds_min
    xmax, ymax = bounds_max

    for x, y in path:
        u = (x - xmin) / max(xmax - xmin, 1e-6)
        v = (y - ymin) / max(ymax - ymin, 1e-6)
        ix = int(round(u * (w - 1)))
        iy = int(round(v * (h - 1)))
        ix = max(0, min(w - 1, ix))
        iy = max(0, min(h - 1, iy))
        obs_vals.append(float(map_arr[0, iy, ix]))
        drv_vals.append(float(map_arr[3, iy, ix]))

    max_obs = max(obs_vals) if obs_vals else 0.0
    min_drv = min(drv_vals) if drv_vals else 0.0

    collision_like = effective_clearance < safety_margin or max_obs > 0.5
    offroad_like = min_drv < 0.5

    return {
        "min_clearance_center_to_obstacle": float(min_clearance),
        "effective_clearance_after_ego_radius": float(effective_clearance),
        "max_obstacle_channel_on_path": float(max_obs),
        "min_drivable_channel": float(min_drv),
        "collision_like": bool(collision_like),
        "offroad_like": bool(offroad_like),
        "valid": bool((not collision_like) and (not offroad_like)),
    }


# ---------------------------------------------------------------------
# IO and visualization
# ---------------------------------------------------------------------

def write_json(path: Path, data: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(data, f)


def copy_existing_split(existing_root: Path, out_split: Path, split: str, start_idx: int) -> int:
    in_split = existing_root / split
    if not in_split.exists():
        return start_idx

    files = sorted(in_split.glob("*.json"))
    for k, src in enumerate(files):
        dst = out_split / f"scenario_{start_idx + k:06d}_copied_{src.stem}.json"
        if not dst.exists():
            shutil.copy2(src, dst)
    return start_idx + len(files)


def save_summary_csv(out_root: Path, rows: List[Dict]):
    path = out_root / "v3_generation_summary.csv"
    keys = [
        "split", "file", "scenario_type", "lane_geometry_type", "difficulty",
        "source_lane_idx", "target_lane_idx", "num_lanes", "lane_width",
        "obstacle_count", "has_dynamic_agent", "required_maneuver",
    ]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def _trajectory_from_data(data):
    """Return a trajectory array from either v3 or legacy v2/v2.1 JSON schemas."""
    for key in ["expert", "path", "trajectory", "sample"]:
        if key in data:
            arr = np.asarray(data[key], dtype=np.float32)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                return arr[:, :2], key

    # Some older files may store trajectory under nested metadata-like fields.
    for key in ["ego_trajectory", "future_trajectory", "expert_path"]:
        if key in data:
            arr = np.asarray(data[key], dtype=np.float32)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                return arr[:, :2], key

    raise KeyError("No trajectory key found. Expected one of: expert, path, trajectory, sample.")


def _safe_obstacles(data):
    obs = data.get("obstacles", [])
    if obs is None:
        return []
    return obs


def plot_scenario(json_path: Path, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with json_path.open("r") as f:
        data = json.load(f)

    fig, ax = plt.subplots(figsize=(8.5, 5.8))

    lanes = data.get("lanes", [])
    if isinstance(lanes, list):
        for lane in lanes:
            if not isinstance(lane, dict):
                continue

            c = lane.get("centerline", None)
            if c is not None:
                c = np.asarray(c, dtype=np.float32)
                if c.ndim == 2 and c.shape[1] >= 2:
                    ax.plot(
                        c[:, 0], c[:, 1],
                        linewidth=1.3,
                        alpha=0.8,
                        label=f"lane {lane.get('lane_id', lane.get('id', '?'))}"
                    )

            lb = lane.get("left_boundary", None)
            rb = lane.get("right_boundary", None)

            if lb is not None:
                lb = np.asarray(lb, dtype=np.float32)
                if lb.ndim == 2 and lb.shape[1] >= 2:
                    ax.plot(lb[:, 0], lb[:, 1], linewidth=0.6, alpha=0.35, color="gray")

            if rb is not None:
                rb = np.asarray(rb, dtype=np.float32)
                if rb.ndim == 2 and rb.shape[1] >= 2:
                    ax.plot(rb[:, 0], rb[:, 1], linewidth=0.6, alpha=0.35, color="gray")

    # Fallback: if legacy file has no lane list, show drivable map channel.
    if not lanes and "map" in data:
        try:
            m = np.asarray(data["map"], dtype=np.float32)
            if m.ndim == 3 and m.shape[0] >= 4:
                bounds_min = np.asarray(data.get("bounds_min", [-8.0, -110.0]), dtype=np.float32)
                bounds_max = np.asarray(data.get("bounds_max", [128.0, 110.0]), dtype=np.float32)
                ax.imshow(
                    m[3],
                    extent=[bounds_min[0], bounds_max[0], bounds_min[1], bounds_max[1]],
                    origin="lower",
                    alpha=0.25,
                    aspect="auto",
                )
        except Exception:
            pass

    traj, traj_key = _trajectory_from_data(data)
    ax.plot(traj[:, 0], traj[:, 1], linewidth=3.0, color="blue", label=traj_key)

    start = np.asarray(data.get("start", traj[0]), dtype=np.float32)
    goal = np.asarray(data.get("goal", traj[-1]), dtype=np.float32)

    ax.scatter(start[0], start[1], s=90, marker="s", color="navy", label="start", zorder=5)
    ax.scatter(goal[0], goal[1], s=90, marker="o", color="orange", label="goal", zorder=5)

    for obs in _safe_obstacles(data):
        if not isinstance(obs, dict):
            continue

        if "center" not in obs:
            continue

        cx, cy = obs["center"]
        kind = obs.get("kind", "obstacle")

        if kind in ("vehicle", "truck", "barrier", "dynamic_vehicle", "stopped_vehicle"):
            length = float(obs.get("length", obs.get("radius", 1.0) * 2.0))
            width = float(obs.get("width", obs.get("radius", 1.0) * 2.0))
            rect = plt.Rectangle(
                (cx - length * 0.5, cy - width * 0.5),
                length,
                width,
                angle=np.degrees(float(obs.get("heading", 0.0))),
                color="red",
                alpha=0.5,
                zorder=4,
            )
            ax.add_patch(rect)
        else:
            circ = plt.Circle(
                (cx, cy),
                float(obs.get("radius", 1.0)),
                color="red",
                alpha=0.5,
                zorder=4,
            )
            ax.add_patch(circ)

    scenario_type = data.get("scenario_type", data.get("type", "legacy_unknown"))
    geom = data.get("lane_geometry_type", data.get("geometry_type", "legacy"))
    difficulty = data.get("difficulty", "legacy")
    src = data.get("source_lane_idx", data.get("source_lane_id", "?"))
    tgt = data.get("target_lane_idx", data.get("target_lane_id", "?"))

    actions = data.get("feasible_actions", None)
    if actions is None:
        actions = [data.get("required_maneuver", "legacy")]
    if not isinstance(actions, list):
        actions = [str(actions)]

    title = (
        f"{json_path.name} | {scenario_type} | {geom} | {difficulty}\n"
        f"src={src} tgt={tgt} traj={traj_key} actions={','.join(map(str, actions))}"
    )

    ax.set_title(title, fontsize=8, pad=8)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)

    ax.legend(
        fontsize=7,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=5,
        frameon=True,
    )

    fig.subplots_adjust(top=0.82, bottom=0.30, left=0.08, right=0.98)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

def make_contact_sheet(image_paths: List[Path], out_path: Path, cols: int = 4):
    from PIL import Image, ImageDraw

    imgs = []
    for p in image_paths:
        im = Image.open(p).convert("RGB")
        im.thumbnail((360, 240))
        canvas = Image.new("RGB", (360, 240), "white")
        x = (360 - im.width) // 2
        y = (240 - im.height) // 2
        canvas.paste(im, (x, y))
        imgs.append(canvas)

    if not imgs:
        return

    rows = int(math.ceil(len(imgs) / cols))
    W = cols * 360
    H = rows * 240 + 42
    sheet = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 12), "LaneDiff-Synth v3 preview contact sheet", fill=(0, 0, 0))

    for i, im in enumerate(imgs):
        x = (i % cols) * 360
        y = 42 + (i // cols) * 240
        sheet.paste(im, (x, y))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def _has_known_trajectory_key(json_path: Path) -> bool:
    """Lightweight check used only for preview selection."""
    try:
        with json_path.open("r") as f:
            d = json.load(f)
        for key in ["expert", "path", "trajectory", "sample", "ego_trajectory", "future_trajectory", "expert_path"]:
            if key in d:
                arr = np.asarray(d[key], dtype=np.float32)
                if arr.ndim == 2 and arr.shape[1] >= 2:
                    return True
        return False
    except Exception:
        return False


def visualize_dataset(root: Path, count: int):
    preview_dir = root / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)

    all_files = []
    for split in ["train", "eval"]:
        all_files.extend(sorted((root / split).glob("*.json")))

    # Prefer newly generated v3 files first.
    # Copied legacy files may use older schemas and are not ideal for v3 preview.
    new_files = [p for p in all_files if "_copied_" not in p.name]
    copied_files = [p for p in all_files if "_copied_" in p.name]

    candidate_files = new_files + copied_files

    image_paths = []
    skipped = []

    for f in candidate_files:
        if len(image_paths) >= count:
            break

        if not _has_known_trajectory_key(f):
            skipped.append((f, "no_known_trajectory_key"))
            continue

        out = preview_dir / f"preview_{len(image_paths):03d}_{f.stem}.png"

        try:
            plot_scenario(f, out)
            image_paths.append(out)
        except Exception as e:
            skipped.append((f, repr(e)))
            continue

    make_contact_sheet(image_paths, preview_dir / "contact_sheet.png", cols=4)

    skipped_path = preview_dir / "skipped_preview_files.txt"
    with skipped_path.open("w") as sf:
        for f, reason in skipped[:5000]:
            sf.write(f"{f}\t{reason}\n")

    print(f"Saved previews to {preview_dir}")
    print(f"Preview images written: {len(image_paths)}")
    print(f"Skipped files: {len(skipped)}")
    print(f"Skipped report: {skipped_path}")

    if len(image_paths) == 0:
        raise RuntimeError("No preview images were generated. Check JSON trajectory schema.")

def generate_dataset(args):
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    out_root = Path(args.output_dir)
    if out_root.exists() and args.overwrite:
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    train_dir = out_root / "train"
    eval_dir = out_root / "eval"
    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict] = []

    train_start = 0
    eval_start = 0

    if args.include_existing != "none":
        existing_root = Path(args.include_existing)
        print(f"Copying existing dataset from {existing_root}")
        train_start = copy_existing_split(existing_root, train_dir, "train", train_start)
        eval_start = copy_existing_split(existing_root, eval_dir, "eval", eval_start)

    def gen_split(split: str, n: int, start_idx: int, weights: Dict[str, float]):
        out_dir = train_dir if split == "train" else eval_dir
        for k in range(n):
            idx = start_idx + k
            stype = choose_weighted(rng, weights)
            data = None
            last_metrics = None
            for attempt in range(args.max_attempts_per_sample):
                candidate = generate_one(idx, split, rng, stype)
                metrics = quick_quality_check(
                    candidate,
                    ego_radius=args.ego_radius,
                    safety_margin=args.safety_margin,
                )
                last_metrics = metrics
                if metrics["valid"]:
                    data = candidate
                    data["metadata"]["quality_check"] = metrics
                    break

            if data is None:
                data = candidate
                data["metadata"]["quality_warning"] = "FAILED_QC_AFTER_MAX_ATTEMPTS"
                data["metadata"]["quality_check"] = last_metrics

            fname = f"scenario_{idx:06d}.json"
            write_json(out_dir / fname, data)

            rows.append({
                "split": split,
                "file": fname,
                "scenario_type": data["scenario_type"],
                "lane_geometry_type": data["lane_geometry_type"],
                "difficulty": data["difficulty"],
                "source_lane_idx": data["source_lane_idx"],
                "target_lane_idx": data["target_lane_idx"],
                "num_lanes": data["metadata"]["num_lanes"],
                "lane_width": data["metadata"]["lane_width"],
                "obstacle_count": data["metadata"]["obstacle_count"],
                "has_dynamic_agent": data["metadata"]["has_dynamic_agent"],
                "required_maneuver": data["required_maneuver"],
            })

            if (k + 1) % max(1, n // 10) == 0:
                print(f"{split}: generated {k + 1}/{n}")

    gen_split("train", args.new_train, train_start, SCENARIO_WEIGHTS_TRAIN)
    gen_split("eval", args.new_eval, eval_start, SCENARIO_WEIGHTS_EVAL)

    save_summary_csv(out_root, rows)

    meta = {
        "schema_version": "LaneDiff-Synth-v3.0",
        "output_dir": str(out_root),
        "include_existing": args.include_existing,
        "new_train": args.new_train,
        "new_eval": args.new_eval,
        "total_train_json": len(list(train_dir.glob("*.json"))),
        "total_eval_json": len(list(eval_dir.glob("*.json"))),
        "map_channels": 13,
        "map_resolution": MAP_RES,
        "horizon": HORIZON,
        "bounds_min": BOUNDS_MIN.tolist(),
        "bounds_max": BOUNDS_MAX.tolist(),
        "scenario_types": SCENARIO_TYPES,
        "purpose": "v3 diagnostic benchmark for feasibility-aware lane-conditioned diffusion planning",
    }
    write_json(out_root / "dataset_metadata.json", meta)

    if args.preview_count > 0:
        visualize_dataset(out_root, args.preview_count)

    print("=" * 80)
    print("LaneDiff-Synth v3 generation complete")
    print(f"Output root     : {out_root}")
    print(f"Train JSON      : {len(list(train_dir.glob('*.json')))}")
    print(f"Eval JSON       : {len(list(eval_dir.glob('*.json')))}")
    print(f"Summary CSV     : {out_root / 'v3_generation_summary.csv'}")
    print(f"Metadata        : {out_root / 'dataset_metadata.json'}")
    if args.preview_count > 0:
        print(f"Preview folder  : {out_root / 'preview'}")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="lane_diff_synth_v3")
    parser.add_argument("--include_existing", default="none",
                        help="Use 'none' or a dataset root such as lane_diff_synth_v2_1.")
    parser.add_argument("--new_train", type=int, default=24000)
    parser.add_argument("--new_eval", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--preview_count", type=int, default=32)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max_attempts_per_sample", type=int, default=100)
    parser.add_argument("--ego_radius", type=float, default=1.0)
    parser.add_argument("--safety_margin", type=float, default=0.5)
    parser.add_argument("--visualize_only", action="store_true")
    args = parser.parse_args()

    if args.visualize_only:
        visualize_dataset(Path(args.output_dir), args.preview_count)
    else:
        generate_dataset(args)


if __name__ == "__main__":
    main()
