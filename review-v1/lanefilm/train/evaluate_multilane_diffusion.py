"""
Evaluation script for lane-aware multi-lane diffusion planning.

Copy to:
    train/evaluate_multilane_diffusion.py

Quick weekly-report evaluation:
    python -m train.evaluate_multilane_diffusion \
      --dataset_dir lane_diff_synth_v1 \
      --checkpoint ckpt/best_multilane_diffusion.ckpt \
      --num_eval 100 \
      --num_visual 16 \
      --map_resolution 96 \
      --use_cache \
      --out_dir weekly_eval/best_ckpt_eval_100

Full eval:
    python -m train.evaluate_multilane_diffusion \
      --dataset_dir lane_diff_synth_v1 \
      --checkpoint ckpt/best_multilane_diffusion.ckpt \
      --num_eval 0 \
      --num_visual 24 \
      --map_resolution 96 \
      --use_cache \
      --out_dir weekly_eval/best_ckpt_full_eval
"""

from __future__ import annotations

from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

import argparse
import math
import random
from typing import Any, Dict, List, Tuple

import numpy as np
import torch


def project_path(path_str: str | None) -> Path | None:
    if path_str is None:
        return None
    p = Path(path_str)
    return p if p.is_absolute() else ROOT / p


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def dataset_split_dirs(root: Path) -> Tuple[Path, Path | None]:
    train_dir = root / "train"
    eval_dir = root / "eval"
    if train_dir.exists():
        return train_dir, eval_dir if eval_dir.exists() else None
    return root, None


# -------------------------------------------------------------------------
# Metrics
# -------------------------------------------------------------------------

def _safe_angle_diff(theta: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(theta), np.cos(theta))


def average_displacement_error(pred_path: np.ndarray, expert: np.ndarray) -> float:
    n = min(len(pred_path), len(expert))
    if n == 0:
        return float("inf")
    return float(np.mean(np.linalg.norm(pred_path[:n] - expert[:n], axis=1)))


def final_displacement_error(pred_path: np.ndarray, goal: np.ndarray) -> float:
    if len(pred_path) == 0:
        return float("inf")
    return float(np.linalg.norm(pred_path[-1] - goal))


def heading_smoothness(pred_path: np.ndarray, trim: int = 3) -> float:
    if len(pred_path) < 6:
        return 0.0
    path = np.asarray(pred_path, dtype=np.float32)
    step = np.linalg.norm(np.diff(path, axis=0), axis=1)
    keep = np.concatenate([[True], step > 1e-3])
    path = path[keep]
    if len(path) < 6:
        return 0.0
    diff = np.diff(path, axis=0)
    theta = np.arctan2(diff[:, 1], diff[:, 0])
    dtheta = np.abs(_safe_angle_diff(np.diff(theta)))
    if len(dtheta) > 2 * trim:
        dtheta = dtheta[trim:-trim]
    if len(dtheta) == 0:
        return 0.0
    return float(np.mean(dtheta))


def c1_continuity_error(pred_path: np.ndarray, trim: int = 3) -> float:
    """Robust C1 proxy: 95th percentile heading change after trimming endpoints."""
    if len(pred_path) < 6:
        return 0.0
    path = np.asarray(pred_path, dtype=np.float32)
    step = np.linalg.norm(np.diff(path, axis=0), axis=1)
    keep = np.concatenate([[True], step > 1e-3])
    path = path[keep]
    if len(path) < 6:
        return 0.0
    diff = np.diff(path, axis=0)
    theta = np.arctan2(diff[:, 1], diff[:, 0])
    dtheta = np.abs(_safe_angle_diff(np.diff(theta)))
    if len(dtheta) > 2 * trim:
        dtheta = dtheta[trim:-trim]
    if len(dtheta) == 0:
        return 0.0
    return float(np.percentile(dtheta, 95))


def acceleration_cost(pred_path: np.ndarray) -> float:
    if len(pred_path) < 3:
        return 0.0
    vel = np.diff(pred_path, axis=0)
    acc = np.diff(vel, axis=0)
    if len(acc) == 0:
        return 0.0
    return float(np.mean(np.linalg.norm(acc, axis=1)))


def jerk_cost(pred_path: np.ndarray) -> float:
    if len(pred_path) < 4:
        return 0.0
    vel = np.diff(pred_path, axis=0)
    acc = np.diff(vel, axis=0)
    jerk = np.diff(acc, axis=0)
    if len(jerk) == 0:
        return 0.0
    return float(np.mean(np.linalg.norm(jerk, axis=1)))


def nearest_lane_deviation(pred_path: np.ndarray, lanes: List[Dict[str, Any]]) -> float:
    lane_points = []
    for lane in lanes:
        pts = lane.get("centerline", None)
        if pts is not None and len(pts) > 0:
            lane_points.append(np.asarray(pts, dtype=np.float32))
    if len(lane_points) == 0 or len(pred_path) == 0:
        return float("inf")
    lane_points = np.concatenate(lane_points, axis=0)
    dists = []
    for p in pred_path:
        d = np.linalg.norm(lane_points - p[None, :], axis=1)
        dists.append(np.min(d))
    return float(np.mean(dists))


def _path_to_raster_indices(path: np.ndarray, bounds_min: np.ndarray, bounds_max: np.ndarray, H: int, W: int):
    xs = ((path[:, 0] - bounds_min[0]) / (bounds_max[0] - bounds_min[0] + 1e-8) * (W - 1))
    ys = ((path[:, 1] - bounds_min[1]) / (bounds_max[1] - bounds_min[1] + 1e-8) * (H - 1))
    outside = (xs < 0) | (xs >= W) | (ys < 0) | (ys >= H)
    xs_clip = np.clip(xs.astype(np.int64), 0, W - 1)
    ys_clip = np.clip(ys.astype(np.int64), 0, H - 1)
    return xs_clip, ys_clip, outside


def _point_segment_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    return float(_polyline_min_distances(point[None, :], np.stack([a, b], axis=0))[0])


def _polyline_min_distances(points: np.ndarray, centerline: np.ndarray) -> np.ndarray:
    centerline = np.asarray(centerline, dtype=float)
    if centerline.ndim != 2 or centerline.shape[1] < 2 or len(centerline) < 2:
        return np.full(len(points), np.inf, dtype=float)
    points = np.asarray(points, dtype=float)[:, :2]
    seg_a = centerline[:-1, :2]
    seg_b = centerline[1:, :2]
    seg = seg_b - seg_a
    denom = np.sum(seg * seg, axis=1)
    denom = np.where(denom <= 1e-12, 1e-12, denom)
    diff = points[:, None, :] - seg_a[None, :, :]
    t = np.sum(diff * seg[None, :, :], axis=2) / denom[None, :]
    t = np.clip(t, 0.0, 1.0)
    proj = seg_a[None, :, :] + t[:, :, None] * seg[None, :, :]
    dists = np.linalg.norm(points[:, None, :] - proj, axis=2)
    return np.min(dists, axis=1)


def _point_in_polygon(point: np.ndarray, polygon: np.ndarray, eps: float = 1e-6) -> bool:
    if polygon.ndim != 2 or polygon.shape[0] < 3:
        return False
    a = polygon
    b = np.roll(polygon, -1, axis=0)
    for pa, pb in zip(a, b):
        if _point_segment_distance(point, pa, pb) <= eps:
            return True
    x, y = float(point[0]), float(point[1])
    inside = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        crosses = ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
        if crosses:
            inside = not inside
        j = i
    return inside


def _lane_polygon(lane: Dict[str, Any]) -> np.ndarray | None:
    left = np.asarray(lane.get("left_boundary", []), dtype=float)
    right = np.asarray(lane.get("right_boundary", []), dtype=float)
    if (
        left.ndim != 2 or right.ndim != 2
        or len(left) < 2 or len(right) < 2
        or left.shape[1] < 2 or right.shape[1] < 2
    ):
        return None
    left = left[:, :2]
    right = right[:, :2]
    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        return None
    return np.vstack([right, left[::-1]])


def world_offroad_rate(pred_path: np.ndarray, scenario: Dict[str, Any]) -> float:
    if len(pred_path) == 0:
        return 1.0
    lanes = scenario.get("lanes", []) or []
    default_width = float(scenario.get("lane_width", 3.5))
    min_dist = np.full(len(pred_path), np.inf, dtype=float)
    allowed = np.zeros(len(pred_path), dtype=float)
    for lane in lanes:
        center = np.asarray(lane.get("centerline", []), dtype=float)
        if center.ndim != 2 or len(center) < 2 or center.shape[1] < 2:
            polygon = _lane_polygon(lane)
            if polygon is not None:
                for i, point in enumerate(pred_path):
                    if _point_in_polygon(point, polygon):
                        allowed[i] = max(allowed[i], 1.0)
            continue
        width = float(lane.get("width", lane.get("lane_width", default_width)))
        dist = _polyline_min_distances(pred_path, center[:, :2])
        min_dist = np.minimum(min_dist, dist)
        allowed = np.maximum(allowed, (dist <= width * 0.5 + 1e-6).astype(float))
    offroad = allowed < 0.5
    return float(np.mean(offroad))


def _agent_point_collision(point: np.ndarray, agent: Dict[str, Any], margin: float = 0.0) -> bool:
    if "x" not in agent or "y" not in agent:
        return False
    center = np.array([float(agent["x"]), float(agent["y"])], dtype=float)
    delta = point - center
    if "radius" in agent and np.isfinite(float(agent["radius"])):
        return float(np.linalg.norm(delta)) <= float(agent["radius"]) + margin
    yaw = agent.get("yaw_rad", None)
    if yaw is None and agent.get("yaw_deg", None) is not None:
        yaw = math.radians(float(agent["yaw_deg"]))
    yaw = float(yaw) if yaw is not None else 0.0
    cos_yaw = math.cos(-yaw)
    sin_yaw = math.sin(-yaw)
    local_x = cos_yaw * delta[0] - sin_yaw * delta[1]
    local_y = sin_yaw * delta[0] + cos_yaw * delta[1]
    half_length = 0.5 * float(agent.get("length", 0.8)) + margin
    half_width = 0.5 * float(agent.get("width", 0.8)) + margin
    return abs(local_x) <= half_length and abs(local_y) <= half_width


def world_collision_rate(pred_path: np.ndarray, scenario: Dict[str, Any]) -> float:
    if len(pred_path) == 0:
        return 1.0
    agents: List[Dict[str, Any]] = []
    for key in ("static_obstacles", "dynamic_obstacles", "pedestrians"):
        agents.extend(scenario.get(key, []) or [])
    if not agents:
        return 0.0
    collision = [any(_agent_point_collision(point, agent) for agent in agents if isinstance(agent, dict)) for point in pred_path]
    return float(np.mean(collision))


def raster_offroad_rate(pred_path: np.ndarray, cond_map: np.ndarray, bounds_min: np.ndarray, bounds_max: np.ndarray, drivable_channel: int = 3) -> float:
    if len(pred_path) == 0:
        return 1.0
    drivable = cond_map[drivable_channel]
    H, W = drivable.shape
    xs, ys, outside = _path_to_raster_indices(pred_path, bounds_min, bounds_max, H, W)
    values = drivable[ys, xs]
    offroad = outside | (values < 0.5)
    return float(np.mean(offroad))


def raster_collision_rate(pred_path: np.ndarray, cond_map: np.ndarray, bounds_min: np.ndarray, bounds_max: np.ndarray, obstacle_channel: int = 0) -> float:
    if len(pred_path) == 0:
        return 1.0
    obstacle = cond_map[obstacle_channel]
    H, W = obstacle.shape
    xs, ys, outside = _path_to_raster_indices(pred_path, bounds_min, bounds_max, H, W)
    values = obstacle[ys, xs]
    collision = (~outside) & (values > 0.5)
    return float(np.mean(collision))


def compute_metrics(pred_path: np.ndarray, data: Dict[str, Any], dataset, args) -> Dict[str, float]:
    expert = data["expert"]
    goal = data["goal"]
    cond_map = data["map"]
    scenario = data.get("scenario", {}) or {}
    if (
        scenario.get("trajectory_parameterization") == "normalized_arc_length"
        and scenario.get("temporal_semantics") == "none"
    ):
        raise RuntimeError(
            "LaneDiff-Synth Spatial V4.4 must be evaluated with "
            "analysis/evaluate_v44_spatial_k1.py.  The legacy evaluator reports "
            "unsupported acceleration/jerk proxies and does not implement the "
            "pre-specified route-aware spatial SSR."
        )
    ade = average_displacement_error(pred_path, expert)
    fde = final_displacement_error(pred_path, goal)
    if scenario:
        collision = world_collision_rate(pred_path, scenario)
        offroad_world = world_offroad_rate(pred_path, scenario)
        offroad_raster = raster_offroad_rate(pred_path, cond_map, dataset.bounds_min, dataset.bounds_max)
        offroad = min(offroad_world, offroad_raster)
    else:
        collision = raster_collision_rate(pred_path, cond_map, dataset.bounds_min, dataset.bounds_max)
        offroad = raster_offroad_rate(pred_path, cond_map, dataset.bounds_min, dataset.bounds_max)
    lane_dev = nearest_lane_deviation(pred_path, data["lanes"])
    head_smooth = heading_smoothness(pred_path)
    c1 = c1_continuity_error(pred_path)
    acc = acceleration_cost(pred_path)
    jerk = jerk_cost(pred_path)
    success = int(
        ade <= args.ade_thr
        and fde <= args.fde_thr
        and collision <= args.collision_thr
        and offroad <= args.offroad_thr
        and lane_dev <= args.lane_dev_thr
        and c1 <= args.c1_thr
    )
    strict_success = int(
        ade <= min(args.ade_thr, 3.0)
        and fde <= min(args.fde_thr, 3.0)
        and collision <= 0.0
        and offroad <= min(args.offroad_thr, 0.05)
        and lane_dev <= min(args.lane_dev_thr, 2.0)
        and c1 <= min(args.c1_thr, 0.5)
    )
    return {
        "success": success,
        "strict_success": strict_success,
        "ade": ade,
        "fde": fde,
        "collision_rate": collision,
        "offroad_rate": offroad,
        "lane_deviation": lane_dev,
        "heading_smoothness": head_smooth,
        "c1_error": c1,
        "acceleration_cost": acc,
        "jerk_cost": jerk,
    }


# -------------------------------------------------------------------------
# Model loading
# -------------------------------------------------------------------------

def strip_module_prefix(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in state.items():
        if k.startswith("module."):
            k = k[len("module."):]
        out[k] = v
    return out


def extract_state_dict(ckpt: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for k in ["model_state_dict", "state_dict", "net", "model", "ema_model_state_dict", "ema_state_dict"]:
            if k in ckpt and isinstance(ckpt[k], dict):
                return strip_module_prefix(ckpt[k])
        if all(torch.is_tensor(v) for v in ckpt.values()):
            return strip_module_prefix(ckpt)
        for k, v in ckpt.items():
            if isinstance(v, dict) and len(v) > 0 and all(torch.is_tensor(x) for x in v.values()):
                print(f"Using nested checkpoint key: {k}")
                return strip_module_prefix(v)
    raise ValueError("Could not find model state_dict inside checkpoint.")


def build_model_and_policy(args, dataset, device):
    from config.plane_continuous import PlaneContinuousConfig
    from core.networks.embedUnet import ConditionalUnet1D
    from core.diffusion.builder import build_noise_scheduler_from_config
    from core.diffusion.policy import PlaneDiffusionPolicy

    config = PlaneContinuousConfig()
    config.horizon = args.horizon
    config.action_dim = 2
    config.network_config["cnn_config"]["in_channels"] = dataset.map_channels
    config.network_config["cnn_config"]["image_size"] = args.map_resolution
    if "unet_config" in config.network_config:
        if "action_horizon" in config.network_config["unet_config"]:
            config.network_config["unet_config"]["action_horizon"] = args.horizon
        if "horizon" in config.network_config["unet_config"]:
            config.network_config["unet_config"]["horizon"] = args.horizon
    config.normalizer = {"min": dataset.bounds_min.tolist(), "max": dataset.bounds_max.tolist()}
    config_dict = config.to_dict()
    cnn_dim = config.network_config["cnn_config"]["output_dim"]
    net = ConditionalUnet1D(input_dim=2, global_cond_dim=cnn_dim, network_config=config.network_config, is_cnn=config.is_CNN)

    checkpoint = project_path(args.checkpoint)
    print(f"Loading checkpoint: {checkpoint}")
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = extract_state_dict(ckpt)
    missing, unexpected = net.load_state_dict(state, strict=False)
    if len(missing) > 0:
        print(f"Warning: missing keys: {len(missing)}")
        print(missing[:10])
    if len(unexpected) > 0:
        print(f"Warning: unexpected keys: {len(unexpected)}")
        print(unexpected[:10])
    net = net.to(device)
    net.eval()
    noise_scheduler = build_noise_scheduler_from_config(config_dict)
    policy = PlaneDiffusionPolicy(model=net, noise_scheduler=noise_scheduler, config=config_dict, device=device)
    return net, policy, config, config_dict


# -------------------------------------------------------------------------
# Evaluation helpers
# -------------------------------------------------------------------------

def maybe_unnormalize_prediction(pred_path: np.ndarray, dataset, mode: str) -> np.ndarray:
    if mode == "no":
        return pred_path
    if mode == "yes":
        return dataset.unnormalize_xy(pred_path)
    if np.isfinite(pred_path).all() and np.nanmax(np.abs(pred_path)) <= 1.5:
        return dataset.unnormalize_xy(pred_path)
    return pred_path


def evaluate_one(policy, dataset, idx: int, args, device: str):
    data = dataset.get_plot_data(idx)
    obs = {"env": np.concatenate([data["start"], data["goal"]], axis=0), "map": data["map"]}
    best_record = None
    for sample_id in range(args.samples_per_scenario):
        generator = torch.Generator(device=device)
        generator.manual_seed(args.seed + idx * 1009 + sample_id)
        x0 = torch.randn(1, args.horizon, 2, device=device, generator=generator)
        with torch.no_grad():
            pred_path, _ = policy.predict_action(obs, x0)
        pred_path = np.asarray(pred_path, dtype=np.float32)
        pred_path = maybe_unnormalize_prediction(pred_path, dataset, args.pred_is_normalized)
        metrics = compute_metrics(pred_path, data, dataset, args)
        record = {"idx": idx, "sample_id": sample_id, "scenario_type": data["scenario_type"], "file": data.get("file", ""), "pred_path": pred_path, "data": data, **metrics}
        if best_record is None:
            best_record = record
        else:
            old_key = (-best_record["success"], best_record["ade"], best_record["offroad_rate"], best_record["lane_deviation"])
            new_key = (-record["success"], record["ade"], record["offroad_rate"], record["lane_deviation"])
            if new_key < old_key:
                best_record = record
    return best_record


def select_indices(dataset, args) -> List[int]:
    total = len(dataset)
    if args.num_eval is None or args.num_eval <= 0 or args.num_eval >= total:
        return list(range(total))
    rng = np.random.default_rng(args.seed)
    if args.selection == "first":
        return list(range(args.num_eval))
    if args.selection == "random":
        return sorted(rng.choice(total, size=args.num_eval, replace=False).tolist())
    by_type: Dict[str, List[int]] = {}
    for i in range(total):
        try:
            t = dataset.get_plot_data(i)["scenario_type"]
        except Exception:
            t = "unknown"
        by_type.setdefault(t, []).append(i)
    selected = []
    per_type = max(1, args.num_eval // max(1, len(by_type)))
    for _, ids in by_type.items():
        ids = ids.copy()
        rng.shuffle(ids)
        selected.extend(ids[:per_type])
    if len(selected) < args.num_eval:
        used = set(selected)
        remaining = [i for i in range(total) if i not in used]
        rng.shuffle(remaining)
        selected.extend(remaining[: args.num_eval - len(selected)])
    return sorted(selected[:args.num_eval])


def write_csvs(records: List[Dict[str, Any]], out_dir: Path):
    import pandas as pd
    rows = []
    for r in records:
        rows.append({
            "idx": r["idx"], "sample_id": r["sample_id"], "scenario_type": r["scenario_type"],
            "success": r["success"], "strict_success": r["strict_success"],
            "ade": r["ade"], "fde": r["fde"], "collision_rate": r["collision_rate"],
            "offroad_rate": r["offroad_rate"], "lane_deviation": r["lane_deviation"],
            "heading_smoothness": r["heading_smoothness"], "c1_error": r["c1_error"],
            "acceleration_cost": r["acceleration_cost"], "jerk_cost": r["jerk_cost"], "file": r["file"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_scenario_metrics.csv", index=False)
    numeric_cols = ["success", "strict_success", "ade", "fde", "collision_rate", "offroad_rate", "lane_deviation", "heading_smoothness", "c1_error", "acceleration_cost", "jerk_cost"]
    summary = df[numeric_cols].mean().to_frame().T
    summary.insert(0, "num_eval", len(df))
    summary.to_csv(out_dir / "summary_overall.csv", index=False)
    by_type = df.groupby("scenario_type")[numeric_cols].mean()
    by_type.insert(0, "num_eval", df.groupby("scenario_type").size())
    by_type.to_csv(out_dir / "summary_by_type.csv")
    return df, summary, by_type


# -------------------------------------------------------------------------
# Plotting
# -------------------------------------------------------------------------

def plot_scenario(record: Dict[str, Any], dataset, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = record["data"]
    pred = record["pred_path"]
    fig, ax = plt.subplots(figsize=(9, 7))
    for lane_i, lane in enumerate(data["lanes"]):
        pts = lane["centerline"]
        ax.plot(pts[:, 0], pts[:, 1], linewidth=1.7, linestyle="--" if lane_i == 0 else "-", label=f"Lane {lane_i}")
    cond = data["map"]
    extent = [dataset.bounds_min[0], dataset.bounds_max[0], dataset.bounds_min[1], dataset.bounds_max[1]]
    ax.imshow(cond[3], origin="lower", extent=extent, alpha=0.08, cmap="Greys")
    if cond[0].max() > 0:
        ax.imshow(cond[0], origin="lower", extent=extent, alpha=0.35, cmap="Reds")
    expert = data["expert"]
    ax.plot(expert[:, 0], expert[:, 1], color="blue", linewidth=2.5, label="Expert")
    ax.plot(pred[:, 0], pred[:, 1], color="orange", linewidth=2.5, label="Prediction")
    ax.scatter(data["start"][0], data["start"][1], marker="s", s=120, color="blue", label="Start")
    ax.scatter(data["goal"][0], data["goal"][1], marker="o", s=120, color="orange", label="Goal")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    ax.set_title(f"idx={record['idx']} | {record['scenario_type']} | success={record['success']} | ADE={record['ade']:.2f} | offroad={record['offroad_rate']:.2f} | lane={record['lane_deviation']:.2f} | C1={record['c1_error']:.2f}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_metric_plots(df, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    metrics = [("ade", "ADE (m)"), ("offroad_rate", "Off-road rate"), ("lane_deviation", "Lane deviation (m)"), ("c1_error", "Robust C1 error"), ("acceleration_cost", "Acceleration cost"), ("jerk_cost", "Jerk cost")]
    for col, title in metrics:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(df[col].values, bins=30)
        ax.set_title(f"Distribution of {title}")
        ax.set_xlabel(title)
        ax.set_ylabel("Count")
        ax.grid(True, alpha=0.25)
        fig.savefig(plots_dir / f"hist_{col}.png", dpi=170, bbox_inches="tight")
        plt.close(fig)
    if "scenario_type" in df.columns:
        grouped = df.groupby("scenario_type")["success"].mean()
        fig, ax = plt.subplots(figsize=(8, 5))
        grouped.plot(kind="bar", ax=ax)
        ax.set_ylim(0, 1)
        ax.set_title("Success rate by scenario type")
        ax.set_ylabel("Success rate")
        ax.grid(True, axis="y", alpha=0.25)
        fig.savefig(plots_dir / "success_by_type.png", dpi=170, bbox_inches="tight")
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(df["lane_deviation"], df["ade"], alpha=0.7)
    ax.set_xlabel("Lane deviation (m)")
    ax.set_ylabel("ADE (m)")
    ax.set_title("ADE vs lane deviation")
    ax.grid(True, alpha=0.25)
    fig.savefig(plots_dir / "scatter_ade_vs_lane_deviation.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def select_visual_records(records: List[Dict[str, Any]], num_visual: int) -> List[Dict[str, Any]]:
    if num_visual <= 0:
        return []
    selected = []
    used = set()
    def add(r):
        if r["idx"] not in used:
            selected.append(r)
            used.add(r["idx"])
    by_type = {}
    for r in records:
        by_type.setdefault(r["scenario_type"], []).append(r)
    for _, rs in by_type.items():
        rs_sorted = sorted(rs, key=lambda x: (x["success"], -x["ade"]))
        add(rs_sorted[-1])
    for r in sorted(records, key=lambda x: (-x["success"], x["ade"], x["offroad_rate"])):
        add(r)
        if len(selected) >= num_visual:
            return selected
    for r in sorted(records, key=lambda x: (x["success"], -x["ade"], -x["offroad_rate"])):
        add(r)
        if len(selected) >= num_visual:
            return selected
    return selected[:num_visual]


def make_montage(image_paths: List[Path], out_path: Path, cols: int = 4) -> None:
    from PIL import Image, ImageOps
    if len(image_paths) == 0:
        return
    thumbs = []
    for p in image_paths:
        img = Image.open(p).convert("RGB")
        img.thumbnail((520, 420))
        img = ImageOps.expand(img, border=8, fill="white")
        thumbs.append(img)
    w = max(i.width for i in thumbs)
    h = max(i.height for i in thumbs)
    rows = math.ceil(len(thumbs) / cols)
    canvas = Image.new("RGB", (cols * w, rows * h), "white")
    for i, img in enumerate(thumbs):
        canvas.paste(img, ((i % cols) * w, (i // cols) * h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def write_markdown_report(df, summary, by_type, out_dir: Path, args) -> None:
    overall = summary.iloc[0].to_dict()
    best_rows = df.sort_values(["success", "ade"], ascending=[False, True]).head(5)
    worst_rows = df.sort_values(["success", "ade"], ascending=[True, False]).head(5)
    lines = []
    lines.append("# Weekly Evaluation Report: Lane-aware Diffusion Planner")
    lines.append("")
    lines.append("## Evaluation setup")
    lines.append("")
    lines.append(f"- Dataset: `{args.dataset_dir}`")
    lines.append(f"- Checkpoint: `{args.checkpoint}`")
    lines.append(f"- Evaluated scenarios: **{int(overall['num_eval'])}**")
    lines.append(f"- Samples per scenario: **{args.samples_per_scenario}**")
    lines.append(f"- Map resolution: **{args.map_resolution}**")
    lines.append("")
    lines.append("## Overall metrics")
    lines.append("")
    lines.append(f"- Success rate: **{overall['success']:.3f}**")
    lines.append(f"- Strict success rate: **{overall['strict_success']:.3f}**")
    lines.append(f"- ADE: **{overall['ade']:.3f} m**")
    lines.append(f"- FDE: **{overall['fde']:.3f} m**")
    lines.append(f"- Off-road rate: **{overall['offroad_rate']:.3f}**")
    lines.append(f"- Collision rate: **{overall['collision_rate']:.3f}**")
    lines.append(f"- Lane deviation: **{overall['lane_deviation']:.3f} m**")
    lines.append(f"- Robust C1 continuity error: **{overall['c1_error']:.3f}**")
    lines.append(f"- Acceleration cost: **{overall['acceleration_cost']:.3f}**")
    lines.append(f"- Jerk cost: **{overall['jerk_cost']:.3f}**")
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append("The evaluation measures whether the generated diffusion trajectory is close to the expert path, stays inside the drivable region, remains near lane centerlines, avoids obstacles, and maintains smooth heading continuity.")
    lines.append("")
    lines.append("For the weekly report, emphasize **ADE**, **off-road rate**, **lane deviation**, and **C1 continuity**. FDE may be less informative if the policy hard-clamps the final point to the goal.")
    lines.append("")
    lines.append("## Metrics by scenario type")
    lines.append("")
    lines.append(by_type.to_markdown())
    lines.append("")
    lines.append("## Best examples")
    lines.append("")
    lines.append(best_rows[["idx", "scenario_type", "success", "ade", "offroad_rate", "lane_deviation", "c1_error"]].to_markdown(index=False))
    lines.append("")
    lines.append("## Worst examples")
    lines.append("")
    lines.append(worst_rows[["idx", "scenario_type", "success", "ade", "offroad_rate", "lane_deviation", "c1_error"]].to_markdown(index=False))
    lines.append("")
    lines.append("## Files produced")
    lines.append("")
    lines.append("- `per_scenario_metrics.csv`: metric for every evaluated scenario")
    lines.append("- `summary_overall.csv`: overall evaluation summary")
    lines.append("- `summary_by_type.csv`: scenario-type evaluation")
    lines.append("- `plots/`: metric distributions and success-by-type plot")
    lines.append("- `visuals/`: selected qualitative examples")
    lines.append("- `visuals/montage_selected.png`: montage for presentation")
    (out_dir / "weekly_report_summary.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", default="lane_diff_synth_v1")
    parser.add_argument("--checkpoint", default="ckpt/best_multilane_diffusion.ckpt")
    parser.add_argument("--out_dir", default="weekly_eval/multilane_eval")
    parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument("--map_resolution", type=int, default=96)
    parser.add_argument("--num_eval", type=int, default=100, help="0 means full eval set")
    parser.add_argument("--selection", choices=["balanced", "random", "first"], default="balanced")
    parser.add_argument("--num_visual", type=int, default=16)
    parser.add_argument("--samples_per_scenario", type=int, default=1)
    parser.add_argument("--num_shards", type=int, default=1, help="Split evaluation into N shards")
    parser.add_argument("--shard_id", type=int, default=0, help="Shard id in [0, num_shards-1]")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--use_cache", action="store_true")
    parser.add_argument("--cache_dir", default="cache/multilane_raster")
    parser.add_argument("--pred_is_normalized", choices=["auto", "yes", "no"], default="auto")
    parser.add_argument("--ade_thr", type=float, default=5.0)
    parser.add_argument("--fde_thr", type=float, default=5.0)
    parser.add_argument("--collision_thr", type=float, default=0.0)
    parser.add_argument("--offroad_thr", type=float, default=0.10)
    parser.add_argument("--lane_dev_thr", type=float, default=3.0)
    parser.add_argument("--c1_thr", type=float, default=1.5)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = project_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    print("=" * 80)
    print("Lane-aware diffusion evaluation")
    print(f"ROOT       : {ROOT}")
    print(f"Dataset    : {project_path(args.dataset_dir)}")
    print(f"Checkpoint : {project_path(args.checkpoint)}")
    print(f"Output dir : {out_dir}")
    print(f"Device     : {device}")
    print("=" * 80)

    from core.datasets.multilane_json_dataset import MultiLaneJsonDataset
    root = project_path(args.dataset_dir)
    train_dir, eval_dir = dataset_split_dirs(root)
    train_base = MultiLaneJsonDataset(train_dir, horizon=args.horizon, map_resolution=args.map_resolution, use_cache=args.use_cache, cache_dir=project_path(args.cache_dir), cache_name=f"train_h{args.horizon}_r{args.map_resolution}")
    eval_source = eval_dir if eval_dir is not None else train_dir
    eval_dataset = MultiLaneJsonDataset(eval_source, horizon=args.horizon, map_resolution=args.map_resolution, bounds=(train_base.bounds_min, train_base.bounds_max), use_cache=args.use_cache, cache_dir=project_path(args.cache_dir), cache_name=f"eval_h{args.horizon}_r{args.map_resolution}" if eval_dir is not None else f"train_h{args.horizon}_r{args.map_resolution}")

    print(f"Train source: {train_dir}")
    print(f"Eval source : {eval_source}")
    print(f"Eval size   : {len(eval_dataset)}")
    print(f"Bounds      : {eval_dataset.bounds_min} / {eval_dataset.bounds_max}")

    _, policy, _, _ = build_model_and_policy(args, eval_dataset, device)
    indices = select_indices(eval_dataset, args)

    if args.num_shards > 1:
        assert 0 <= args.shard_id < args.num_shards
        full_count = len(indices)
        indices = indices[args.shard_id::args.num_shards]
        print(
            f"Shard evaluation: shard_id={args.shard_id}, "
            f"num_shards={args.num_shards}, "
            f"full_count={full_count}, shard_count={len(indices)}"
        )
    print(f"Evaluating {len(indices)} scenarios...")

    records = []
    for count, idx in enumerate(indices, start=1):
        rec = evaluate_one(policy, eval_dataset, idx, args, device)
        records.append(rec)
        if count % 10 == 0 or count == len(indices):
            print(f"[{count}/{len(indices)}] success={rec['success']} ADE={rec['ade']:.3f} offroad={rec['offroad_rate']:.3f} lane={rec['lane_deviation']:.3f} C1={rec['c1_error']:.3f}")

    df, summary, by_type = write_csvs(records, out_dir)
    make_metric_plots(df, out_dir)

    visual_records = select_visual_records(records, args.num_visual)
    visual_paths = []
    visuals_dir = out_dir / "visuals"
    visuals_dir.mkdir(parents=True, exist_ok=True)
    for i, rec in enumerate(visual_records):
        name = f"{i:02d}_idx{rec['idx']:05d}_{rec['scenario_type']}_succ{rec['success']}_ade{rec['ade']:.2f}_off{rec['offroad_rate']:.2f}.png"
        out_path = visuals_dir / name
        plot_scenario(rec, eval_dataset, out_path)
        visual_paths.append(out_path)
    make_montage(visual_paths, visuals_dir / "montage_selected.png", cols=4)
    write_markdown_report(df, summary, by_type, out_dir, args)

    overall = summary.iloc[0].to_dict()
    print("=" * 80)
    print("Evaluation complete.")
    print(f"Success rate       : {overall['success']:.3f}")
    print(f"Strict success rate: {overall['strict_success']:.3f}")
    print(f"Mean ADE           : {overall['ade']:.3f}")
    print(f"Mean offroad       : {overall['offroad_rate']:.3f}")
    print(f"Mean lane deviation: {overall['lane_deviation']:.3f}")
    print(f"Mean C1 error      : {overall['c1_error']:.3f}")
    print(f"Results saved to   : {out_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
