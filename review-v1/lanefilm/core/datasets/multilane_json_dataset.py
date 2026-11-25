"""
LaneDiff-Synth v2 compatible dataset loader.

Copy to:
    core/datasets/multilane_json_dataset.py

It is backward compatible with v1 JSONs, but supports v2 fields:
    scenario_type: lane_follow_clear | lane_change_route | lane_change_obstacle
    source_lane_id, target_lane_id
    lane_change_start_s, lane_change_end_s, obstacle_s
    route_command, lane_change_direction
    rectangular static_vehicle obstacles

Raster condition channels, shape (13, H, W):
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
    12 lane-change direction map (-1 lower lane, 0 keep, +1 higher lane)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from core.datasets.raster_schema import RASTER_SCHEMA_V43


def _load_cache_mmap_safe(cache_path):
    """
    Load large PyTorch cache with mmap when supported.
    This reduces CPU RAM pressure for large tensor caches.
    Falls back to normal torch.load on older PyTorch versions.
    """
    try:
        return torch.load(
            cache_path,
            map_location="cpu",
            mmap=True,
            weights_only=False,
        )
    except TypeError:
        try:
            return torch.load(cache_path, map_location="cpu", weights_only=False)
        except TypeError:
            return _load_cache_mmap_safe(cache_path)
    except RuntimeError as e:
        msg = str(e).lower()
        if "mmap" in msg or "mmap can only be used" in msg:
            try:
                return torch.load(cache_path, map_location="cpu", weights_only=False)
            except TypeError:
                return _load_cache_mmap_safe(cache_path)
        raise



def to_xy_array(points: Any) -> np.ndarray:
    if points is None:
        return np.zeros((0, 2), dtype=np.float32)
    if isinstance(points, dict):
        if "points" in points:
            return to_xy_array(points["points"])
        if "states" in points:
            return to_xy_array(points["states"])
        if "xy" in points:
            return to_xy_array(points["xy"])
        if "x" in points and "y" in points:
            return np.stack([np.asarray(points["x"]), np.asarray(points["y"])], axis=-1).astype(np.float32)
    if isinstance(points, list) and len(points) > 0:
        if isinstance(points[0], dict):
            xy = []
            for p in points:
                if "x" in p and "y" in p:
                    xy.append([p["x"], p["y"]])
                elif "position" in p:
                    xy.append([p["position"][0], p["position"][1]])
                elif "center" in p:
                    xy.append([p["center"][0], p["center"][1]])
            return np.asarray(xy, dtype=np.float32)
        arr = np.asarray(points, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return arr[:, :2].astype(np.float32)
    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return arr[:, :2].astype(np.float32)
    raise ValueError(f"Cannot convert point list to xy array: {type(points)}")


def point_from_any(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    if isinstance(value, dict):
        if "x" in value and "y" in value:
            return np.asarray([value["x"], value["y"]], dtype=np.float32)
        if "position" in value:
            return np.asarray(value["position"][:2], dtype=np.float32)
        if "center" in value:
            return np.asarray(value["center"][:2], dtype=np.float32)
    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim == 1 and arr.shape[0] >= 2:
        return arr[:2].astype(np.float32)
    return None


def resample_polyline(path: np.ndarray, n: int) -> np.ndarray:
    path = np.asarray(path, dtype=np.float32)
    if len(path) == 0:
        raise ValueError("empty path")
    if len(path) == 1:
        return np.repeat(path, n, axis=0).astype(np.float32)
    ds = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(ds)])
    if s[-1] < 1e-8:
        return np.repeat(path[:1], n, axis=0).astype(np.float32)
    q = np.linspace(0.0, s[-1], n)
    x = np.interp(q, s, path[:, 0])
    y = np.interp(q, s, path[:, 1])
    return np.stack([x, y], axis=-1).astype(np.float32)


def tangent_angles(points: np.ndarray) -> np.ndarray:
    if len(points) < 2:
        return np.zeros((len(points),), dtype=np.float32)
    g = np.gradient(points, axis=0)
    return np.arctan2(g[:, 1], g[:, 0]).astype(np.float32)


def curvature_values(points: np.ndarray) -> np.ndarray:
    if len(points) < 3:
        return np.zeros((len(points),), dtype=np.float32)
    dx = np.gradient(points[:, 0])
    dy = np.gradient(points[:, 1])
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    denom = (dx * dx + dy * dy) ** 1.5 + 1e-6
    return ((dx * ddy - dy * ddx) / denom).astype(np.float32)


def polyline_s(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    if len(points) < 2:
        return np.zeros((len(points),), dtype=np.float32)
    ds = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(ds)]).astype(np.float32)


def interp_polyline(points: np.ndarray, s_query: np.ndarray | float) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    s = polyline_s(points)
    if len(points) == 0:
        return np.zeros((2,), dtype=np.float32)
    if s[-1] < 1e-6:
        out = np.repeat(points[:1], np.asarray(s_query).size, axis=0)
        return out[0] if np.isscalar(s_query) else out
    q = np.asarray(s_query, dtype=np.float32)
    q = np.clip(q, 0.0, s[-1])
    x = np.interp(q, s, points[:, 0])
    y = np.interp(q, s, points[:, 1])
    out = np.stack([x, y], axis=-1).astype(np.float32)
    return out[0] if np.isscalar(s_query) else out


def parse_lane_id(value: Any, default: Optional[int] = None) -> Optional[int]:
    if value is None:
        return default
    try:
        return int(value)
    except Exception:
        return default


class MultiLaneJsonDataset(Dataset):
    def __init__(
        self,
        dataset_dir: str | Path,
        horizon: int = 48,
        map_resolution: int = 96,
        bounds: Optional[Tuple[Sequence[float], Sequence[float]]] = None,
        model_bounds: Optional[Tuple[Sequence[float], Sequence[float]]] = None,
        margin: float = 8.0,
        max_files: Optional[int] = None,
        use_cache: bool = False,
        cache_dir: str | Path = "cache/multilane_raster",
        cache_name: Optional[str] = None,
        representation: str = "absolute",
        include_pass_side: bool = False,
        pass_side_min_offset: float = 0.25,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)

        candidates = [
            self.dataset_dir,
            self.dataset_dir / "scenarios",
            self.dataset_dir / "train",
            self.dataset_dir / "eval",
        ]
        files: List[Path] = []
        for c in candidates:
            if c.exists():
                files = sorted(c.glob("scenario_*.json"))
                if files:
                    break
        if not files:
            for c in candidates:
                if c.exists():
                    files = [p for p in sorted(c.glob("*.json")) if "metadata" not in p.name.lower()]
                    if files:
                        break
        if len(files) == 0:
            raise FileNotFoundError(f"No scenario JSON files found in {self.dataset_dir}")
        if max_files is not None and max_files > 0:
            files = files[:max_files]

        self.files = files
        self.scenarios = [self._load_json(p) for p in self.files]
        self.horizon = int(horizon)
        self.map_resolution = int(map_resolution)
        self.map_channels = 13
        self.representation = str(representation)
        self.include_pass_side = bool(include_pass_side)
        self.pass_side_min_offset = float(pass_side_min_offset)
        if self.representation not in {"absolute", "relative_start"}:
            raise ValueError(f"Unsupported representation: {self.representation}")
        self.centerline_sigma_m = 0.8
        self.boundary_sigma_m = 0.5
        self.start_goal_sigma_m = 1.5

        if bounds is None:
            self.bounds_min, self.bounds_max = self._compute_bounds(margin)
        else:
            self.bounds_min = np.asarray(bounds[0], dtype=np.float32)
            self.bounds_max = np.asarray(bounds[1], dtype=np.float32)

        if model_bounds is None:
            if self.representation == "absolute":
                self.model_bounds_min = self.bounds_min.copy()
                self.model_bounds_max = self.bounds_max.copy()
            else:
                self.model_bounds_min, self.model_bounds_max = self._compute_model_bounds(margin)
        else:
            self.model_bounds_min = np.asarray(model_bounds[0], dtype=np.float32)
            self.model_bounds_max = np.asarray(model_bounds[1], dtype=np.float32)

        xs = np.linspace(self.bounds_min[0], self.bounds_max[0], self.map_resolution)
        ys = np.linspace(self.bounds_min[1], self.bounds_max[1], self.map_resolution)
        self.grid_x, self.grid_y = np.meshgrid(xs, ys)
        self.grid_x = self.grid_x.astype(np.float32)
        self.grid_y = self.grid_y.astype(np.float32)

        self.use_cache = bool(use_cache)
        self.cache_dir = Path(cache_dir)
        self.cache_name = cache_name or self._default_cache_name()
        self.cache_path = self.cache_dir / f"{self.cache_name}.pt"
        self.samples = None
        self.maps = None
        self.envs = None
        if self.use_cache:
            self._load_or_build_cache()

    def _load_json(self, path: Path) -> Dict[str, Any]:
        with open(path, "r") as f:
            sc = json.load(f)
        sc["_file"] = str(path)
        return sc

    def _default_cache_name(self) -> str:
        key = "|".join([
            str(self.dataset_dir.resolve()),
            str(len(self.files)),
            str(self.horizon),
            str(self.map_resolution),
            str(self.map_channels),
            self.representation,
            ",".join([f"{v:.4f}" for v in self.bounds_min.tolist()]),
            ",".join([f"{v:.4f}" for v in self.bounds_max.tolist()]),
            ",".join([f"{v:.4f}" for v in self.model_bounds_min.tolist()]),
            ",".join([f"{v:.4f}" for v in self.model_bounds_max.tolist()]),
        ])
        digest = hashlib.md5(key.encode("utf-8")).hexdigest()[:10]
        return f"{self.dataset_dir.name}_h{self.horizon}_r{self.map_resolution}_c{self.map_channels}_{digest}"

    def _cache_is_valid(self, data: Dict[str, Any]) -> bool:
        try:
            if int(data.get("horizon", -1)) != self.horizon:
                return False
            if int(data.get("map_resolution", -1)) != self.map_resolution:
                return False
            if int(data.get("map_channels", -1)) != self.map_channels:
                return False
            if str(data.get("representation", "absolute")) != self.representation:
                return False
            if "maps" not in data or int(data["maps"].shape[1]) != self.map_channels:
                return False
            cached_files = data.get("files", [])
            if len(cached_files) != len(self.files):
                return False
        except Exception:
            return False
        return True

    def _build_item(self, idx: int) -> Dict[str, torch.Tensor]:
        sc = self.scenarios[idx]
        lanes = self._lanes(sc)
        expert = self._expert(sc)
        start, goal = self._start_goal(sc, expert)
        cond = self._condition_map(sc, lanes, start, goal)
        sample_xy = self.world_to_model_xy(expert, start)
        env = np.concatenate([self.world_to_model_xy(start[None, :], start)[0], self.world_to_model_xy(goal[None, :], start)[0]], axis=0)
        return {
            "sample": torch.tensor(self.normalize_xy(sample_xy), dtype=torch.float32),
            "map": torch.tensor(cond, dtype=torch.float32),
            "env": torch.tensor(env, dtype=torch.float32),
        }

    def _load_or_build_cache(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if self.cache_path.exists():
            print(f"Loading tensor cache: {self.cache_path}")
            data = torch.load(self.cache_path, map_location="cpu", weights_only=False)
            if self._cache_is_valid(data):
                self.samples = data["samples"].float()
                self.maps = data["maps"].float()
                self.envs = data["envs"].float()
                return
            print(f"Cache metadata mismatch; rebuilding: {self.cache_path}")

        print(f"Building tensor cache: {self.cache_path}")
        samples, maps, envs = [], [], []
        for i in tqdm(range(len(self.scenarios)), desc=f"Caching {self.dataset_dir.name}"):
            item = self._build_item(i)
            samples.append(item["sample"])
            maps.append(item["map"])
            envs.append(item["env"])
        data = {
            "samples": torch.stack(samples, dim=0).contiguous(),
            "maps": torch.stack(maps, dim=0).contiguous(),
            "envs": torch.stack(envs, dim=0).contiguous(),
            "bounds_min": self.bounds_min.tolist(),
            "bounds_max": self.bounds_max.tolist(),
            "model_bounds_min": self.model_bounds_min.tolist(),
            "model_bounds_max": self.model_bounds_max.tolist(),
            "representation": self.representation,
            "horizon": self.horizon,
            "map_resolution": self.map_resolution,
            "map_channels": self.map_channels,
            "files": [str(p) for p in self.files],
        }
        tmp_path = self.cache_path.with_suffix(".tmp")
        torch.save(data, tmp_path)
        tmp_path.replace(self.cache_path)
        self.samples, self.maps, self.envs = data["samples"], data["maps"], data["envs"]
        print(f"Saved tensor cache: {self.cache_path}")

    def _compute_model_bounds(self, margin: float) -> Tuple[np.ndarray, np.ndarray]:
        mins = []
        maxs = []
        for sc in self.scenarios:
            expert = self._expert(sc)
            start, _ = self._start_goal(sc, expert)
            rel = self.world_to_model_xy(expert, start)
            mins.append(rel.min(axis=0))
            maxs.append(rel.max(axis=0))
        mins = np.asarray(mins, dtype=np.float32)
        maxs = np.asarray(maxs, dtype=np.float32)
        return mins.min(axis=0) - margin, maxs.max(axis=0) + margin

    def _lanes(self, sc: Dict[str, Any]) -> List[Dict[str, Any]]:
        lane_geom = sc.get("lane_geometry", sc.get("lanes", {}))
        lanes = lane_geom.get("lanes", lane_geom) if isinstance(lane_geom, dict) else lane_geom
        if not isinstance(lanes, list):
            return []
        out = []
        for i, lane in enumerate(lanes):
            if not isinstance(lane, dict):
                continue
            pts = lane.get("centerline_points") or lane.get("centerline") or lane.get("points") or lane.get("polyline")
            centerline = to_xy_array(pts)
            if len(centerline) < 2:
                continue
            width = float(lane.get("width", lane.get("lane_width", 3.5)))
            th = lane.get("tangent_angles")
            th = np.asarray(th, dtype=np.float32) if th is not None else tangent_angles(centerline)
            if len(th) != len(centerline):
                th = tangent_angles(centerline)
            kappa = lane.get("curvature")
            kappa = np.asarray(kappa, dtype=np.float32) if kappa is not None else curvature_values(centerline)
            if len(kappa) != len(centerline):
                kappa = curvature_values(centerline)
            lane_id = parse_lane_id(lane.get("id", lane.get("lane_id", i)), i)
            out.append({
                "id": lane_id,
                "index": i,
                "centerline": centerline.astype(np.float32),
                "width": width,
                "theta": th.astype(np.float32),
                "curvature": kappa.astype(np.float32),
                "s": polyline_s(centerline),
            })
        return out

    def _expert(self, sc: Dict[str, Any]) -> np.ndarray:
        traj = sc.get("expert_trajectory") or sc.get("trajectory") or sc.get("path") or sc.get("expert_path")
        if isinstance(traj, dict):
            pts = traj.get("points") or traj.get("states") or traj.get("xy") or traj
        else:
            pts = traj
        return resample_polyline(to_xy_array(pts), self.horizon)

    def _start_goal(self, sc: Dict[str, Any], expert: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        start = point_from_any(sc.get("start", sc.get("start_pose", sc.get("ego_start"))))
        goal = point_from_any(sc.get("goal", sc.get("goal_pose", sc.get("target"))))
        if start is None:
            start = expert[0]
        if goal is None:
            goal = expert[-1]
        return start.astype(np.float32), goal.astype(np.float32)

    def _compute_bounds(self, margin: float) -> Tuple[np.ndarray, np.ndarray]:
        pts = []
        for sc in self.scenarios:
            for lane in self._lanes(sc):
                pts.append(lane["centerline"])
            try:
                pts.append(self._expert(sc))
            except Exception:
                pass
            for ob in self._obstacles(sc):
                center = ob.get("center")
                if center is not None:
                    pts.append(np.asarray(center, dtype=np.float32).reshape(1, 2))
        if not pts:
            raise ValueError("Could not compute bounds from dataset")
        all_pts = np.concatenate(pts, axis=0)
        return (all_pts.min(axis=0) - margin).astype(np.float32), (all_pts.max(axis=0) + margin).astype(np.float32)

    def _gaussian(self, p: np.ndarray, sigma: float) -> np.ndarray:
        d2 = (self.grid_x - p[0]) ** 2 + (self.grid_y - p[1]) ** 2
        return np.exp(-d2 / (2.0 * sigma * sigma)).astype(np.float32)

    def _lane_fields(self, lanes: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
        H = W = self.map_resolution
        best_d = np.full((H, W), np.inf, dtype=np.float32)
        best_w = np.ones((H, W), dtype=np.float32) * 3.5
        best_cos = np.zeros((H, W), dtype=np.float32)
        best_sin = np.zeros((H, W), dtype=np.float32)
        best_k = np.zeros((H, W), dtype=np.float32)
        center_heat = np.zeros((H, W), dtype=np.float32)

        for lane in lanes:
            pts = lane["centerline"]
            theta = lane["theta"]
            kappa = lane["curvature"]
            if len(pts) > 250:
                step = max(1, len(pts) // 250)
                pts, theta, kappa = pts[::step], theta[::step], kappa[::step]
            for p, th, k in zip(pts, theta, kappa):
                d = np.sqrt((self.grid_x - p[0]) ** 2 + (self.grid_y - p[1]) ** 2)
                center_heat = np.maximum(center_heat, np.exp(-(d ** 2) / (2.0 * self.centerline_sigma_m ** 2)))
                mask = d < best_d
                best_d[mask] = d[mask]
                best_w[mask] = lane["width"]
                best_cos[mask] = np.cos(th)
                best_sin[mask] = np.sin(th)
                best_k[mask] = k

        drivable = (best_d <= best_w * 0.5).astype(np.float32)
        boundary = np.exp(-((np.abs(best_d - best_w * 0.5)) ** 2) / (2.0 * self.boundary_sigma_m ** 2))
        boundary = boundary.astype(np.float32) * (best_d <= best_w * 0.75).astype(np.float32)
        return {
            "drivable": drivable,
            "centerline": center_heat.astype(np.float32),
            "boundary": boundary,
            "cos": best_cos.astype(np.float32) * drivable,
            "sin": best_sin.astype(np.float32) * drivable,
            "curvature": np.tanh(best_k * 20.0).astype(np.float32) * drivable,
        }

    def _lane_by_id_or_index(self, lanes: List[Dict[str, Any]], lane_id: Optional[int]) -> Optional[Dict[str, Any]]:
        if lane_id is None or len(lanes) == 0:
            return None
        for lane in lanes:
            if lane["id"] == lane_id or lane["index"] == lane_id:
                return lane
        if 0 <= lane_id < len(lanes):
            return lanes[lane_id]
        return None

    def _single_lane_mask(self, lane: Optional[Dict[str, Any]], width_scale: float = 0.5) -> np.ndarray:
        mask = np.zeros((self.map_resolution, self.map_resolution), dtype=np.float32)
        if lane is None:
            return mask
        pts = lane["centerline"]
        if len(pts) > 250:
            pts = pts[:: max(1, len(pts) // 250)]
        best_d = np.full_like(mask, np.inf, dtype=np.float32)
        for p in pts:
            d = np.sqrt((self.grid_x - p[0]) ** 2 + (self.grid_y - p[1]) ** 2)
            best_d = np.minimum(best_d, d)
        return (best_d <= lane["width"] * width_scale).astype(np.float32)

    def _zone_mask(self, lanes: List[Dict[str, Any]], sc: Dict[str, Any]) -> np.ndarray:
        """
        Unified semantic-zone channel.

        Includes:
        - explicit trigger-zone polygons
        - conflict-zone polygons
        - lane-drop regions
        - legacy lane-change and obstacle-s zones
        """
        zone = np.zeros(
            (self.map_resolution, self.map_resolution),
            dtype=np.float32,
        )

        def add_polygon(polygon: Any) -> None:
            nonlocal zone

            try:
                poly = to_xy_array(polygon)
            except Exception:
                return

            if poly.ndim != 2 or len(poly) < 3:
                return

            x = self.grid_x
            y = self.grid_y
            inside = np.zeros_like(zone, dtype=bool)

            j = len(poly) - 1
            for i in range(len(poly)):
                xi, yi = poly[i]
                xj, yj = poly[j]

                crosses = (
                    ((yi > y) != (yj > y))
                    & (
                        x
                        < (xj - xi) * (y - yi)
                        / (yj - yi + 1e-12)
                        + xi
                    )
                )
                inside ^= crosses
                j = i

            zone[inside] = 1.0

        # Explicit semantic polygons.
        for key in ["trigger_zone", "conflict_zone"]:
            value = sc.get(key)

            if isinstance(value, dict):
                polygon = value.get("polygon")
            else:
                polygon = value

            if polygon is not None:
                add_polygon(polygon)

        source_id = parse_lane_id(sc.get("source_lane_id"), None)
        target_id = parse_lane_id(sc.get("target_lane_id"), None)

        source = self._lane_by_id_or_index(lanes, source_id)
        target = self._lane_by_id_or_index(lanes, target_id)

        # Explicit lane-drop region.
        drop = sc.get("lane_drop_zone")

        if isinstance(drop, dict):
            drop_lane_id = parse_lane_id(drop.get("lane_id"), None)
            drop_lane = self._lane_by_id_or_index(lanes, drop_lane_id)

            x_min = drop.get("x_min")
            x_max = drop.get("x_max")

            if drop_lane is not None and x_min is not None:
                pts = drop_lane["centerline"]
                x_min = float(x_min)
                x_max = float(x_max) if x_max is not None else float("inf")

                selected = pts[
                    (pts[:, 0] >= x_min)
                    & (pts[:, 0] <= x_max)
                ]

                sigma = max(
                    1.0,
                    float(drop_lane["width"]) * 0.5,
                )

                for point in selected[:: max(1, len(selected) // 100)]:
                    d2 = (
                        (self.grid_x - point[0]) ** 2
                        + (self.grid_y - point[1]) ** 2
                    )
                    zone = np.maximum(
                        zone,
                        np.exp(
                            -d2 / (2.0 * sigma * sigma)
                        ).astype(np.float32),
                    )

        # Legacy lane-change semantic zone.
        lc_start = sc.get("lane_change_start_s")
        lc_end = sc.get("lane_change_end_s")

        if source is not None and lc_start is not None and lc_end is not None:
            s0 = float(lc_start)
            s1 = float(lc_end)

            if s1 < s0:
                s0, s1 = s1, s0

            for lane in [source, target]:
                if lane is None:
                    continue

                sample_s = np.linspace(
                    s0,
                    s1,
                    80,
                    dtype=np.float32,
                )
                pts = interp_polyline(
                    lane["centerline"],
                    sample_s,
                )

                for point in pts:
                    d2 = (
                        (self.grid_x - point[0]) ** 2
                        + (self.grid_y - point[1]) ** 2
                    )
                    zone = np.maximum(
                        zone,
                        np.exp(
                            -d2 / (2.0 * 3.0 * 3.0)
                        ).astype(np.float32),
                    )

        # Legacy obstacle-relative semantic zone.
        obstacle_s = sc.get("obstacle_s")

        if source is not None and obstacle_s is not None:
            point = interp_polyline(
                source["centerline"],
                float(obstacle_s),
            )
            zone = np.maximum(
                zone,
                self._gaussian(point, 6.0),
            )

        return np.clip(zone, 0.0, 1.0).astype(np.float32)

    def _route_direction_map(
        self,
        sc: Dict[str, Any],
        drivable: np.ndarray,
    ) -> np.ndarray:
        """
        Lane-change direction channel.

        The channel is active only for true adjacent-lane-change or
        lane-drop scenarios. It must not encode arbitrary lane-ID ordering
        for intersections, merges, splits or junction branches.
        """
        scenario_type = str(
            sc.get("scenario_type", sc.get("type", ""))
        ).lower()

        direction_is_relevant = (
            scenario_type.startswith("lane_change")
            or scenario_type == "lane_drop"
        )

        if not direction_is_relevant:
            return np.zeros_like(
                drivable,
                dtype=np.float32,
            )

        direction = sc.get("lane_change_direction")

        if direction is None:
            source_id = parse_lane_id(
                sc.get("source_lane_id"),
                None,
            )
            target_id = parse_lane_id(
                sc.get("target_lane_id"),
                None,
            )

            if (
                source_id is not None
                and target_id is not None
                and source_id != target_id
            ):
                direction = 1 if target_id > source_id else -1
            else:
                direction = 0

        try:
            direction = int(np.sign(float(direction)))
        except Exception:
            direction = 0

        return (
            drivable.astype(np.float32)
            * float(direction)
        ).astype(np.float32)

    def _obstacles(self, sc: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Collect present-state actor snapshots into one occupancy channel.

        ``dynamic_obstacles`` is accepted as a legacy collection name, but
        velocity and future occupancy are intentionally not represented by the
        13-channel spatial benchmark.  No temporal or dynamic-feasibility
        interpretation may therefore be attached to this raster.
        """
        raw_objects: List[Any] = []

        for key in [
            "obstacles",
            "static_obstacles",
            "dynamic_obstacles",
            "agents",
            "pedestrians",
        ]:
            value = sc.get(key)

            if value is None:
                continue

            if isinstance(value, dict):
                value = value.get(
                    "objects",
                    value.get("obstacles", []),
                )

            if isinstance(value, list):
                raw_objects.extend(value)

        out: List[Dict[str, Any]] = []
        seen = set()

        for ob in raw_objects:
            if not isinstance(ob, dict):
                center = point_from_any(ob)

                if center is not None:
                    out.append({
                        "center": center,
                        "radius": 2.0,
                        "heading": 0.0,
                        "length": 4.0,
                        "width": 2.0,
                    })
                continue

            center = None

            # Native V4.2 x/y representation.
            if "x" in ob and "y" in ob:
                try:
                    center = np.asarray(
                        [float(ob["x"]), float(ob["y"])],
                        dtype=np.float32,
                    )
                except Exception:
                    center = None

            if center is None:
                center = point_from_any(
                    ob.get(
                        "center",
                        ob.get(
                            "position",
                            ob.get("start"),
                        ),
                    )
                )

            if center is None:
                traj = (
                    ob.get("trajectory")
                    or ob.get("future_trajectory")
                    or ob.get("states")
                )

                try:
                    pts = to_xy_array(traj)
                    if len(pts) > 0:
                        center = pts[0]
                except Exception:
                    center = None

            if center is None:
                continue

            center = np.asarray(center, dtype=np.float32)

            object_type = str(
                ob.get("type", ob.get("category", "vehicle"))
            ).lower()

            radius = float(ob.get("radius", 0.0))

            if "pedestrian" in object_type:
                physical_radius = (
                    radius if radius > 0.0 else 0.45
                )

                # Safety-dilated raster footprint. The JSON still stores
                # the physical pedestrian radius, while the conditioning
                # map contains a planner-relevant safety region.
                radius = max(physical_radius, 1.5)

                length = float(
                    ob.get("length", 2.0 * physical_radius)
                )
                width = float(
                    ob.get("width", 2.0 * physical_radius)
                )
            else:
                length = float(ob.get("length", 4.0))
                width = float(ob.get("width", 2.0))

                if radius <= 0.0:
                    radius = max(length, width) * 0.5

            if "yaw_rad" in ob:
                heading = float(ob["yaw_rad"])
            elif "heading" in ob:
                heading = float(ob["heading"])
            elif "yaw" in ob:
                heading = float(ob["yaw"])
            elif "yaw_deg" in ob:
                heading = float(np.deg2rad(ob["yaw_deg"]))
            else:
                heading = 0.0

            identity = (
                round(float(center[0]), 4),
                round(float(center[1]), 4),
                round(length, 4),
                round(width, 4),
                object_type,
            )

            if identity in seen:
                continue

            seen.add(identity)

            out.append({
                "center": center,
                "length": length,
                "width": width,
                "radius": radius,
                "heading": heading,
                "type": object_type,
            })

        return out

    def _obstacle_map(self, sc: Dict[str, Any]) -> np.ndarray:
        occ = np.zeros((self.map_resolution, self.map_resolution), dtype=np.float32)
        for ob in self._obstacles(sc):
            c = np.asarray(ob["center"], dtype=np.float32)
            length = float(ob.get("length", 4.0))
            width = float(ob.get("width", 2.0))
            heading = float(ob.get("heading", 0.0))
            radius = float(ob.get("radius", max(length, width) * 0.5))

            dx = self.grid_x - c[0]
            dy = self.grid_y - c[1]
            ch = np.cos(-heading)
            sh = np.sin(-heading)
            local_x = ch * dx - sh * dy
            local_y = sh * dx + ch * dy
            rect = (np.abs(local_x) <= length * 0.5) & (np.abs(local_y) <= width * 0.5)
            disk = (dx * dx + dy * dy) <= radius * radius
            occ[rect | disk] = 1.0
        return occ.astype(np.float32)

    def _condition_map(self, sc: Dict[str, Any], lanes: List[Dict[str, Any]], start: np.ndarray, goal: np.ndarray) -> np.ndarray:
        f = self._lane_fields(lanes)
        source_id = parse_lane_id(sc.get("source_lane_id"), None)
        target_id = parse_lane_id(sc.get("target_lane_id"), None)
        source_lane = self._lane_by_id_or_index(lanes, source_id)
        target_lane = self._lane_by_id_or_index(lanes, target_id)
        if target_lane is None:
            target_lane = source_lane

        source_mask = self._single_lane_mask(source_lane)
        target_mask = self._single_lane_mask(target_lane)
        zone = self._zone_mask(lanes, sc)
        direction = self._route_direction_map(sc, f["drivable"])

        return np.stack([
            self._obstacle_map(sc),
            self._gaussian(start, self.start_goal_sigma_m),
            self._gaussian(goal, self.start_goal_sigma_m),
            f["drivable"],
            f["centerline"],
            f["boundary"],
            f["cos"],
            f["sin"],
            f["curvature"],
            target_mask,
            source_mask,
            zone,
            direction,
        ], axis=0).astype(np.float32)

    def normalize_xy(self, xy: np.ndarray) -> np.ndarray:
        return 2.0 * (xy - self.model_bounds_min) / (self.model_bounds_max - self.model_bounds_min + 1e-8) - 1.0

    def unnormalize_xy(self, xy: np.ndarray) -> np.ndarray:
        return (xy + 1.0) * 0.5 * (self.model_bounds_max - self.model_bounds_min) + self.model_bounds_min

    def world_to_model_xy(self, xy: np.ndarray, start: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=np.float32)
        if self.representation == "absolute":
            return xy
        return xy - np.asarray(start, dtype=np.float32)

    def model_to_world_xy(self, xy: np.ndarray, start: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=np.float32)
        if self.representation == "absolute":
            return xy
        return xy + np.asarray(start, dtype=np.float32)

    def decode_model_output(self, xy: np.ndarray, idx: int) -> np.ndarray:
        sc = self.scenarios[int(idx)]
        expert = self._expert(sc)
        start, _ = self._start_goal(sc, expert)
        model_xy = self.unnormalize_xy(xy)
        return self.model_to_world_xy(model_xy, start)

    def __len__(self) -> int:
        return len(self.scenarios)

    def pass_side_label(self, idx: int, min_offset: Optional[float] = None) -> int:
        """Return Frenet-frame expert pass side: 0=none, 1=left, 2=right."""
        threshold = self.pass_side_min_offset if min_offset is None else float(min_offset)
        scenario = self.scenarios[int(idx)]
        expert = self._expert(scenario)
        obstacles = self._obstacles(scenario)
        lanes = self._lanes(scenario)
        if not obstacles or not lanes:
            return 0
        best = None
        for obstacle in obstacles:
            center = point_from_any(obstacle.get("center")) if isinstance(obstacle, dict) else None
            if center is None:
                continue
            # Select the route lane whose centerline is closest to this obstacle.
            lane_choice = None
            for lane in lanes:
                pts = np.asarray(lane["centerline"], dtype=np.float32)
                if len(pts) < 2:
                    continue
                seg = pts[1:] - pts[:-1]
                denom = np.sum(seg * seg, axis=1).clip(min=1e-8)
                t = np.sum((center[None, :] - pts[:-1]) * seg, axis=1) / denom
                t = np.clip(t, 0.0, 1.0)
                proj = pts[:-1] + t[:, None] * seg
                j = int(np.argmin(np.linalg.norm(proj - center[None, :], axis=1)))
                distance = float(np.linalg.norm(proj[j] - center))
                tangent = seg[j] / max(float(np.linalg.norm(seg[j])), 1e-8)
                lane_choice = min(lane_choice, (distance, proj[j], tangent)) if lane_choice is not None else (distance, proj[j], tangent)
            if lane_choice is None:
                continue
            route_distance, route_point, tangent = lane_choice
            expert_index = int(np.argmin(np.linalg.norm(expert - center[None, :], axis=1)))
            signed_offset = float(np.dot(expert[expert_index] - route_point, np.asarray([-tangent[1], tangent[0]])))
            candidate = (float(np.linalg.norm(expert[expert_index] - center)), signed_offset)
            best = min(best, candidate, key=lambda item: item[0]) if best is not None else candidate
        if best is None or abs(best[1]) < threshold:
            return 0
        return 1 if best[1] > 0.0 else 2

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.use_cache and self.samples is not None:
            item = {"sample": self.samples[idx], "map": self.maps[idx], "env": self.envs[idx]}
        else:
            item = self._build_item(idx)
        expert = self._expert(self.scenarios[int(idx)])
        start, goal = self._start_goal(self.scenarios[int(idx)], expert)
        item["start_world"] = torch.tensor(start, dtype=torch.float32)
        item["goal_world"] = torch.tensor(goal, dtype=torch.float32)
        if self.include_pass_side:
            item["pass_side"] = torch.tensor(self.pass_side_label(idx), dtype=torch.long)
        return item

    def get_plot_data(self, idx: int) -> Dict[str, Any]:
        sc = self.scenarios[idx]
        lanes = self._lanes(sc)
        expert = self._expert(sc)
        start, goal = self._start_goal(sc, expert)
        cond = self._condition_map(sc, lanes, start, goal)
        return {
            "scenario": sc,
            "scenario_type": sc.get("type", sc.get("scenario_type", "unknown")),
            "lanes": lanes,
            "expert": expert,
            "start": start,
            "goal": goal,
            "map": cond,
            "file": sc.get("_file", ""),
        }
