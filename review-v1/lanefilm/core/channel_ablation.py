"""Training-time semantic-raster channel ablation utilities."""

from __future__ import annotations

from numbers import Integral
from typing import Iterable, Tuple


RASTER_CHANNEL_NAMES = {
    0: "obstacle_occupancy",
    1: "start_gaussian",
    2: "goal_gaussian",
    3: "drivable_area",
    4: "centerline",
    5: "boundaries",
    6: "lane_tangent_cosine",
    7: "lane_tangent_sine",
    8: "curvature",
    9: "target_lane",
    10: "source_lane",
    11: "trigger_conflict_region",
    12: "route_direction",
}


def validate_disabled_map_channels(values: Iterable[int] | None) -> Tuple[int, ...]:
    """Return a stable tuple of unique channel indices in the 13-layer contract."""
    channels = tuple(values or ())
    if any(not isinstance(value, Integral) or isinstance(value, bool) for value in channels):
        raise TypeError("disabled map channels must be integer indices")
    normalized = tuple(int(value) for value in channels)
    if len(normalized) != len(set(normalized)):
        raise ValueError("disabled map channels must be unique")
    invalid = [value for value in normalized if value not in RASTER_CHANNEL_NAMES]
    if invalid:
        raise ValueError(f"disabled map channels must be in [0, 12], found {invalid}")
    return tuple(sorted(normalized))


def disabled_map_channel_names(values: Iterable[int] | None) -> list[str]:
    return [RASTER_CHANNEL_NAMES[index] for index in validate_disabled_map_channels(values)]


def mask_disabled_map_channels(map_cond, values: Iterable[int] | None):
    """Clone a BCHW tensor and zero only the configured channels."""
    channels = validate_disabled_map_channels(values)
    if not channels:
        return map_cond
    if map_cond.ndim != 4:
        raise ValueError(f"map condition must be BCHW, found shape {tuple(map_cond.shape)}")
    if map_cond.shape[1] != len(RASTER_CHANNEL_NAMES):
        raise ValueError(
            f"channel ablation requires the 13-layer raster, found {map_cond.shape[1]} channels"
        )
    masked = map_cond.clone()
    masked[:, list(channels), ...] = 0
    return masked
