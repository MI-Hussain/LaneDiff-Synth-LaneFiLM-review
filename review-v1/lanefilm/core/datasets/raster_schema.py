"""Authoritative, behavior-preserving LaneDiff V4.3 raster semantics."""
from __future__ import annotations

RASTER_SCHEMA_VERSION = "v4.3"
STRUCTURED_STREAM_SCHEMA_VERSION = "v1"

RASTER_SCHEMA_V43 = {
    "obstacle": 0, "start": 1, "goal": 2, "drivable": 3,
    "centerline": 4, "boundary": 5, "tangent_cos": 6,
    "tangent_sin": 7, "curvature": 8, "target_lane": 9,
    "source_lane": 10, "safety_trigger": 11, "route_direction": 12,
}

STRUCTURED_STREAMS_V1 = {
    "route": [1, 2, 9, 10, 12],
    "geometry": [3, 4, 5, 6, 7, 8],
    "obstacle": [0, 11],
}

def channel_index(name: str) -> int:
    try:
        return RASTER_SCHEMA_V43[name]
    except KeyError as exc:
        raise KeyError(f"unknown V4.3 raster channel: {name}") from exc
