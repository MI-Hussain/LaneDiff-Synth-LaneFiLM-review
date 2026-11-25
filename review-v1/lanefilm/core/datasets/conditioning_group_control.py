"""Auditable semantic and capacity-matched channel partitions for V4.4."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


SAFETY_CHANNELS_V1 = (0, 3, 4, 5, 6, 7, 8, 11)
SHUFFLED_GROUP_SEED = 20260719

# Generated once with NumPy PCG64 seed 20260719, then frozen here so the
# benchmark does not depend on the installed NumPy version.
SHUFFLED_STREAMS_V1 = {
    "route": (4, 7, 3, 1, 12),
    "geometry": (6, 11, 9, 5, 10, 0),
    "obstacle": (2, 8),
}


def validate_conditioning_group_mode(
    conditioning_variant: str,
    group_mode: str,
) -> None:
    if group_mode not in {"semantic", "shuffled_v1"}:
        raise ValueError(f"unsupported conditioning-group mode: {group_mode}")
    if (
        group_mode == "shuffled_v1"
        and conditioning_variant != "three_stream_obstacle_film"
    ):
        raise ValueError(
            "shuffled_v1 is defined only for three_stream_obstacle_film"
        )


def build_conditioning_groups(
    group_mode: str,
    semantic_streams: Mapping[str, Sequence[int]],
) -> dict[str, list[int]]:
    if group_mode == "semantic":
        streams = {
            name: tuple(int(channel) for channel in semantic_streams[name])
            for name in ("route", "geometry", "obstacle")
        }
    elif group_mode == "shuffled_v1":
        streams = SHUFFLED_STREAMS_V1
    else:
        raise ValueError(f"unsupported conditioning-group mode: {group_mode}")

    expected_sizes = {"route": 5, "geometry": 6, "obstacle": 2}
    for name, expected_size in expected_sizes.items():
        if len(streams[name]) != expected_size:
            raise ValueError(
                f"{name} stream must contain {expected_size} channels, "
                f"found {len(streams[name])}"
            )

    partition = [
        channel
        for name in ("route", "geometry", "obstacle")
        for channel in streams[name]
    ]
    if sorted(partition) != list(range(13)):
        raise ValueError(
            "route, geometry, and obstacle streams must partition channels 0--12"
        )

    return {
        "safety": list(SAFETY_CHANNELS_V1),
        "route": list(streams["route"]),
        "geometry": list(streams["geometry"]),
        "obstacle": list(streams["obstacle"]),
    }
