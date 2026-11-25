#!/usr/bin/env python3
"""Generate construction-valid, difficulty-controlled LaneDiff-Synth Spatial V4.4.

This benchmark represents geometry-only open-loop path planning.  Its 48
waypoints are sampled uniformly in normalized arc length; they are not states
at a fixed temporal interval.  Actors are present-state spatial obstacles.
Velocity, time-to-collision, acceleration, jerk, and dynamic-feasibility claims
are intentionally outside the benchmark contract.

The generator writes canonical and compatibility expert keys directly and
rejects candidates that are not collision-free for the full ego footprint.  It
does not run a post-generation snapping/repair pass.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np


ROAD_LENGTH, N_POINTS, HORIZON = 120.0, 181, 48
EGO_LENGTH_M, EGO_WIDTH_M, ACTOR_MARGIN_M = 4.5, 2.0, 0.20
TRAJECTORY_PARAMETERIZATION = "normalized_arc_length"
TIERS = ("easy", "medium", "hard")
SCENARIOS = (
    "lane_follow", "curve_obstacle_avoidance", "lane_change_obstacle_static",
    "lane_change_actor_snapshot", "lane_merge", "lane_split", "lane_drop",
    "cross_intersection_left_turn", "cross_intersection_right_turn",
    "t_intersection_left_turn", "t_intersection_right_turn",
    "y_junction_left_branch", "y_junction_right_branch", "crosswalk_pedestrian_snapshot",
    "cross_intersection_straight",
)
MAP_CHANNELS = [
    "obstacle_occupancy", "start_gaussian", "goal_gaussian", "drivable_area",
    "lane_centerline", "lane_boundary", "lane_tangent_cos", "lane_tangent_sin",
    "lane_curvature", "target_lane_mask", "source_lane_mask", "trigger_zone", "direction_map",
]


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def resample(p, n=HORIZON):
    p = np.asarray(p, dtype=float)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if s[-1] < 1e-8:
        return np.repeat(p[:1], n, axis=0)
    q = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])], axis=1)


def tangent_normal(p):
    d = np.gradient(np.asarray(p, dtype=float), axis=0)
    t = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    return t, np.stack([-t[:, 1], t[:, 0]], axis=1)


def densify_polyline(p, spacing=0.20):
    """Sample a polyline densely enough for swept spatial collision tests."""
    p = np.asarray(p, dtype=float)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if len(p) < 2 or s[-1] < 1e-8:
        return p.copy()
    q = np.linspace(0.0, s[-1], max(2, int(math.ceil(s[-1] / spacing)) + 1))
    return np.stack([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])], axis=1)


def rectangle_corners(center, heading, length, width):
    center = np.asarray(center, dtype=float)
    c, s = math.cos(float(heading)), math.sin(float(heading))
    rotation = np.asarray([[c, -s], [s, c]], dtype=float)
    local = np.asarray([
        [length / 2.0, width / 2.0],
        [length / 2.0, -width / 2.0],
        [-length / 2.0, -width / 2.0],
        [-length / 2.0, width / 2.0],
    ])
    return local @ rotation.T + center


def rectangles_overlap(a, b):
    """Separating-axis test for two oriented rectangles."""
    for polygon in (a, b):
        for i in range(2):
            edge = polygon[(i + 1) % 4] - polygon[i]
            axis = np.asarray([-edge[1], edge[0]], dtype=float)
            axis /= max(float(np.linalg.norm(axis)), 1e-12)
            pa, pb = a @ axis, b @ axis
            if float(pa.max()) < float(pb.min()) or float(pb.max()) < float(pa.min()):
                return False
    return True


def present_state_collisions(route, static=None, actor_snapshots=None, pedestrians=None):
    """Return present-state actors touched by the swept full ego footprint."""
    dense = densify_polyline(route)
    tangent, _ = tangent_normal(dense)
    headings = np.arctan2(tangent[:, 1], tangent[:, 0])
    ego_rectangles = [
        rectangle_corners(
            point,
            heading,
            EGO_LENGTH_M + 2.0 * ACTOR_MARGIN_M,
            EGO_WIDTH_M + 2.0 * ACTOR_MARGIN_M,
        )
        for point, heading in zip(dense, headings)
    ]
    collisions = []
    for collection, actors in (
        ("static_obstacle", static or []),
        ("actor_snapshot", actor_snapshots or []),
    ):
        for index, actor in enumerate(actors):
            yaw = float(actor.get("yaw_rad", math.radians(float(actor.get("yaw_deg", 0.0)))))
            actor_rectangle = rectangle_corners(
                [float(actor["x"]), float(actor["y"])],
                yaw,
                float(actor.get("length", 4.8)),
                float(actor.get("width", 2.0)),
            )
            if any(rectangles_overlap(ego, actor_rectangle) for ego in ego_rectangles):
                collisions.append(f"{collection}:{index}")
    for index, pedestrian in enumerate(pedestrians or []):
        center = np.asarray([pedestrian["x"], pedestrian["y"]], dtype=float)
        radius = float(pedestrian.get("radius", 0.45))
        for point, heading in zip(dense, headings):
            delta = center - point
            c, s = math.cos(-float(heading)), math.sin(-float(heading))
            local = np.asarray([c * delta[0] - s * delta[1], s * delta[0] + c * delta[1]])
            outside = np.maximum(
                np.abs(local) - np.asarray([EGO_LENGTH_M / 2.0, EGO_WIDTH_M / 2.0]),
                0.0,
            )
            if float(np.linalg.norm(outside)) <= radius + ACTOR_MARGIN_M:
                collisions.append(f"pedestrian_snapshot:{index}")
                break
    return collisions


def sample_spatially_valid(sample):
    route = np.asarray(sample["full_expert_polyline"], dtype=float)
    return not present_state_collisions(
        route,
        static=sample.get("static_obstacles"),
        actor_snapshots=sample.get("dynamic_obstacles"),
        pedestrians=sample.get("pedestrians"),
    )


def lane(center, lane_id, width, role="neighbor", predecessors=None, successors=None, connector=False):
    center = np.asarray(center, dtype=float)
    _, normal = tangent_normal(center)
    return {
        "lane_id": int(lane_id), "role": role,
        "lane_type": "topology_connector" if connector else "travel_lane",
        "is_topology_connector": bool(connector), "width": float(width), "lane_width": float(width),
        "centerline": center, "left_boundary": center + normal * width / 2,
        "right_boundary": center - normal * width / 2,
        "predecessors": list(predecessors or []), "successors": list(successors or []),
    }


def serialize_lane(value):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in value.items()}


def bezier(p0, p1, p2, p3, n=121):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2, p3 = map(lambda p: np.asarray(p, dtype=float), (p0, p1, p2, p3))
    return (1-t)**3*p0 + 3*(1-t)**2*t*p1 + 3*(1-t)*t*t*p2 + t**3*p3


def concat(*parts):
    out = []
    for p in parts:
        p = np.asarray(p, dtype=float)
        if out and np.linalg.norm(out[-1][-1] - p[0]) < 1e-6:
            p = p[1:]
        if len(p): out.append(p)
    return np.vstack(out)


def path_curvature(p):
    p = np.asarray(p, dtype=float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    dx, dy = np.gradient(p[:, 0], s), np.gradient(p[:, 1], s)
    ddx, ddy = np.gradient(dx, s), np.gradient(dy, s)
    return (dx*ddy-dy*ddx)/np.maximum((dx*dx+dy*dy)**1.5, 1e-8)


def road_profile(rng, tier):
    x = np.linspace(0, ROAD_LENGTH, N_POINTS)
    if tier == "easy": amp, freq = rng.uniform(0, 3.5), rng.uniform(.45, .8)
    elif tier == "medium": amp, freq = rng.uniform(5.5, 9.0), rng.uniform(2.0, 2.6)
    else: amp, freq = rng.uniform(9.0, 14.0), rng.uniform(2.2, 3.2)
    phase = rng.uniform(-.7, .7)
    sign = rng.choice([-1, 1])
    y = sign * amp * np.sin(freq * math.pi * x / ROAD_LENGTH + phase)
    if tier == "hard":
        y += rng.uniform(2.0, 5.0) * np.sin(rng.uniform(3.2, 4.8) * math.pi * x / ROAD_LENGTH + rng.uniform(-1, 1))
    return x, y


def parallel_road(rng, tier, num_lanes=3):
    width = rng.uniform(3.2, 4.0)
    x, y = road_profile(rng, tier)
    # Scale only lateral amplitude until every offset lane satisfies a 6 m
    # construction radius. This is part of parametric generation, not repair.
    for _ in range(12):
        base = np.stack([x, y], axis=1); _, normal = tangent_normal(base); lanes = []
        for i in range(num_lanes):
            offset = (i - (num_lanes - 1) / 2) * width
            lanes.append(lane(base + normal * offset, i, width))
        max_k=max(float(np.max(np.abs(path_curvature(l["centerline"])[3:-3]))) for l in lanes)
        if max_k <= 1/6: break
        y *= .82
    return lanes, width


def lane_change(source, target, start_x, end_x):
    source, target = np.asarray(source), np.asarray(target)
    alpha = smoothstep((source[:, 0] - start_x) / max(end_x - start_x, 1e-6))
    return (1-alpha[:, None])*source + alpha[:, None]*target


def obstacle_on(lane_obj, fraction, kind, rng):
    p = lane_obj["centerline"]
    idx = int(np.clip(round(fraction * (len(p)-1)), 1, len(p)-2))
    yaw = math.atan2(*(p[idx+1]-p[idx-1])[::-1])
    ob = {"x": float(p[idx,0]), "y": float(p[idx,1]), "length": rng.uniform(4.3, 5.2),
          "width": rng.uniform(1.75, 2.15), "yaw_rad": yaw, "yaw_deg": math.degrees(yaw), "type": kind}
    return ob, idx


def rect_zone(x0, x1, lanes):
    all_pts = np.vstack([np.vstack([l["left_boundary"], l["right_boundary"]]) for l in lanes])
    return {"polygon": [[float(x0), float(all_pts[:,1].min())], [float(x1), float(all_pts[:,1].min())],
                         [float(x1), float(all_pts[:,1].max())], [float(x0), float(all_pts[:,1].max())]]}


def compose(source, connector, target):
    si = int(np.argmin(np.linalg.norm(source-connector[0], axis=1)))
    ti = int(np.argmin(np.linalg.norm(target-connector[-1], axis=1)))
    return concat(source[:si+1], connector, target[ti:])


def difficulty_from_geometry(lanes, route, transition_length=None, branch_angle=None, clearance=None, interaction_delta=None):
    k = max(float(np.max(np.abs(path_curvature(l["centerline"])))) for l in lanes)
    factors = {"curvature_demand": float(np.clip(k / .075, 0, 1))}
    if transition_length is not None:
        factors["decision_urgency"] = float(np.clip((55-transition_length)/35, 0, 1))
    if branch_angle is not None:
        factors["branch_demand"] = float(np.clip(abs(branch_angle)/85, 0, 1))
    if clearance is not None:
        factors["clearance_demand"] = float(np.clip((2.4-clearance)/2.4, 0, 1))
    if interaction_delta is not None:
        factors["interaction_timing_demand"] = float(np.clip((3.0-interaction_delta)/3.0, 0, 1))
    score = float(np.mean(list(factors.values())))
    tier = "easy" if score < .34 else "medium" if score < .67 else "hard"
    return tier, score, factors


def finalize(sample_id, scenario, lanes, source, target, route, *, static=None, dynamic=None, pedestrians=None,
             trigger=None, conflict=None, stop_line=None, traffic_control="none", lane_drop_zone=None,
             maneuver="follow_lane", road_type="parametric", transition_length=None, branch_angle=None,
             clearance=None, interaction_delta=None, primary_demand=None):
    route_h = resample(route)
    difficulty, score, factors = difficulty_from_geometry(lanes, route, transition_length, branch_angle, clearance, interaction_delta)
    if primary_demand is not None:
        factors["scenario_demand"] = float(np.clip(primary_demand, 0, 1))
        score = factors["scenario_demand"]
        difficulty = "easy" if score < .34 else "medium" if score < .67 else "hard"
    connector_ids = [int(l["lane_id"]) for l in lanes if l["is_topology_connector"]]
    width = float(np.mean([l["width"] for l in lanes if not l["is_topology_connector"]]))
    for actor in (static or []) + (dynamic or []) + (pedestrians or []):
        actor["observation_role"] = "present_state_only"
    return {
        "scenario_id": sample_id, "scenario_type": scenario, "difficulty": difficulty,
        "difficulty_score": score, "difficulty_factors": factors, "road_type": road_type, "maneuver": maneuver,
        "lane_width": width, "num_lanes": len(lanes), "source_lane_id": int(source), "target_lane_id": int(target),
        "route_lane_id": int(target), "horizon": HORIZON,
        "trajectory_parameterization": TRAJECTORY_PARAMETERIZATION,
        "waypoint_parameter": np.linspace(0.0, 1.0, HORIZON).tolist(),
        "temporal_semantics": "none", "dynamic_feasibility_evaluated": False,
        "actor_observation": "present_state_only",
        "ego_footprint_m": {"length": EGO_LENGTH_M, "width": EGO_WIDTH_M},
        "spatial_actor_margin_m": ACTOR_MARGIN_M,
        "ego_start": route_h[0].tolist(),
        "goal": route_h[-1].tolist(), "expert_trajectory": route_h.tolist(), "expert_traj": route_h.tolist(),
        "full_expert_polyline": np.asarray(route).tolist(), "lanes": [serialize_lane(l) for l in lanes],
        "road_boundaries": [], "static_obstacles": static or [], "dynamic_obstacles": dynamic or [],
        "pedestrians": pedestrians or [], "trigger_zone": trigger, "conflict_zone": conflict,
        "stop_line": stop_line, "traffic_control": traffic_control, "signal_state": "none",
        "lane_drop_zone": lane_drop_zone, "has_topology_connector": bool(connector_ids),
        "topology_connector_lane_ids": connector_ids, "topology_connectors": connector_ids,
        "topology_connector": connector_ids[0] if connector_ids else None, "map_channels": MAP_CHANNELS,
        "generation_method": "construction_valid_spatial_v44_no_repair",
    }


def gen_parallel(scenario, rng, requested_tier, sample_id):
    n = 4 if scenario == "lane_change_actor_snapshot" else 3
    lanes, width = parallel_road(rng, requested_tier, n)
    if scenario == "lane_follow":
        src = tgt = rng.randrange(n); lanes[src]["role"] = "source_target"
        k=float(np.max(np.abs(path_curvature(lanes[src]["centerline"]))))
        return finalize(sample_id, scenario, lanes, src, tgt, lanes[src]["centerline"], road_type="compound_curve",primary_demand=np.clip((k-.005)/.055,0,1))
    if scenario == "curve_obstacle_avoidance":
        src = tgt = rng.randrange(1, n-1) if n > 2 else 0; lanes[src]["role"] = "source_target"
        frac = rng.uniform(.35, .72); ob, idx = obstacle_on(lanes[src], frac, "static", rng)
        direction = rng.choice([-1, 1]); sigma = {"easy":18,"medium":12,"hard":8}[requested_tier]
        center = lanes[src]["centerline"]; _, normal = tangent_normal(center)
        dist = np.arange(len(center))-idx
        shift = direction * width * rng.uniform(.82, 1.02) * np.exp(-.5*(dist/sigma)**2)
        route = center + shift[:,None]*normal
        clearance = abs(shift[idx])-0.5*math.hypot(ob["length"],ob["width"])
        return finalize(sample_id, scenario, lanes, src, tgt, route, static=[ob],
                        trigger=rect_zone(ob["x"]-rng.uniform(12,22),ob["x"]-2,lanes), clearance=clearance,
                        transition_length=2.35*sigma, maneuver="avoid_static_obstacle", road_type="compound_curve",primary_demand=np.clip((55-2.35*sigma)/42,0,1))
    # Lane changes use varied direction, widths, curved roads, and transition urgency.
    src = rng.randrange(n-1); tgt = src+1
    if rng.random() < .5: src, tgt = tgt, src
    lanes[src]["role"], lanes[tgt]["role"] = "source", "target"
    length_range = {"easy":(42,50),"medium":(28,36),"hard":(18,26)}[requested_tier]
    length = rng.uniform(*length_range); start = rng.uniform(15,45); end = min(105,start+length)
    route = lane_change(lanes[src]["centerline"],lanes[tgt]["centerline"],start,end)
    frac = rng.uniform(max(.58,end/ROAD_LENGTH+.05),.88)
    if scenario.endswith("static"):
        ob,_ = obstacle_on(lanes[src],frac,"static",rng); static,dynamic=[ob],[]
    else:
        agent_lane = src if rng.random()<.72 else tgt
        if agent_lane == tgt:
            # A target-lane agent is represented behind the merge point so the
            # construction-valid expert enters ahead of it without collision.
            frac = rng.uniform(.08, max(.12, start/ROAD_LENGTH-.05))
        ob,_ = obstacle_on(lanes[agent_lane],frac,"vehicle_snapshot",rng)
        static,dynamic=[],[ob]
    # Current footprint is placed beyond the completed maneuver by construction.
    clearance = min(np.linalg.norm(route-np.asarray([ob["x"],ob["y"]]),axis=1))-0.5*math.hypot(ob["length"],ob["width"])
    return finalize(sample_id, scenario, lanes, src,tgt,route,static=static,dynamic=dynamic,
                    trigger=rect_zone(start,end,lanes),transition_length=length,clearance=float(clearance),
                    maneuver="change_lane_avoid_agent",road_type="compound_curve",primary_demand=np.clip((55-length)/42,0,1))


def gen_branch(scenario, rng, requested_tier, sample_id):
    width=rng.uniform(3.2,4.0); x=np.linspace(0,ROAD_LENGTH,N_POINTS)
    curve_amp={"easy":1.5,"medium":4.0,"hard":7.0}[requested_tier]*rng.uniform(.6,1.2)
    entry_y=curve_amp*np.sin(math.pi*x/ROAD_LENGTH+rng.uniform(-.4,.4))
    start=rng.uniform(28,46); trans={"easy":rng.uniform(43,54),"medium":rng.uniform(33,40),"hard":rng.uniform(23,30)}[requested_tier]
    end=min(102,start+trans); angle_mag={"easy":rng.uniform(8,14),"medium":rng.uniform(15,24),"hard":rng.uniform(25,33)}[requested_tier]
    if scenario=="lane_merge":
        main=np.stack([x,entry_y],axis=1); offset=-math.tan(math.radians(angle_mag))*trans
        src_pre=np.stack([x[x<=start],entry_y[x<=start]+offset],axis=1)
        p0,p3=src_pre[-1],main[int(np.argmin(abs(x-end)))]
        conn=bezier(p0,p0+[trans*.35,0],p3-[trans*.35,0],p3)
        lanes=[lane(src_pre,0,width,"source",successors=[3]),lane(main,1,width,"target",predecessors=[3]),lane(main+tangent_normal(main)[1]*width,2,width),lane(conn,3,width,"connector",[0],[1],True)]
        route=compose(lanes[0]["centerline"],conn,lanes[1]["centerline"]); src,tgt=0,1; maneuver="merge_to_main_lane"
    else:
        source=np.stack([x[x<=start],entry_y[x<=start]],axis=1); base_end=np.asarray([end,np.interp(end,x,entry_y)])
        off=math.tan(math.radians(angle_mag))*trans
        left_end=base_end+[0,off]; right_end=base_end+[0,-off*rng.uniform(.65,1.15)]
        lc=bezier(source[-1],source[-1]+[trans*.3,0],left_end-[trans*.3,0],left_end)
        rc=bezier(source[-1],source[-1]+[trans*.3,0],right_end-[trans*.3,0],right_end)
        # Begin each branch at the exact connector endpoint. ``end`` is not
        # generally a member of the global x grid; starting at the next grid
        # coordinate leaves a small longitudinal polygon gap. Exact shared
        # endpoints keep the drivable union continuous by construction.
        mask=x>end
        left=concat(left_end[None, :], np.stack([x[mask],np.full(mask.sum(),left_end[1])],axis=1))
        right=concat(right_end[None, :], np.stack([x[mask],np.full(mask.sum(),right_end[1])],axis=1))
        selected_left=("left" in scenario) or scenario=="lane_split"
        target_id,conn_id=(1,3) if selected_left else (2,4)
        lanes=[lane(source,0,width,"source",successors=[3,4]),lane(left,1,width,"target" if target_id==1 else "neighbor",[3]),lane(right,2,width,"target" if target_id==2 else "neighbor",[4]),lane(lc,3,width,"connector",[0],[1],True),lane(rc,4,width,"connector",[0],[2],True)]
        route=compose(source,lanes[conn_id]["centerline"],lanes[target_id]["centerline"]); src,tgt=0,target_id; maneuver="take_selected_branch"
    demand=np.clip((54-trans)/33,0,1)
    return finalize(sample_id,scenario,lanes,src,tgt,route,trigger=rect_zone(start,end,lanes),transition_length=trans,branch_angle=angle_mag,maneuver=maneuver,road_type="curved_topology",primary_demand=demand)


def gen_lane_drop(rng, tier, sample_id):
    lanes,width=parallel_road(rng,tier,3); src=rng.choice([0,2]); tgt=1; lanes[src]["role"]="source"; lanes[tgt]["role"]="target"
    drop={"easy":rng.uniform(92,104),"medium":rng.uniform(75,90),"hard":rng.uniform(60,75)}[tier]
    length={"easy":rng.uniform(42,50),"medium":rng.uniform(29,36),"hard":rng.uniform(18,26)}[tier]
    end=drop-rng.uniform(3,7); start=end-length; route=lane_change(lanes[src]["centerline"],lanes[tgt]["centerline"],start,end)
    # The dropped lane physically terminates at the represented drop point.
    keep=lanes[src]["centerline"][:,0]<=drop
    lanes[src]=lane(lanes[src]["centerline"][keep],src,width,"source")
    return finalize(sample_id,"lane_drop",lanes,src,tgt,route,trigger=rect_zone(start,end,lanes),transition_length=length,
                    lane_drop_zone={"x_min":drop,"x_max":drop,"lane_id":src},maneuver="change_before_lane_drop",road_type="curved_lane_drop",primary_demand=np.clip((55-length)/42,0,1))


def gen_intersection(scenario,rng,tier,sample_id):
    width=rng.uniform(*{"easy":(3.8,4.05),"medium":(3.45,3.75),"hard":(3.15,3.4)}[tier]); cx=rng.uniform(50,70); cy=rng.uniform(-4,4); vertical=rng.uniform(38,55)
    half=width/2; horizontal_len=cx if scenario.startswith("t_") else ROAD_LENGTH
    west=np.stack([np.linspace(0,horizontal_len,N_POINTS),np.full(N_POINTS,cy-half)],axis=1)
    east=np.stack([np.linspace(horizontal_len,0,N_POINTS),np.full(N_POINTS,cy+half)],axis=1)
    north=np.stack([np.full(N_POINTS,cx-half),np.linspace(cy,cy+vertical,N_POINTS)],axis=1)
    south=np.stack([np.full(N_POINTS,cx+half),np.linspace(cy,cy-vertical,N_POINTS)],axis=1)
    lanes=[lane(west,0,width),lane(east,1,width),lane(north,2,width),lane(south,3,width)]
    conflict_half=width*rng.uniform(1.7,2.5); conflict={"polygon":[[cx-conflict_half,cy-conflict_half],[cx+conflict_half,cy-conflict_half],[cx+conflict_half,cy+conflict_half],[cx-conflict_half,cy+conflict_half]]}
    stop_x=cx-conflict_half-rng.uniform(.5,2); stop=[[stop_x,cy-width*1.5],[stop_x,cy+width*.5]]
    if scenario=="cross_intersection_straight":
        lanes[0]["role"]="source_target"; return finalize(sample_id,scenario,lanes,0,0,west,conflict=conflict,stop_line=stop,traffic_control="stop_line",road_type="asymmetric_cross",primary_demand=np.clip((4.1-width)/1.0,0,1))
    left="left" in scenario; tgt=2 if left else 3; lanes[0]["role"]="source"; lanes[tgt]["role"]="target"
    radius={"easy":rng.uniform(19.0,22.0),"medium":rng.uniform(14.0,18.0),"hard":rng.uniform(10.0,12.0)}[tier]
    approach=cx-radius; exit_off=radius*rng.uniform(.75,1.15); p0=np.asarray([approach,cy-half]); p3=np.asarray([cx-half,cy+exit_off]) if left else np.asarray([cx+half,cy-exit_off])
    out=np.asarray([0,1 if left else -1]); conn=bezier(p0,p0+[radius*.58,0],p3-out*radius*.58,p3)
    lanes.append(lane(conn,4,width,"connector",[0],[tgt],True)); lanes[0]["successors"]=[4]; lanes[tgt]["predecessors"]=[4]
    route=compose(west,conn,lanes[tgt]["centerline"]); branch=90.0
    return finalize(sample_id,scenario,lanes,0,tgt,route,conflict=conflict,stop_line=stop,traffic_control="yield" if scenario.startswith("t_") else "stop_line",transition_length=2*radius,branch_angle=branch,maneuver="turn_left" if left else "turn_right",road_type="asymmetric_intersection",primary_demand=np.clip((23-radius)/14,0,1))


def gen_crosswalk(rng,tier,sample_id):
    lanes,width=parallel_road(rng,"easy" if tier=="easy" else "medium",3)
    src=tgt=rng.randrange(3); lanes[src]["role"]="source_target"
    source_route=lanes[src]["centerline"].copy()
    cross_x=rng.uniform(38,84); idx=int(np.argmin(abs(source_route[:,0]-cross_x))); cross=source_route[idx]
    _,normal=tangent_normal(source_route)
    # The benchmark is spatial, so the pedestrian is a present-state obstacle.
    # The expert changes laterally into an adjacent lane and returns; it does
    # not imply a pedestrian-motion prediction or a timed yielding policy.
    if src == 0: avoid_sign = 1
    elif src == 2: avoid_sign = -1
    else: avoid_sign = rng.choice([-1,1])
    sigma={"easy":20.0,"medium":15.0,"hard":11.0}[tier]
    bump=avoid_sign*width*np.exp(-.5*((np.arange(len(source_route))-idx)/sigma)**2)
    route=source_route+bump[:,None]*normal
    ped={"x":float(cross[0]),"y":float(cross[1]),"radius":.45,"type":"pedestrian_snapshot"}
    extent=width*1.65; conflict={"polygon":[[cross_x-3,cross[1]-extent],[cross_x+3,cross[1]-extent],[cross_x+3,cross[1]+extent],[cross_x-3,cross[1]+extent]]}
    stop_x=cross_x-rng.uniform(5,8); stop=[[stop_x,cross[1]-extent],[stop_x,cross[1]+extent]]
    grid_spacing=ROAD_LENGTH/(N_POINTS-1); transition_length=4.7*sigma*grid_spacing
    clearance=float(np.min(np.linalg.norm(route-cross,axis=1))-EGO_WIDTH_M/2-ped["radius"])
    return finalize(sample_id,"crosswalk_pedestrian_snapshot",lanes,src,tgt,route,pedestrians=[ped],
                    trigger=rect_zone(cross_x-transition_length/2,cross_x+transition_length/2,lanes),
                    conflict=conflict,stop_line=stop,traffic_control="crosswalk",
                    clearance=clearance,transition_length=transition_length,
                    maneuver="avoid_present_pedestrian_at_crosswalk",road_type="curved_crosswalk",
                    primary_demand=np.clip((70-transition_length)/50,0,1))


def generate_one(scenario,rng,tier,sample_id):
    if scenario in {"lane_follow","curve_obstacle_avoidance","lane_change_obstacle_static","lane_change_actor_snapshot"}: return gen_parallel(scenario,rng,tier,sample_id)
    if scenario in {"lane_merge","lane_split","y_junction_left_branch","y_junction_right_branch"}: return gen_branch(scenario,rng,tier,sample_id)
    if scenario=="lane_drop": return gen_lane_drop(rng,tier,sample_id)
    if "intersection" in scenario: return gen_intersection(scenario,rng,tier,sample_id)
    if scenario=="crosswalk_pedestrian_snapshot": return gen_crosswalk(rng,tier,sample_id)
    raise KeyError(scenario)


def canonical_hash(sample):
    copy={k:v for k,v in sample.items() if k not in {"scenario_id","difficulty","difficulty_score","difficulty_factors"}}
    return hashlib.sha256(json.dumps(copy,sort_keys=True,separators=(",",":" )).encode()).hexdigest()


def generate(out_dir, train_per_scenario, eval_per_scenario, seed):
    out=Path(out_dir); train_dir=out/"train"; eval_dir=out/"eval"; meta=out/"meta"
    for p in (train_dir,eval_dir,meta): p.mkdir(parents=True,exist_ok=True)
    counts=Counter(); hashes={"train":set(),"eval":set()}; manifest=[]; global_id=0
    for split,n_per,split_seed in (("train",train_per_scenario,seed),("eval",eval_per_scenario,seed+1_000_003)):
        rng=random.Random(split_seed)
        for scenario in SCENARIOS:
            tier_counts={t:n_per//3 for t in TIERS}
            for t in TIERS[:n_per%3]: tier_counts[t]+=1
            for requested_tier in TIERS:
                for _ in range(tier_counts[requested_tier]):
                    # Rejection sampling balances tiers while the accepted label
                    # remains derived solely from measurable scenario factors.
                    sample_id=f"v44s_{split}_{global_id:06d}"
                    for attempt in range(250):
                        sample=generate_one(scenario,rng,requested_tier,sample_id)
                        if sample["difficulty"]==requested_tier and sample_spatially_valid(sample): break
                    else:
                        raise RuntimeError(
                            f"could not construct spatially valid {scenario}/{requested_tier} "
                            "after 250 attempts"
                        )
                    sample["requested_generation_band"]=requested_tier
                    h=canonical_hash(sample)
                    if h in hashes[split] or (split=="eval" and h in hashes["train"]):
                        raise RuntimeError(f"unexpected exact duplicate {sample_id}")
                    hashes[split].add(h); path=(train_dir if split=="train" else eval_dir)/f"{sample_id}.json"
                    text=json.dumps(sample,indent=2); path.write_text(text); digest=hashlib.sha256(text.encode()).hexdigest()
                    manifest.append({"split":split,"scenario_type":scenario,"difficulty":sample["difficulty"],"requested_band":requested_tier,"scenario_id":sample_id,"sha256":digest,"path":path.relative_to(out).as_posix()})
                    counts[(split,scenario,sample["difficulty"])]+=1; global_id+=1
    with (meta/"manifest.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(manifest[0])); w.writeheader(); w.writerows(manifest)
    summary={
        "dataset_name":"LaneDiff-Synth-Spatial-v4.4",
        "task_scope":"open_loop_geometry_only",
        "trajectory_parameterization":TRAJECTORY_PARAMETERIZATION,
        "temporal_semantics":"none",
        "dynamic_feasibility_evaluated":False,
        "actor_observation":"present_state_only",
        "ego_footprint_m":{"length":EGO_LENGTH_M,"width":EGO_WIDTH_M},
        "spatial_actor_margin_m":ACTOR_MARGIN_M,
        "num_train":train_per_scenario*len(SCENARIOS),
        "num_eval":eval_per_scenario*len(SCENARIOS),
        "train_per_scenario":train_per_scenario,
        "eval_per_scenario":eval_per_scenario,
        "seed":seed,
        "eval_seed":seed+1_000_003,
        "horizon":HORIZON,
        "map_shape":[13,96,96],
        "scenario_types":list(SCENARIOS),
        "generation":"full-ego-footprint spatial validation; no snapping or repair",
        "semantic_channel_limitations":{
            "channel_0":"present-state actor occupancy; velocity, class, and future occupancy unavailable",
            "channel_11":"trigger, conflict, and lane-drop zones are merged; control type unavailable",
        },
    }
    (meta/"dataset_summary.json").write_text(json.dumps(summary,indent=2))
    with (meta/"scenario_difficulty_counts.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["split","scenario_type","difficulty","count"])
        for key,count in sorted(counts.items()): w.writerow([*key,count])
    print(f"Generated {len(manifest)} LaneDiff-Synth Spatial V4.4 samples at {out.resolve()}")


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--out-dir",default="lane_diff_synth_spatial_v4_4"); p.add_argument("--train-per-scenario",type=int,default=102); p.add_argument("--eval-per-scenario",type=int,default=30); p.add_argument("--seed",type=int,default=20260715); a=p.parse_args(); generate(a.out_dir,a.train_per_scenario,a.eval_per_scenario,a.seed)


if __name__=="__main__": main()
