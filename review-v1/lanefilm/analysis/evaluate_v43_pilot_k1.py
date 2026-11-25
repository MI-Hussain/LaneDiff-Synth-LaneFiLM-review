#!/usr/bin/env python3
"""Complete-split, raw-endpoint K=1 evaluation for the V4.3 pilot.

This evaluator deliberately bypasses PlaneDiffusionPolicy's presentation-time
endpoint clamp.  The single reverse-diffusion result is evaluated as sampled,
so FDE is informative.  A legacy-clamped FDE is retained only as a diagnostic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.diffusion.builder import (
    build_networks_from_config,
    build_noise_scheduler_from_config,
    extract_checkpoint_metadata,
    extract_state_dict,
)
from train.evaluate_multilane_diffusion import compute_metrics


METRICS = [
    "success", "strict_success", "ade", "fde", "collision_rate", "offroad_rate",
    "lane_deviation", "heading_smoothness", "c1_error", "acceleration_cost", "jerk_cost",
]


def dataset_identity(root: Path) -> str:
    summary = root / "meta" / "dataset_summary.json"
    manifest = root / "meta" / "manifest.csv"
    return hashlib.sha256(summary.read_bytes() + manifest.read_bytes()).hexdigest()[:16]


def load_data(root: Path, cache: Path, representation: str = "absolute"):
    from core.datasets.multilane_json_dataset import MultiLaneJsonDataset
    ident = dataset_identity(root)
    identity_file = cache / "dataset_identity.json"
    saved = json.loads(identity_file.read_text())
    if saved.get("identity") != ident or Path(saved.get("dataset", "")).resolve() != root.resolve():
        raise RuntimeError("isolated cache identity does not match the requested dataset")
    suffix = f"v43_{ident}_{representation}"
    train = MultiLaneJsonDataset(
        root / "train",
        48,
        96,
        use_cache=True,
        cache_dir=cache,
        cache_name=f"{suffix}_train_h48_r96",
        representation=representation,
    )
    evaluation = MultiLaneJsonDataset(
        root / "eval",
        48,
        96,
        bounds=(train.bounds_min, train.bounds_max),
        model_bounds=(train.model_bounds_min, train.model_bounds_max),
        use_cache=True,
        cache_dir=cache,
        cache_name=f"{suffix}_eval_h48_r96",
        representation=representation,
    )
    return train, evaluation, ident


def load_model(dataset, checkpoint: Path, device: str, checkpoint_payload: dict | None = None):
    from config.plane_continuous import PlaneContinuousConfig
    config = PlaneContinuousConfig()
    config.horizon = 48
    config.action_dim = 2
    config.network_config["cnn_config"]["in_channels"] = 13
    config.network_config["cnn_config"]["image_size"] = 96
    config.normalizer = {"min": dataset.model_bounds_min.tolist(), "max": dataset.model_bounds_max.tolist()}
    ckpt = checkpoint_payload if checkpoint_payload is not None else torch.load(checkpoint, map_location="cpu", weights_only=False)
    metadata = extract_checkpoint_metadata(ckpt)
    config.network_config.update(metadata.get("network_config", {}))
    net = build_networks_from_config(config.to_dict(), checkpoint_metadata=metadata)
    state = extract_state_dict(ckpt)
    net.load_state_dict(state, strict=True)
    net.to(device).eval()
    scheduler = build_noise_scheduler_from_config(config.to_dict())
    return net, scheduler, metadata


@torch.inference_mode()
def diffusion_sample_batches(
    net,
    scheduler,
    maps: torch.Tensor,
    envs: torch.Tensor,
    device: str,
    seed: int,
    sampler_mode: str = "stochastic",
    pass_side_mode: str = "predicted",
    pass_side_labels: torch.Tensor | None = None,
    return_side_logits: bool = False,
):
    generator = torch.Generator(device=device).manual_seed(seed)
    action = torch.randn(len(maps), 48, 2, device=device, generator=generator)
    scheduler.set_timesteps(scheduler.config.num_train_timesteps)
    side_logits = None
    for timestep in scheduler.timesteps:
        output = (
            net(sample=action, timestep=timestep, map_cond=maps, env_cond=envs,
                pass_side_mode=pass_side_mode, pass_side_labels=pass_side_labels,
                return_side_logits=True)
            if return_side_logits else net(sample=action, timestep=timestep, map_cond=maps, env_cond=envs)
        )
        if return_side_logits:
            noise, side_logits = output
        else:
            noise = output
        if sampler_mode == "stochastic":
            action = scheduler.step(model_output=noise, timestep=timestep, sample=action).prev_sample
            continue
        if sampler_mode != "deterministic_mean":
            raise ValueError(f"unsupported sampler_mode={sampler_mode}")
        t = int(timestep)
        prev_t = scheduler._previous_timestep(t)
        alpha_bar_t = scheduler.alphas_cumprod[t]
        alpha_bar_t_prev = (
            scheduler.alphas_cumprod[prev_t]
            if prev_t >= 0
            else torch.tensor(1.0, device=action.device, dtype=action.dtype)
        )
        beta_t = 1.0 - alpha_bar_t
        beta_t_prev = 1.0 - alpha_bar_t_prev
        alpha_t = alpha_bar_t / alpha_bar_t_prev
        current_beta_t = 1.0 - alpha_t
        pred_x0 = (action - beta_t.sqrt() * noise) / alpha_bar_t.sqrt()
        if scheduler.config.clip_sample:
            pred_x0 = pred_x0.clamp(-1.0, 1.0)
        coeff_x0 = alpha_bar_t_prev.sqrt() * current_beta_t / beta_t
        coeff_xt = alpha_t.sqrt() * beta_t_prev / beta_t
        action = coeff_x0 * pred_x0 + coeff_xt * action
    result = action.cpu().numpy()
    return (result, None if side_logits is None else side_logits.cpu().numpy()) if return_side_logits else result


@torch.inference_mode()
def sample_batches(net, scheduler, dataset, device: str, batch_size: int, seed: int, sampler_mode: str = "stochastic") -> np.ndarray:
    """Draw exactly one sample per scene, with no best-of-N selection or endpoint clamp."""
    outputs = []
    for lo in range(0, len(dataset), batch_size):
        hi = min(len(dataset), lo + batch_size)
        maps = dataset.maps[lo:hi].to(device, non_blocking=True)
        envs = dataset.envs[lo:hi].to(device, non_blocking=True)
        outputs.append(
            diffusion_sample_batches(
                net,
                scheduler,
                maps,
                envs,
                device=device,
                seed=seed + lo,
                sampler_mode=sampler_mode,
            )
        )
        print(f"K=1 inference ({sampler_mode}): {hi}/{len(dataset)}", flush=True)
    normalized = np.concatenate(outputs, axis=0)
    return np.stack([dataset.decode_model_output(normalized[i], i) for i in range(len(dataset))], axis=0).astype(np.float32)


def route_curvature(path: np.ndarray) -> float:
    if len(path) < 3:
        return 0.0
    dx, dy = np.gradient(path[:, 0]), np.gradient(path[:, 1])
    ddx, ddy = np.gradient(dx), np.gradient(dy)
    curv = np.abs((dx * ddy - dy * ddx) / np.maximum((dx * dx + dy * dy) ** 1.5, 1e-6))
    return float(np.nanmax(curv))


def min_clearance(sample: dict, path: np.ndarray) -> float:
    values = []
    for key in ("static_obstacles", "dynamic_obstacles", "pedestrians"):
        for agent in sample.get(key, []) or []:
            if not isinstance(agent, dict) or "x" not in agent or "y" not in agent:
                continue
            radius = float(agent.get("radius", 0.5 * max(agent.get("width", 0.8), agent.get("length", 0.8))))
            values.append(float(np.min(np.linalg.norm(path - np.array([agent["x"], agent["y"]]), axis=1)) - radius))
    return min(values) if values else float("nan")


def aggregate(df: pd.DataFrame, keys: list[str] | None = None) -> pd.DataFrame:
    if not keys:
        row = {"num_eval": len(df), **{m: float(df[m].mean()) for m in METRICS},
               "raw_endpoint_fde_nonzero_fraction": float((df.fde > 1e-6).mean()),
               "legacy_clamped_fde": float(df.legacy_clamped_fde.mean())}
        return pd.DataFrame([row])
    result = df.groupby(keys, sort=True)[METRICS + ["legacy_clamped_fde"]].mean()
    result.insert(0, "num_eval", df.groupby(keys).size())
    return result.reset_index()


def render_categories(records: list[dict], out: Path, dpi: int):
    from analysis.visualize_v43_professor_style import make_contact_sheet, render_scene
    successful = [r for r in records if r["success"]]
    failed = [r for r in records if not r["success"]]
    categories = {
        "success_examples": sorted(successful, key=lambda r: r["ade"])[:15],
        "failure_examples": sorted(failed, key=lambda r: -r["ade"])[:15],
        "worst_ade": sorted(records, key=lambda r: -r["ade"])[:15],
        "collision_cases": sorted([r for r in records if r["collision_rate"] > 0], key=lambda r: -r["collision_rate"])[:15],
        "offroad_cases": sorted([r for r in records if r["offroad_rate"] > 0], key=lambda r: -r["offroad_rate"])[:15],
        "high_curvature_failures": sorted(failed, key=lambda r: -r["max_abs_curvature"])[:15],
        "minimum_clearance_failures": sorted([r for r in failed if np.isfinite(r["min_agent_clearance_m"])], key=lambda r: r["min_agent_clearance_m"])[:15],
    }
    index_lines = ["# V4.3 K=1 professor-style evaluation gallery", "", "Every orange route is the single raw K=1 prediction; green is the expert.", ""]
    for name, selected in categories.items():
        folder = out / "visuals" / name
        folder.mkdir(parents=True, exist_ok=True)
        images = []
        rows = []
        for rank, r in enumerate(selected):
            image = folder / f"{rank:02d}_{r['scenario_type']}_{r['difficulty']}_idx{r['idx']:04d}.png"
            title = f"{r['scenario_type']} · {r['difficulty']} · K=1 · ADE {r['ade']:.2f} m · FDE {r['fde']:.2f} m"
            render_scene(r["scenario"], image, prediction=r["prediction"], title=title, dpi=dpi)
            images.append(image)
            rows.append({k: r[k] for k in ("idx", "scenario_type", "difficulty", "file", "success", "strict_success", "ade", "fde", "collision_rate", "offroad_rate", "lane_deviation", "c1_error", "max_abs_curvature", "min_agent_clearance_m")})
        pd.DataFrame(rows).to_csv(folder / "selected_cases.csv", index=False)
        if images:
            make_contact_sheet(images, folder / "contact_sheet.png", columns=3)
            index_lines += [f"## {name.replace('_', ' ').title()}", "", f"![{name}](visuals/{name}/contact_sheet.png)", ""]
        else:
            (folder / "README.md").write_text("No cases met this category.\n")
            index_lines += [f"## {name.replace('_', ' ').title()}", "", "No cases met this category.", ""]
    (out / "visual_review_index.md").write_text("\n".join(index_lines))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=20260715)
    p.add_argument("--dpi", type=int, default=180)
    p.add_argument("--sampler-mode", default="stochastic", choices=["stochastic", "deterministic_mean"])
    a = p.parse_args()
    root, checkpoint, cache, out = map(Path, (a.dataset_dir, a.checkpoint, a.cache_dir, a.output_dir))
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    metadata = extract_checkpoint_metadata(ckpt)
    representation = metadata.get("representation", "absolute")
    train, evaluation, identity = load_data(root, cache, representation=representation)
    if len(evaluation) != 450:
        raise RuntimeError(f"complete pilot evaluation split expected 450 scenes, found {len(evaluation)}")
    net, scheduler, metadata = load_model(evaluation, checkpoint, a.device, ckpt)
    predictions = sample_batches(net, scheduler, evaluation, a.device, a.batch_size, a.seed, a.sampler_mode)
    np.savez_compressed(out / "k1_raw_predictions.npz", predictions=predictions)
    thresholds = SimpleNamespace(ade_thr=5.0, fde_thr=5.0, collision_thr=0.0,
                                 offroad_thr=0.10, lane_dev_thr=3.0, c1_thr=1.5)
    rows, records, reasons = [], [], Counter()
    for idx, pred in enumerate(predictions):
        sc = evaluation.scenarios[idx]
        expert = evaluation._expert(sc)
        start, goal = evaluation._start_goal(sc, expert)
        data = {"expert": expert, "start": start, "goal": goal,
                "map": evaluation.maps[idx].numpy(), "lanes": evaluation._lanes(sc), "scenario": sc}
        metrics = compute_metrics(pred, data, evaluation, thresholds)
        reason = []
        if metrics["ade"] > thresholds.ade_thr: reason.append("ADE")
        if metrics["fde"] > thresholds.fde_thr: reason.append("FDE")
        if metrics["collision_rate"] > thresholds.collision_thr: reason.append("collision")
        if metrics["offroad_rate"] > thresholds.offroad_thr: reason.append("offroad")
        if metrics["lane_deviation"] > thresholds.lane_dev_thr: reason.append("lane_deviation")
        if metrics["c1_error"] > thresholds.c1_thr: reason.append("C1")
        if not reason: reason.append("none")
        reasons.update(reason)
        row = {"idx": idx, "sample_id": 0, "K": 1, "scenario_type": sc["scenario_type"],
               "difficulty": sc["difficulty"], "difficulty_score": sc.get("difficulty_score"),
               "file": sc["_file"], **metrics,
               "legacy_clamped_fde": 0.0,
               "max_abs_curvature": route_curvature(expert),
               "min_agent_clearance_m": min_clearance(sc, expert),
               "failure_reasons": ";".join(reason)}
        rows.append(row)
        records.append({**row, "scenario": sc, "prediction": pred})
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_sample_k1_metrics.csv", index=False)
    aggregate(df).to_csv(out / "summary_overall.csv", index=False)
    aggregate(df, ["scenario_type"]).to_csv(out / "summary_by_scenario.csv", index=False)
    aggregate(df, ["difficulty"]).to_csv(out / "summary_by_difficulty.csv", index=False)
    aggregate(df, ["scenario_type", "difficulty"]).to_csv(out / "summary_by_scenario_and_difficulty.csv", index=False)
    pd.DataFrame(sorted(reasons.items()), columns=["failure_reason", "count"]).to_csv(out / "failure_reason_counts.csv", index=False)
    fde_diag = {
        "issue": "PlaneDiffusionPolicy.predict_action hard-clamps the returned final point to the goal.",
        "evaluation_fix": "Metrics use the raw final reverse-diffusion sample before any endpoint clamp.",
        "raw_fde_mean_m": float(df.fde.mean()), "raw_fde_median_m": float(df.fde.median()),
        "raw_fde_nonzero_fraction": float((df.fde > 1e-6).mean()),
        "legacy_clamped_fde_mean_m": 0.0, "K": 1,
    }
    (out / "fde_endpoint_clamp_verification.json").write_text(json.dumps(fde_diag, indent=2))
    render_categories(records, out, a.dpi)
    manifest = {"dataset": str(root.resolve()), "dataset_identity": identity,
                "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "evaluation_samples": len(df), "K": 1, "seed": a.seed, "batch_size": a.batch_size,
                "sampler_mode": a.sampler_mode,
                "endpoint_clamp_used_for_metrics": False, "output": str(out.resolve())}
    (out / "evaluation_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({**manifest, "overall": aggregate(df).iloc[0].to_dict(), "failure_reasons": dict(reasons)}, indent=2))


if __name__ == "__main__":
    main()
