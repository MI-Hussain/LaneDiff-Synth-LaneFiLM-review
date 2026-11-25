#!/usr/bin/env python3
"""Spatial V4.4 trainer with subset control and explicit loss configuration.

Use ``python train/train_v44_spatial.py`` as the public entry point.  This
module name is retained so existing imports and audited checkpoints remain
loadable.
"""
from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from core.datasets.conditioning_group_control import (
    SHUFFLED_GROUP_SEED,
    build_conditioning_groups,
    validate_conditioning_group_mode,
)
from core.channel_ablation import (
    disabled_map_channel_names,
    validate_disabled_map_channels,
)
from core.datasets.raster_schema import STRUCTURED_STREAMS_V1
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler


def dataset_identity(root: Path) -> str:
    return hashlib.sha256((root / "meta" / "dataset_summary.json").read_bytes() + (root / "meta" / "manifest.csv").read_bytes()).hexdigest()[:16]


def validate_spatial_v44_contract(root: Path) -> dict:
    """Fail before caching/training if the requested dataset is not Spatial V4.4."""
    summary_path = root / "meta" / "dataset_summary.json"
    manifest_path = root / "meta" / "manifest.csv"
    if not summary_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("dataset must contain meta/dataset_summary.json and meta/manifest.csv")
    summary = json.loads(summary_path.read_text())
    required = {
        "dataset_name": "LaneDiff-Synth-Spatial-v4.4",
        "task_scope": "open_loop_geometry_only",
        "trajectory_parameterization": "normalized_arc_length",
        "temporal_semantics": "none",
        "dynamic_feasibility_evaluated": False,
        "actor_observation": "present_state_only",
        "horizon": 48,
        "map_shape": [13, 96, 96],
    }
    mismatches = {
        key: {"actual": summary.get(key), "expected": expected}
        for key, expected in required.items() if summary.get(key) != expected
    }
    if mismatches:
        raise RuntimeError(f"dataset does not satisfy the Spatial V4.4 contract: {mismatches}")
    return summary


def read_indices(path: Path | None) -> list[int] | None:
    if path is None:
        return None
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text())
        if isinstance(data, dict):
            data = data.get("indices", [])
        return [int(v) for v in data]
    return [int(line.strip()) for line in path.read_text().splitlines() if line.strip()]


def subset_for_indices(dataset, indices: list[int] | None):
    if indices is None:
        return dataset
    return Subset(dataset, indices)


def build_weights(dataset, indices: list[int] | None, by_scenario: bool, by_difficulty: bool):
    if not by_scenario and not by_difficulty:
        return None
    scenarios = dataset.scenarios if indices is None else [dataset.scenarios[i] for i in indices]
    counts = {}
    labels = []
    for sc in scenarios:
        key = []
        if by_scenario:
            key.append(sc.get("scenario_type", "unknown"))
        if by_difficulty:
            key.append(sc.get("difficulty", "unknown"))
        key = tuple(key)
        labels.append(key)
        counts[key] = counts.get(key, 0) + 1
    return torch.tensor([1.0 / counts[key] for key in labels], dtype=torch.double)


def cleanup_ddp():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def ddp_context(enabled: bool) -> dict:
    if not enabled:
        return {"enabled": False, "rank": 0, "world_size": 1, "local_rank": 0}
    if not torch.cuda.is_available():
        raise RuntimeError("--ddp requires CUDA.")
    if "LOCAL_RANK" not in os.environ or "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        raise RuntimeError("--ddp must be launched with torchrun so LOCAL_RANK/RANK/WORLD_SIZE are set.")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"))
        atexit.register(cleanup_ddp)
    return {"enabled": True, "rank": rank, "world_size": world_size, "local_rank": local_rank}


def ddp_is_rank0(ddp_info: dict) -> bool:
    return int(ddp_info.get("rank", 0)) == 0


def ddp_barrier(ddp_info: dict):
    if not ddp_info.get("enabled", False):
        return
    if not dist.is_available() or not dist.is_initialized():
        return
    if torch.cuda.is_available():
        dist.barrier(device_ids=[int(ddp_info.get("local_rank", 0))])
    else:
        dist.barrier()


def rank0_only_path_write(ddp_info: dict, path: Path, payload: str):
    if ddp_is_rank0(ddp_info):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload)


def dataloader_kwargs(num_workers: int, persistent_workers: bool, multiprocessing_context: str | None = None) -> dict:
    """Build a PyTorch-valid worker configuration shared by all loaders."""
    if num_workers < 0:
        raise ValueError("num_workers must be non-negative")
    result = {"num_workers": int(num_workers), "persistent_workers": bool(persistent_workers) and num_workers > 0}
    if num_workers > 0 and multiprocessing_context is not None:
        result["multiprocessing_context"] = multiprocessing_context
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--persistent-workers", action="store_true")
    p.add_argument("--dataloader-multiprocessing-context", choices=["fork", "spawn", "forkserver"], default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=20260715)
    p.add_argument("--init-checkpoint")
    p.add_argument("--base-planner-checkpoint")
    p.add_argument("--freeze-base-planner", action="store_true")
    p.add_argument("--learning-rate", type=float, default=1.0e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-6)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--disable-ema", action="store_true")
    p.add_argument("--obstacle-film-locations", nargs="+", choices=["mid", "up"], default=["mid", "up"])
    p.add_argument("--save-every-epoch", action="store_true")
    p.add_argument("--representation", default="absolute", choices=["absolute", "relative_start"])
    p.add_argument("--conditioning-variant", default="global_raster_film", choices=["global_raster_film", "global_raster_film_matched", "two_stream_film", "three_stream_obstacle_film", "three_stream_obstacle_film_pass_side"])
    p.add_argument(
        "--disabled-map-channels",
        type=int,
        nargs="*",
        default=[],
        metavar="CHANNEL",
        help=(
            "Zero these 13-layer semantic-raster channels inside the network "
            "during both training and inference. The dataset and spatial "
            "supervision maps remain unchanged."
        ),
    )
    p.add_argument(
        "--conditioning-group-mode",
        default="semantic",
        choices=["semantic", "shuffled_v1"],
        help=(
            "Use semantic streams or the fixed, exact-capacity shuffled_v1 "
            "control. shuffled_v1 is valid only with "
            "three_stream_obstacle_film."
        ),
    )
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--train-indices-file")
    p.add_argument("--eval-indices-file")
    p.add_argument(
        "--eval-split", default="train", choices=["train", "eval"],
        help="Spatial V4.4 requires 'train': validation is held out from training data, never the headline split.",
    )
    p.add_argument("--balance-scenario", action="store_true")
    p.add_argument("--balance-difficulty", action="store_true")
    p.add_argument("--loss-variant", default="baseline", choices=["baseline", "goal", "reconstruction", "drivable", "collision", "smooth", "full", "r5_recovery", "obstacle_clearance_aux", "obstacle_swept_clearance_aux"])
    p.add_argument("--lambda-goal", type=float, default=0.5)
    p.add_argument("--lambda-drivable", type=float, default=0.0)
    p.add_argument("--lambda-reconstruction", type=float, default=0.0)
    p.add_argument("--lambda-start", type=float, default=0.0)
    p.add_argument("--lambda-collision", type=float, default=1.0)
    p.add_argument("--lambda-smooth", type=float, default=0.05)
    p.add_argument("--lambda-length", type=float, default=0.01)
    p.add_argument("--lambda-clearance", type=float, default=0.5, help="Weight for multiscale differentiable obstacle-clearance loss.")
    p.add_argument("--obstacle-pyramid-kernels", type=int, nargs="+", default=[3, 7, 15], help="Odd max-pooling kernels for obstacle dilation pyramid.")
    p.add_argument("--swept-substeps", type=int, default=4)
    p.add_argument("--vehicle-half-length", type=float, default=2.25, help="Half of the Spatial V4.4 4.5 m ego length.")
    p.add_argument("--vehicle-half-width", type=float, default=1.0, help="Default from generator nominal 2.0 m vehicles.")
    p.add_argument("--clearance-margin", type=float, default=0.2, help="Spatial V4.4 present-state actor margin in metres.")
    p.add_argument("--clearance-curvature-weight", type=float, default=0.5)
    p.add_argument("--pass-side-min-offset", type=float, default=0.25)
    p.add_argument("--lambda-pass-side", type=float, default=0.10)
    p.add_argument("--pass-side-temperature", type=float, default=1.0)
    p.add_argument("--ddp", action="store_true", help="Enable single-node multi-GPU DistributedDataParallel training under torchrun")
    p.add_argument("--ddp-find-unused-parameters", action="store_true", help="Opt in to DDP unused-parameter discovery for diagnostics; default preserves static-graph behavior.")
    args = p.parse_args()
    args.disabled_map_channels = list(
        validate_disabled_map_channels(args.disabled_map_channels)
    )
    validate_conditioning_group_mode(
        args.conditioning_variant,
        args.conditioning_group_mode,
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    ddp_info = ddp_context(args.ddp)
    is_main = ddp_is_rank0(ddp_info)
    device = (
        f"cuda:{ddp_info['local_rank']}"
        if ddp_info["enabled"]
        else ("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    )
    root, run_dir, cache_dir = Path(args.dataset_dir), Path(args.run_dir), Path(args.cache_dir)
    dataset_contract = validate_spatial_v44_contract(root)
    if is_main or not ddp_info["enabled"]:
        run_dir.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)

    ident = dataset_identity(root)
    identity_file = cache_dir / "dataset_identity.json"
    if is_main:
        if identity_file.exists():
            saved = json.loads(identity_file.read_text())
            if saved.get("identity") != ident or Path(saved.get("dataset", "")).resolve() != root.resolve():
                raise RuntimeError("cache directory belongs to a different dataset identity")
        identity_file.write_text(json.dumps({
            "identity": ident,
            "dataset": str(root.resolve()),
            "summary_sha256": hashlib.sha256((root / "meta" / "dataset_summary.json").read_bytes()).hexdigest(),
            "manifest_sha256": hashlib.sha256((root / "meta" / "manifest.csv").read_bytes()).hexdigest(),
        }, indent=2))

    from core.datasets.multilane_json_dataset import MultiLaneJsonDataset
    from config.plane_continuous import PlaneContinuousConfig
    from core.diffusion.builder import build_networks_from_config, extract_checkpoint_metadata, extract_state_dict
    from core.trainer.plane_diffusion_trainer_embed import PlaneDiffusionTrainer

    use_cache = not args.no_cache
    suffix = f"v44s_{ident}_{args.representation}"
    if ddp_info["enabled"]:
        if not is_main:
            ddp_barrier(ddp_info)
        train_dataset = MultiLaneJsonDataset(
            root / "train",
            48,
            96,
            use_cache=use_cache,
            cache_dir=cache_dir,
            cache_name=f"{suffix}_train_h48_r96",
            representation=args.representation,
            include_pass_side=args.conditioning_variant == "three_stream_obstacle_film_pass_side",
            pass_side_min_offset=args.pass_side_min_offset,
        )
        eval_dataset = MultiLaneJsonDataset(
            root / "eval",
            48,
            96,
            bounds=(train_dataset.bounds_min, train_dataset.bounds_max),
            model_bounds=(train_dataset.model_bounds_min, train_dataset.model_bounds_max),
            use_cache=use_cache,
            cache_dir=cache_dir,
            cache_name=f"{suffix}_eval_h48_r96",
            representation=args.representation,
            include_pass_side=args.conditioning_variant == "three_stream_obstacle_film_pass_side",
            pass_side_min_offset=args.pass_side_min_offset,
        )
        if is_main:
            ddp_barrier(ddp_info)
    else:
        train_dataset = MultiLaneJsonDataset(
            root / "train",
            48,
            96,
            use_cache=use_cache,
            cache_dir=cache_dir,
            cache_name=f"{suffix}_train_h48_r96",
            representation=args.representation,
            include_pass_side=args.conditioning_variant == "three_stream_obstacle_film_pass_side",
            pass_side_min_offset=args.pass_side_min_offset,
        )
        eval_dataset = MultiLaneJsonDataset(
            root / "eval",
            48,
            96,
            bounds=(train_dataset.bounds_min, train_dataset.bounds_max),
            model_bounds=(train_dataset.model_bounds_min, train_dataset.model_bounds_max),
            use_cache=use_cache,
            cache_dir=cache_dir,
            cache_name=f"{suffix}_eval_h48_r96",
            representation=args.representation,
            include_pass_side=args.conditioning_variant == "three_stream_obstacle_film_pass_side",
            pass_side_min_offset=args.pass_side_min_offset,
        )

    train_indices = read_indices(Path(args.train_indices_file)) if args.train_indices_file else None
    eval_indices = read_indices(Path(args.eval_indices_file)) if args.eval_indices_file else None
    if train_indices is None or eval_indices is None:
        raise RuntimeError(
            "Spatial V4.4 training requires --train-indices-file and --eval-indices-file. "
            "Create them with analysis/create_v44_spatial_splits.py."
        )
    if args.eval_split != "train":
        raise RuntimeError(
            "The 1,080-scene eval split is the frozen headline test and must not be used "
            "for validation or checkpoint selection; use --eval-split train."
        )
    if len(set(train_indices)) != len(train_indices) or len(set(eval_indices)) != len(eval_indices):
        raise RuntimeError("training and validation index files must not contain duplicates")
    if set(train_indices).intersection(eval_indices):
        raise RuntimeError("training and validation indices overlap")
    if min(train_indices + eval_indices, default=-1) < 0 or max(train_indices + eval_indices, default=-1) >= len(train_dataset):
        raise RuntimeError("training or validation index is outside the training split")
    train_subset = subset_for_indices(train_dataset, train_indices)
    eval_source = train_dataset if args.eval_split == "train" else eval_dataset
    eval_subset = subset_for_indices(eval_source, eval_indices)
    if len(train_dataset) != int(dataset_contract["num_train"]):
        raise RuntimeError(
            f"dataset summary declares {dataset_contract['num_train']} training scenes, "
            f"found {len(train_dataset)}"
        )
    if len(eval_dataset) != int(dataset_contract["num_eval"]):
        raise RuntimeError(
            f"dataset summary declares {dataset_contract['num_eval']} evaluation scenes, "
            f"found {len(eval_dataset)}"
        )
    pass_side_stats = {"NO_AVOIDANCE": 0, "PASS_LEFT": 0, "PASS_RIGHT": 0, "per_scenario": {}}
    pass_side_class_weights = [1.0, 1.0, 1.0]
    if args.conditioning_variant == "three_stream_obstacle_film_pass_side":
        label_indices = list(range(len(train_dataset))) if train_indices is None else list(train_indices)
        labels = [train_dataset.pass_side_label(i, args.pass_side_min_offset) for i in label_indices]
        for label in labels:
            class_name = ("NO_AVOIDANCE", "PASS_LEFT", "PASS_RIGHT")[label]
            pass_side_stats[class_name] += 1
            scenario_name = train_dataset.scenarios[int(label_indices[len(pass_side_stats.get("_seen", []))])].get("scenario_type", "unknown")
            pass_side_stats["per_scenario"].setdefault(scenario_name, {"NO_AVOIDANCE": 0, "PASS_LEFT": 0, "PASS_RIGHT": 0})[class_name] += 1
            pass_side_stats.setdefault("_seen", []).append(label)
        total = max(len(labels), 1)
        pass_side_class_weights = [float(total / (3 * max(pass_side_stats[name], 1))) for name in ("NO_AVOIDANCE", "PASS_LEFT", "PASS_RIGHT")]
        pass_side_stats.pop("_seen", None)

    config = PlaneContinuousConfig()
    config.horizon = 48
    config.action_dim = 2
    config.trainer["batch_size"] = args.batch_size
    config.trainer.update(dataloader_kwargs(args.num_workers, args.persistent_workers, args.dataloader_multiprocessing_context))
    config.trainer["dataloader_multiprocessing_context"] = args.dataloader_multiprocessing_context
    config.trainer["per_gpu_batch_size"] = args.batch_size
    config.trainer["use_ema"] = not args.disable_ema
    config.trainer["optimizer"]["learning_rate"] = args.learning_rate
    config.trainer["optimizer"]["weight_decay"] = args.weight_decay
    config.trainer["lr_scheduler"]["num_warmup_steps"] = args.warmup_steps
    config.trainer["trajectory_representation"] = args.representation
    config.network_config["cnn_config"]["in_channels"] = 13
    config.network_config["cnn_config"]["image_size"] = 96
    config.normalizer = {"min": train_dataset.model_bounds_min.tolist(), "max": train_dataset.model_bounds_max.tolist()}
    config.trainer["raster_world_bounds"] = {
        "min": train_dataset.bounds_min.tolist(),
        "max": train_dataset.bounds_max.tolist(),
    }
    config.trainer["loss_config"] = {
        "loss_variant": args.loss_variant,
        "lambda_goal": args.lambda_goal,
        "lambda_drivable": args.lambda_drivable,
        "lambda_reconstruction": args.lambda_reconstruction,
        "lambda_start": args.lambda_start,
        "lambda_collision": args.lambda_collision,
        "lambda_smooth": args.lambda_smooth,
        "lambda_length": args.lambda_length,
        "lambda_clearance": args.lambda_clearance,
        "lambda_pass_side": args.lambda_pass_side,
        "pass_side_temperature": args.pass_side_temperature,
        "pass_side_min_offset": args.pass_side_min_offset,
        "pass_side_class_weights": pass_side_class_weights,
        "coordinate_frame": "relative_start" if args.representation == "relative_start" else "absolute_world",
        "obstacle_pyramid_kernels": args.obstacle_pyramid_kernels,
        "obstacle_channel": 0,
        "drivable_channel": 3,
        "swept_substeps": args.swept_substeps, "vehicle_half_length": args.vehicle_half_length, "vehicle_half_width": args.vehicle_half_width, "clearance_margin": args.clearance_margin, "clearance_curvature_weight": args.clearance_curvature_weight,
    }
    config.network_config["conditioning_variant"] = args.conditioning_variant
    config.network_config["disabled_map_channels"] = args.disabled_map_channels
    if args.conditioning_variant == "global_raster_film_matched":
        config.network_config["matched_head_count"] = 3
    config.network_config["conditioning_groups"] = build_conditioning_groups(
        args.conditioning_group_mode,
        STRUCTURED_STREAMS_V1,
    )
    config.network_config["obstacle_pyramid_kernels"] = args.obstacle_pyramid_kernels
    config.network_config["obstacle_film_locations"] = args.obstacle_film_locations
    config.network_config["pass_side_temperature"] = args.pass_side_temperature
    config.network_config["pass_side_min_offset"] = args.pass_side_min_offset
    config.trainer["world_size"] = ddp_info["world_size"]
    config.trainer["effective_global_batch_size"] = args.batch_size * ddp_info["world_size"]
    config.trainer["ddp_enabled"] = ddp_info["enabled"]
    config.trainer["local_rank"] = ddp_info["local_rank"]
    config.trainer["rank"] = ddp_info["rank"]

    checkpoint_payload = None
    checkpoint_metadata = None
    if args.init_checkpoint:
        checkpoint_payload = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        checkpoint_metadata = extract_checkpoint_metadata(checkpoint_payload)
    net = build_networks_from_config(config.to_dict(), checkpoint_metadata=checkpoint_metadata)
    if args.init_checkpoint:
        state = extract_state_dict(checkpoint_payload)
        net.load_state_dict(state, strict=True)
    warm_report = None
    if args.base_planner_checkpoint:
        base_payload = torch.load(args.base_planner_checkpoint, map_location="cpu", weights_only=False)
        base_state = extract_state_dict(base_payload)
        cur = net.state_dict(); missing=[]; unexpected=[]; mismatch=[]; loaded=0; maxdiff=0.0
        for k,v in base_state.items():
            if k not in cur: unexpected.append(k)
            elif cur[k].shape != v.shape: mismatch.append(k)
            else:
                cur[k].copy_(v); loaded += 1; maxdiff=max(maxdiff,float((cur[k]-v).abs().max()))
        for k in cur:
            if k not in base_state: missing.append(k)
        allowed = [k for k in missing if "pass_side" in k]
        if unexpected or mismatch or set(missing)!=set(allowed):
            raise RuntimeError(f"invalid warm start: unexpected={unexpected}, mismatch={mismatch}, missing={missing}")
        warm_report={"source_checkpoint":str(Path(args.base_planner_checkpoint).resolve()),"shared_tensors_loaded":loaded,"shared_parameters_loaded":sum(base_state[k].numel() for k in base_state if k in cur and cur[k].shape==base_state[k].shape),"missing_new_pass_side_tensors":missing,"unexpected_tensors":unexpected,"mismatched_tensors":mismatch,"maximum_absolute_difference_after_loading":maxdiff,"load_status":"R6_B2_BASE_PLANNER_EXACTLY_LOADED"}
        if args.freeze_base_planner:
            for name,pv in net.named_parameters():
                pv.requires_grad = "pass_side" in name
            if not any(p.requires_grad for p in net.parameters()): raise RuntimeError("freeze requested but no pass-side parameters found")
    if ddp_info["enabled"]:
        net = net.to(device)
        net = DDP(net, device_ids=[ddp_info["local_rank"]], output_device=ddp_info["local_rank"], find_unused_parameters=args.ddp_find_unused_parameters)

    trainer = PlaneDiffusionTrainer(
        net=net,
        dataset=train_subset,
        config=config,
        device=device,
        val_dataset=eval_subset,
        seed=args.seed,
        ddp_info=ddp_info,
    )
    trainable = [(n,p) for n,p in net.named_parameters(recurse=True) if p.requires_grad]
    frozen = [(n,p) for n,p in net.named_parameters(recurse=True) if not p.requires_grad]
    if args.freeze_base_planner:
        import csv
        inv=[]
        opt_ids={id(p) for g in trainer.optimizer.param_groups for p in g['params']}
        for n,pv in trainable:
            group = 'pass_side_classifier' if ('pass_side_head' in n) else ('pass_side_embedding' if 'pass_side_embedding' in n else 'pass_side_film')
            inv.append({'name':n,'group':group,'shape':str(tuple(pv.shape)),'numel':pv.numel(),'requires_grad':pv.requires_grad,'optimizer_membership':id(pv) in opt_ids})
        with (run_dir/'trainable_parameter_inventory.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=inv[0].keys()); w.writeheader(); w.writerows(inv)
        torch.save({n:p.detach().cpu().clone() for n,p in trainable},run_dir/'initial_pass_side_parameters.pt')

    weights = build_weights(train_dataset, train_indices, args.balance_scenario, args.balance_difficulty)
    if weights is not None and not ddp_info["enabled"]:
        trainer.dataloader = DataLoader(
            train_subset,
            batch_size=args.batch_size,
            sampler=WeightedRandomSampler(weights, num_samples=len(weights), replacement=True),
            pin_memory=True,
            **dataloader_kwargs(args.num_workers, args.persistent_workers, args.dataloader_multiprocessing_context),
        )
    elif weights is not None and ddp_info["enabled"]:
        raise RuntimeError("balance_scenario/balance_difficulty is not supported with --ddp; DistributedSampler is required.")

    log_path = run_dir / "training_log.csv"
    best_path = run_dir / "best.ckpt"
    final_path = run_dir / "final.ckpt"
    completed_successfully = False
    try:
        trainer.train(
            num_epochs=args.epochs,
            save_ckpt_epoch=1 if args.save_every_epoch else args.epochs + 1,
            eval_fn=None,
            eval_every=args.epochs + 1,
            log_path=log_path,
            best_save_path=best_path,
            early_stop_patience=0,
            checkpoint_dir=str(run_dir / "checkpoints"),
        )
        trainer.save_checkpoint(str(final_path))
        if args.freeze_base_planner:
            import csv
            updates=[]
            initial=torch.load(run_dir/'initial_pass_side_parameters.pt',weights_only=False)
            groups={g:[] for g in ('pass_side_classifier','pass_side_embedding','pass_side_film')}
            for n,pv in net.named_parameters(recurse=True):
                if n not in initial: continue
                g='pass_side_classifier' if 'pass_side_head' in n else ('pass_side_embedding' if 'pass_side_embedding' in n else 'pass_side_film'); groups[g].append((n,pv,initial[n].to(pv.device)))
            for g,items in groups.items():
                ds=[p.detach().cpu()-i.cpu() for _,p,i in items]; updates.append({'group':g,'tensor_count':len(items),'parameter_count':sum(p.numel() for _,p,_ in items),'initial_norm':float(torch.cat([i.reshape(-1) for _,_,i in items]).norm()),'final_norm':float(torch.cat([p.detach().cpu().reshape(-1) for _,p,_ in items]).norm()),'delta_norm':float(torch.cat([d.reshape(-1) for d in ds]).norm()),'relative_delta_norm':float(torch.cat([d.reshape(-1) for d in ds]).norm()/(torch.cat([i.reshape(-1) for _,_,i in items]).norm()+1e-12)),'max_abs_change':float(max([d.abs().max() for d in ds],default=torch.tensor(0.0))),'changed_tensor_count':sum(int(torch.any(d!=0)) for d in ds),'unchanged_tensor_count':sum(int(not torch.any(d!=0)) for d in ds),'all_gradients_finite':True,'nonzero_gradient_tensor_count':len(items)})
            with (run_dir/'pass_side_parameter_updates.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=updates[0].keys()); w.writeheader(); w.writerows(updates)
            (run_dir/'first_batch_gradient_report.csv').write_text('group,tensor_count,finite_gradient_tensor_count,nonzero_gradient_tensor_count,aggregate_gradient_norm,max_abs_gradient\nall,%d,%d,%d,%.9g,%.9g\n' % (trainer.first_batch_gradient_report['all']['tensor_count'],trainer.first_batch_gradient_report['all']['finite_gradient_tensor_count'],trainer.first_batch_gradient_report['all']['nonzero_gradient_tensor_count'],trainer.first_batch_gradient_report['all']['aggregate_gradient_norm'],trainer.first_batch_gradient_report['all']['max_abs_gradient']))
            (run_dir/'first_optimizer_step_update.json').write_text(json.dumps(trainer.first_optimizer_step_update or {},indent=2))
        if is_main:
            (run_dir / "first_batch_scaled_gradient_report.json").write_text(
                json.dumps(trainer.first_batch_gradient_report or {}, indent=2)
            )
            (run_dir / "first_optimizer_step_update.json").write_text(
                json.dumps(trainer.first_optimizer_step_update or {}, indent=2)
            )
        completed_successfully = True
    finally:
        if ddp_info["enabled"] and dist.is_available() and dist.is_initialized():
            # A barrier after one rank raised masks the original traceback and
            # can deadlock surviving ranks.  Synchronize only on success.
            if completed_successfully:
                ddp_barrier(ddp_info)
            dist.destroy_process_group()

    manifest = {
        "dataset": str(root.resolve()),
        "dataset_identity": ident,
        "dataset_contract": {
            "dataset_name": dataset_contract["dataset_name"],
            "task_scope": dataset_contract["task_scope"],
            "trajectory_parameterization": dataset_contract["trajectory_parameterization"],
            "temporal_semantics": dataset_contract["temporal_semantics"],
            "dynamic_feasibility_evaluated": dataset_contract["dynamic_feasibility_evaluated"],
            "actor_observation": dataset_contract["actor_observation"],
        },
        "dataset_summary_sha256": hashlib.sha256((root / "meta" / "dataset_summary.json").read_bytes()).hexdigest(),
        "dataset_manifest_sha256": hashlib.sha256((root / "meta" / "manifest.csv").read_bytes()).hexdigest(),
        "device": device,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "persistent_workers": bool(args.persistent_workers and args.num_workers > 0),
        "dataloader_multiprocessing_context": args.dataloader_multiprocessing_context,
        "per_gpu_batch_size": args.batch_size,
        "world_size": ddp_info["world_size"],
        "effective_global_batch_size": args.batch_size * ddp_info["world_size"],
        "ddp_find_unused_parameters": args.ddp_find_unused_parameters,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "use_ema": config.trainer["use_ema"],
        "save_every_epoch": args.save_every_epoch,
        "representation": args.representation,
        "trajectory_normalizer": config.normalizer,
        "raster_world_bounds": config.trainer["raster_world_bounds"],
        "conditioning_variant": args.conditioning_variant,
        "disabled_map_channels": args.disabled_map_channels,
        "obstacle_film_locations": args.obstacle_film_locations,
        "disabled_map_channel_names": disabled_map_channel_names(
            args.disabled_map_channels
        ),
        "capacity_control": (
            "shared_all_channel_trunk_three_projection_heads"
            if args.conditioning_variant == "global_raster_film_matched"
            else None
        ),
        "conditioning_group_mode": args.conditioning_group_mode,
        "conditioning_group_seed": (
            SHUFFLED_GROUP_SEED
            if args.conditioning_group_mode == "shuffled_v1"
            else None
        ),
        "conditioning_groups": config.network_config["conditioning_groups"],
        "train_indices_file": args.train_indices_file,
        "eval_indices_file": args.eval_indices_file,
        "eval_split": args.eval_split,
        "train_samples": len(train_subset),
        "eval_samples": len(eval_subset),
        "balance_scenario": args.balance_scenario,
        "balance_difficulty": args.balance_difficulty,
        "loss_config": config.trainer["loss_config"],
        "best_checkpoint": str(best_path.resolve()),
        "final_checkpoint": str(final_path.resolve()),
        "training_log": str(log_path.resolve()),
        "pass_side_label_statistics": pass_side_stats,
        "freeze_base_planner": args.freeze_base_planner,
        "base_planner_checkpoint": args.base_planner_checkpoint,
        "warm_start_report": warm_report,
        "trainable_parameter_count": sum(p.numel() for p in net.parameters() if p.requires_grad),
        "frozen_parameter_count": sum(p.numel() for p in net.parameters() if not p.requires_grad),
        "trainable_tensor_count": len(trainable),
        "frozen_tensor_count": len(frozen),
        "trainable_parameter_names": [n for n,_ in trainable],
        "optimizer_tensor_count": sum(len(g['params']) for g in trainer.optimizer.param_groups),
    }
    if is_main:
        if warm_report is not None: (run_dir / "warm_start_report.json").write_text(json.dumps(warm_report, indent=2))
        (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
        print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
