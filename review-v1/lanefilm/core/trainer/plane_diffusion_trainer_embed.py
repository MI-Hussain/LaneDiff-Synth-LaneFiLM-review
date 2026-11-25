from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel
import csv
import math
import numpy as np
from pathlib import Path
import time
import torch.distributed as dist
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm
from typing import Dict, Optional
from torch.utils.data.distributed import DistributedSampler

from core.diffusion.diffusion import build_noise_scheduler_from_config
from core.datasets.plane_dataset_embed import PlanePlanningDataSets
from utils.xcloud_utils import sample_point_cloud_from_grid


def build_dataloader_from_dataset_and_config(
    config: Dict,
    dataset: torch.utils.data.Dataset,
    shuffle: bool = True,
    seed: Optional[int] = None,
    sampler=None,
):
    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    trainer_config = config["trainer"]
    num_workers = int(trainer_config.get("num_workers", 4))
    persistent_workers = bool(trainer_config.get("persistent_workers", False)) and num_workers > 0
    kwargs = {}
    context = trainer_config.get("dataloader_multiprocessing_context")
    if num_workers > 0 and context is not None:
        kwargs["multiprocessing_context"] = context
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=trainer_config["batch_size"],
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        pin_memory=True,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        generator=generator,
        **kwargs,
    )


class PlaneDiffusionTrainer:
    def __init__(
        self,
        net: nn.Module,
        dataset: PlanePlanningDataSets,
        config: Dict,
        device: Optional[str] = None,
        wandb_run=None,
        val_dataset: Optional[torch.utils.data.Dataset] = None,
        seed: Optional[int] = None,
        ddp_info: Optional[Dict] = None,
    ):
        self.net = net
        self.config = config.to_dict()
        self.noise_scheduler = build_noise_scheduler_from_config(self.config)
        self.dataset = dataset
        self.val_dataset = val_dataset
        self.device = ('cuda' if torch.cuda.is_available() else 'cpu') if device is None else device
        self.wandb_run = wandb_run
        self.seed = seed
        self.ddp_info = ddp_info or {"enabled": False, "rank": 0, "world_size": 1, "local_rank": 0}
        self.is_distributed = bool(self.ddp_info.get("enabled", False))
        self.rank = int(self.ddp_info.get("rank", 0))
        self.world_size = int(self.ddp_info.get("world_size", 1))
        self.local_rank = int(self.ddp_info.get("local_rank", 0))
        self.is_main_process = self.rank == 0

        self.net.to(self.device)
        self.first_batch_gradient_report = None
        self.first_optimizer_step_update = None

        # build optimizer
        if self.config["trainer"]["optimizer"]["name"].lower() == "adamw":
            self.optimizer = torch.optim.AdamW(
                params=[p for p in self.net.parameters() if p.requires_grad],
                lr=self.config["trainer"]["optimizer"]["learning_rate"],
                weight_decay=self.config["trainer"]["optimizer"]["weight_decay"],
            )
        else:
            raise NotImplementedError

        # build dataset
        self.train_sampler = None
        self.val_sampler = None
        if self.is_distributed:
            self.train_sampler = DistributedSampler(
                dataset,
                num_replicas=self.world_size,
                rank=self.rank,
                shuffle=True,
                drop_last=False,
            )
            self.val_sampler = None if val_dataset is None else DistributedSampler(
                val_dataset,
                num_replicas=self.world_size,
                rank=self.rank,
                shuffle=False,
                drop_last=False,
            )

        self.dataloader = build_dataloader_from_dataset_and_config(
            self.config,
            dataset,
            shuffle=not self.is_distributed,
            seed=seed,
            sampler=self.train_sampler,
        )
        self.val_dataloader = None
        if val_dataset is not None:
            self.val_dataloader = build_dataloader_from_dataset_and_config(
                self.config,
                val_dataset,
                shuffle=False,
                seed=seed,
                sampler=self.val_sampler,
            )

        # set EMA
        self.use_ema = self.config["trainer"]["use_ema"]
        self.ema = EMAModel(parameters=self.net.parameters(), power=0.75) if self.use_ema else None

        # mixed precision — enabled only on CUDA, gracefully disabled elsewhere
        self._use_amp = str(self.device).startswith('cuda')
        self.scaler = torch.amp.GradScaler('cuda', enabled=self._use_amp)
        self.loss_config = {
            "loss_variant": "baseline",
            "lambda_goal": 0.5,
            "lambda_drivable": 0.0,
            "lambda_collision": 1.0,
            "lambda_smooth": 0.05,
            "lambda_length": 0.01,
            "lambda_reconstruction": 0.0,
            "lambda_start": 0.0,
            "lambda_clearance": 0.5,
            "lambda_pass_side": 0.10,
            "pass_side_temperature": 1.0,
            "pass_side_class_weights": [1.0, 1.0, 1.0],
            "obstacle_pyramid_kernels": [3, 7, 15],
            "obstacle_channel": 0,
            "drivable_channel": 3,
            "swept_substeps": 4, "vehicle_half_length": 2.3, "vehicle_half_width": 1.0,
            "clearance_margin": 0.3, "clearance_curvature_weight": 0.5,
        }
        self.loss_config.update(self.config.get("trainer", {}).get("loss_config", {}))
        self.loss_variant = self.loss_config["loss_variant"]
        self.pass_side_enabled = self.config.get("network_config", {}).get("conditioning_variant") == "three_stream_obstacle_film_pass_side"
        self.loss_keys = [
            "diffusion_loss",
            "reconstruction_loss",
            "start_loss",
            "goal_loss",
            "drivable_loss",
            "collision_loss",
            "smoothness_loss",
            "length_loss",
            "clearance_loss",
            "swept_clearance_loss",
            "pass_side_loss",
            "pass_side_accuracy",
        ]

    def _grad_norm(self) -> float:
        total = 0.0
        for param in self.net.parameters():
            if param.grad is None:
                continue
            grad = param.grad.detach()
            total += float(torch.sum(grad * grad).cpu().item())
        return float(total ** 0.5)

    def prepare_inputs(self, batch):
        """
        - sample: target action trajectory (B, T, action_dim)
        - map: map condition (B, C, H, W)  — 1-channel or 3-channel depending on dataset
        """
        action   = batch["sample"].to(self.device, dtype=torch.float32)   # target output
        map_cond = batch["map"].to(self.device, dtype=torch.float32)       # condition: map image
        batch_size = action.shape[0]

        env_cond = batch.get("env", None)
        if env_cond is not None:
            env_cond = env_cond.to(self.device, dtype=torch.float32)

        xcloud = None
        networks = self.config.get("network_config", self.config.get("networks", {}))
        use_xcloud = bool(networks.get("use_xcloud", False))
        if use_xcloud:
            if "xcloud" in batch:
                xcloud = batch["xcloud"].to(self.device, dtype=torch.float32)
            else:
                total_points = networks.get("xcloud_encoder", {}).get("total_points", 128)
                # build xcloud from occupancy grid
                xcloud_list = []
                map_np = map_cond.detach().cpu().numpy()
                for i in range(map_np.shape[0]):
                    xcloud_np = sample_point_cloud_from_grid(map_np[i], total_points)
                    xcloud_list.append(xcloud_np)
                xcloud = torch.from_numpy(np.stack(xcloud_list, axis=0)).to(self.device, dtype=torch.float32)

        pass_side = batch.get("pass_side", None)
        if pass_side is not None:
            pass_side = pass_side.to(self.device, dtype=torch.long)
        start_world = batch.get("start_world", None)
        if start_world is not None:
            start_world = start_world.to(self.device, dtype=torch.float32)
        return map_cond, env_cond, action, batch_size, xcloud, pass_side, start_world

    def _aux_weight(self, name: str) -> float:
        if self.loss_variant == "baseline":
            return 0.0

        active_terms = {
            "goal": {"goal"},
            "reconstruction": {"reconstruction", "start", "goal"},
            "drivable": {"drivable"},
            "collision": {"collision"},
            "smooth": {"smooth", "length"},
            "full": {"reconstruction", "start", "goal", "drivable", "collision", "smooth", "length"},
            "r5_recovery": {
                "reconstruction",
                "start",
                "goal",
                "drivable",
                "collision",
                "smooth",
                "length",
            },
            "obstacle_clearance_aux": {"clearance"},
            "obstacle_swept_clearance_aux": {"swept_clearance"},
        }.get(self.loss_variant, set())
        if name == "pass_side" and getattr(self, "pass_side_enabled", False) and self.loss_variant == "obstacle_clearance_aux":
            return float(self.loss_config.get("lambda_pass_side", 0.0))
        if name not in active_terms:
            return 0.0

        # Both pointwise and swept obstacle objectives share the documented
        # --lambda-clearance control.  The component names intentionally stay
        # distinct for logging, but must not imply a separate zero default.
        if name == "swept_clearance":
            return float(self.loss_config.get("lambda_clearance", 0.0))
        if name == "pass_side":
            return float(self.loss_config.get("lambda_pass_side", 0.0))
        return float(self.loss_config.get(f"lambda_{name}", 0.0))

    def _reconstruct_x0(self, noisy_actions, predicted_noise, timesteps):
        alphas_cumprod = self.noise_scheduler.alphas_cumprod.to(
            device=noisy_actions.device,
            dtype=torch.float32,
        )
        alpha_bar = alphas_cumprod[timesteps].clamp(min=1e-8)
        sqrt_alpha_bar = alpha_bar.sqrt()
        sqrt_one_minus = (1.0 - alpha_bar).clamp(min=0.0).sqrt()
        while sqrt_alpha_bar.dim() < noisy_actions.dim():
            sqrt_alpha_bar = sqrt_alpha_bar.unsqueeze(-1)
            sqrt_one_minus = sqrt_one_minus.unsqueeze(-1)

        x0_pred = (
            noisy_actions.float() - sqrt_one_minus * predicted_noise.float()
        ) / sqrt_alpha_bar
        if self.noise_scheduler.config.clip_sample:
            x0_pred = x0_pred.clamp(-1.0, 1.0)
        return torch.nan_to_num(x0_pred, nan=0.0, posinf=1.0, neginf=-1.0)

    def _denormalize_actions(self, actions):
        stats = self.config["normalizer"]
        data_min = torch.as_tensor(stats["min"], device=actions.device, dtype=actions.dtype)
        data_max = torch.as_tensor(stats["max"], device=actions.device, dtype=actions.dtype)
        return (actions + 1.0) * 0.5 * (data_max - data_min) + data_min

    def _clamp_world_path(self, path):
        """Clamp a denormalized trajectory in the model coordinate frame."""
        stats = self.config["normalizer"]
        data_min = torch.as_tensor(stats["min"], device=path.device, dtype=path.dtype)
        data_max = torch.as_tensor(stats["max"], device=path.device, dtype=path.dtype)
        path = torch.nan_to_num(
            path,
            nan=0.0,
            posinf=float(max(stats["max"])),
            neginf=float(min(stats["min"])),
        )
        return torch.max(torch.min(path, data_max), data_min)

    def _trajectory_representation(self) -> str:
        representation = (
            self.config.get("trainer", {})
            .get("trajectory_representation", "absolute")
        )
        if representation not in {"absolute", "relative_start"}:
            raise ValueError(
                f"unsupported trajectory representation={representation}"
            )
        return representation

    def _model_path_to_world(self, model_path, start_world=None):
        """Convert a metric trajectory from the model frame to world XY."""
        if self._trajectory_representation() == "absolute":
            return model_path
        if start_world is None:
            raise ValueError(
                "relative_start trajectories require start_world for spatial losses"
            )
        if start_world.ndim != 2 or start_world.shape[-1] != model_path.shape[-1]:
            raise ValueError(
                "start_world must have shape (batch, trajectory_dimension)"
            )
        if start_world.shape[0] != model_path.shape[0]:
            raise ValueError("start_world batch dimension does not match trajectory")
        return model_path + start_world[:, None, :].to(
            device=model_path.device,
            dtype=model_path.dtype,
        )

    def _raster_world_bounds(self, reference):
        """Return the absolute XY bounds represented by the condition raster."""
        trainer_config = self.config.get("trainer", {})
        stats = trainer_config.get("raster_world_bounds")
        if stats is None:
            # Backward compatibility is safe only when model and world frames
            # coincide.  A relative model must never reuse its normalizer for
            # world-aligned raster sampling.
            if self._trajectory_representation() == "relative_start":
                raise ValueError(
                    "relative_start spatial losses require trainer.raster_world_bounds"
                )
            stats = self.config["normalizer"]
        lo = torch.as_tensor(
            stats["min"], device=reference.device, dtype=reference.dtype
        )
        hi = torch.as_tensor(
            stats["max"], device=reference.device, dtype=reference.dtype
        )
        if lo.shape != hi.shape or lo.numel() != reference.shape[-1]:
            raise ValueError(
                "raster_world_bounds must match the trajectory coordinate dimension"
            )
        if torch.any(hi <= lo):
            raise ValueError("raster_world_bounds must have max > min per axis")
        return lo, hi

    def _collision_loss(self, world_path, map_cond):
        if map_cond is None:
            return world_path.new_tensor(0.0)

        obstacle_channel = int(self.loss_config.get("obstacle_channel", 0))
        if obstacle_channel < 0 or obstacle_channel >= map_cond.shape[1]:
            raise ValueError(
                f"obstacle_channel={obstacle_channel} is invalid for map with "
                f"{map_cond.shape[1]} channels."
            )

        data_min, data_max = self._raster_world_bounds(world_path)
        span = (data_max - data_min).clamp(min=1e-6)

        grid = 2.0 * (world_path - data_min) / span - 1.0
        grid = grid.clamp(-1.0, 1.0).unsqueeze(2)

        occ = map_cond[:, obstacle_channel:obstacle_channel + 1].float().clamp(0.0, 1.0)
        samples = F.grid_sample(
            occ,
            grid.float(),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        samples = samples.squeeze(1).squeeze(-1)
        return torch.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=0.0).mean()

    def _drivable_loss(self, world_path, map_cond):
        if map_cond is None:
            return world_path.new_tensor(0.0)

        drivable_channel = int(self.loss_config.get("drivable_channel", 3))
        if drivable_channel < 0 or drivable_channel >= map_cond.shape[1]:
            raise ValueError(
                f"drivable_channel={drivable_channel} is invalid for map with "
                f"{map_cond.shape[1]} channels."
            )

        data_min, data_max = self._raster_world_bounds(world_path)
        span = (data_max - data_min).clamp(min=1e-6)

        grid = 2.0 * (world_path - data_min) / span - 1.0
        grid = grid.clamp(-1.0, 1.0).unsqueeze(2)

        drivable = map_cond[:, drivable_channel:drivable_channel + 1].float().clamp(0.0, 1.0)
        samples = F.grid_sample(
            drivable,
            grid.float(),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        samples = samples.squeeze(1).squeeze(-1)
        support = torch.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)
        return (1.0 - support).mean()

    def _clearance_loss(self, world_path, map_cond):
        """Differentiable multiscale obstacle proximity penalty sampled at path points."""
        if map_cond is None:
            return world_path.new_tensor(0.0)
        occ = map_cond[:, 0:1].float().clamp(0.0, 1.0)
        kernels = [int(v) for v in self.loss_config.get("obstacle_pyramid_kernels", [3, 7, 15])]
        levels = [occ] + [F.max_pool2d(occ, k, stride=1, padding=k // 2) for k in kernels]
        # raw collision receives the largest weight; expanded fields taper with distance.
        weights = [1.0, 0.35, 0.15, 0.05][:len(levels)]
        field = sum(weight * level for weight, level in zip(weights, levels))
        lo, hi = self._raster_world_bounds(world_path)
        grid = (2.0 * (world_path - lo) / (hi - lo).clamp(min=1e-6) - 1.0).clamp(-1.0, 1.0).unsqueeze(2)
        values = F.grid_sample(field, grid.float(), mode="bilinear", padding_mode="border", align_corners=True).squeeze(1).squeeze(-1)
        # The field is identically zero for obstacle-free batches.  Keep an
        # explicit zero-valued path to trajectory coordinates so DDP sees the
        # same autograd connectivity irrespective of obstacle content.
        return torch.nan_to_num(values).mean() + world_path.sum() * 0.0

    def _swept_clearance_loss(self, world_path, map_cond, start_world=None, coordinate_frame=None):
        """Multiscale obstacle risk over interpolated rectangular ego footprints."""
        # Direct helper callers must state relative_start explicitly; training
        # passes the frame explicitly from the configured representation.
        coordinate_frame = coordinate_frame or self.loss_config.get("coordinate_frame", "absolute_world")
        if coordinate_frame not in {"absolute_world", "relative_start"}:
            raise ValueError(f"unsupported swept-clearance coordinate_frame={coordinate_frame}")
        if coordinate_frame == "relative_start":
            if start_world is None:
                raise ValueError("relative_start swept clearance requires start_world")
            world_path = world_path + start_world[:, None, :]
        if map_cond is None: return world_path.sum() * 0.0
        occ = map_cond[:, 0:1].float().clamp(0, 1)
        kernels = [int(v) for v in self.loss_config.get("obstacle_pyramid_kernels", [3, 7, 15])]
        field = sum(w * x for w, x in zip([1., .35, .15, .05], [occ] + [F.max_pool2d(occ, k, 1, k//2) for k in kernels]))
        sub = max(0, int(self.loss_config.get("swept_substeps", 4)))
        if world_path.shape[1] < 2: swept = world_path
        else:
            alpha = torch.arange(sub + 1, device=world_path.device, dtype=world_path.dtype) / float(sub + 1)
            segments = world_path[:, :-1, None] * (1-alpha)[None,None,:,None] + world_path[:, 1:, None] * alpha[None,None,:,None]
            swept = torch.cat([segments.reshape(world_path.shape[0], -1, 2), world_path[:, -1:]], dim=1)
        delta = torch.cat([swept[:, 1:] - swept[:, :-1], swept[:, -1:] - swept[:, -2:-1]], dim=1) if swept.shape[1] > 1 else torch.zeros_like(swept)
        heading = delta / torch.linalg.norm(delta, dim=-1, keepdim=True).clamp(min=1e-5)
        normal = torch.stack([-heading[..., 1], heading[..., 0]], dim=-1)
        margin = float(self.loss_config.get("clearance_margin", 0.0))
        if margin < 0.0:
            raise ValueError("clearance_margin must be non-negative")
        hl = float(self.loss_config.get("vehicle_half_length", 2.3)) + margin
        hw = float(self.loss_config.get("vehicle_half_width", 1.0)) + margin
        offsets = torch.tensor([[0.,0.],[hl,hw],[hl,-hw],[-hl,hw],[-hl,-hw]], device=swept.device, dtype=swept.dtype)
        footprint = swept[:,:,None,:] + offsets[None,None,:,0,None]*heading[:,:,None,:] + offsets[None,None,:,1,None]*normal[:,:,None,:]
        lo, hi = self._raster_world_bounds(swept)
        grid=(2*(footprint-lo)/(hi-lo).clamp(min=1e-6)-1).clamp(-1,1).reshape(swept.shape[0],-1,1,2)
        risks=F.grid_sample(field,grid.float(),mode="bilinear",padding_mode="border",align_corners=True).reshape(swept.shape[0],-1,5)
        # Curvature-localization is bounded and per swept segment.
        if swept.shape[1] > 2:
            turn=torch.linalg.norm(heading[:,1:]-heading[:,:-1],dim=-1); curvature=torch.cat([turn[:,:1],turn],dim=1).clamp(0,2)
        else: curvature=torch.zeros(swept.shape[:2],device=swept.device,dtype=swept.dtype)
        weight=1+float(self.loss_config.get("clearance_curvature_weight",.5))*curvature.clamp(0,1)
        return (risks.mean(dim=-1)*weight).mean() + world_path.sum()*0.0

    def _aux_timestep_scale(self, timesteps, dtype):
        """Return signal-strength weights for auxiliary trajectory losses."""
        alphas_cumprod = self.noise_scheduler.alphas_cumprod.to(
            device=timesteps.device,
            dtype=dtype,
        )
        return alphas_cumprod[timesteps].clamp(
            min=0.0,
            max=1.0,
        ).detach()

    def _compute_loss(self, action, noisy_actions, noise, timesteps, noise_pred, map_cond, env_cond, pass_side_target=None, pass_side_logits=None, start_world=None):
        diffusion_loss = F.mse_loss(noise_pred.float(), noise.float())
        zero = diffusion_loss.new_tensor(0.0)
        components = {
            "diffusion_loss": diffusion_loss,
            "reconstruction_loss": zero,
            "start_loss": zero,
            "goal_loss": zero,
            "drivable_loss": zero,
            "collision_loss": zero,
            "smoothness_loss": zero,
            "length_loss": zero,
            "clearance_loss": zero,
            "swept_clearance_loss": zero,
            "pass_side_loss": zero,
            "pass_side_accuracy": zero,
        }

        if self.loss_variant == "baseline":
            return diffusion_loss, components

        x0_pred = self._reconstruct_x0(noisy_actions, noise_pred, timesteps)
        model_path = self._clamp_world_path(self._denormalize_actions(x0_pred))

        target_model_path = self._denormalize_actions(action.float())
        representation = self._trajectory_representation()
        world_path = self._model_path_to_world(model_path, start_world)

        if representation == "relative_start":
            # Both the prediction and target trajectory are expressed relative
            # to the ego start, so endpoint supervision must use the same frame.
            goal = target_model_path[:, -1]
        elif env_cond is not None:
            goal = env_cond[:, action.shape[-1]:].to(
                model_path.device,
                dtype=model_path.dtype,
            )
            if goal.shape[-1] != model_path.shape[-1]:
                goal = goal[:, -model_path.shape[-1]:]
        else:
            goal = target_model_path[:, -1]

        aux_scale = self._aux_timestep_scale(
            timesteps,
            model_path.dtype,
        )

        per_sample_reconstruction = F.smooth_l1_loss(
            model_path,
            target_model_path,
            reduction="none",
        ).mean(dim=(1, 2))

        per_sample_start = F.smooth_l1_loss(
            model_path[:, 0],
            target_model_path[:, 0],
            reduction="none",
        ).mean(dim=1)

        per_sample_goal = F.smooth_l1_loss(
            model_path[:, -1],
            goal,
            reduction="none",
        ).mean(dim=1)

        components["reconstruction_loss"] = (
            per_sample_reconstruction * aux_scale
        ).mean()

        components["start_loss"] = (
            per_sample_start * aux_scale
        ).mean()

        components["goal_loss"] = (
            per_sample_goal * aux_scale
        ).mean()
        components["drivable_loss"] = self._drivable_loss(world_path, map_cond)
        components["collision_loss"] = self._collision_loss(world_path, map_cond)
        components["clearance_loss"] = self._clearance_loss(world_path, map_cond)
        components["swept_clearance_loss"] = self._swept_clearance_loss(
            world_path,
            map_cond,
            coordinate_frame="absolute_world",
        )
        if getattr(self, "pass_side_enabled", False):
            if pass_side_target is None or pass_side_logits is None:
                raise ValueError("pass-side training requires labels and side logits")
            weights = torch.as_tensor(self.loss_config.get("pass_side_class_weights", [1.0, 1.0, 1.0]), device=pass_side_logits.device, dtype=pass_side_logits.dtype)
            temperature = max(float(self.loss_config.get("pass_side_temperature", 1.0)), 1e-6)
            components["pass_side_loss"] = F.cross_entropy(pass_side_logits / temperature, pass_side_target.long(), weight=weights)
            components["pass_side_accuracy"] = (pass_side_logits.argmax(dim=-1) == pass_side_target.long()).float().mean()

        if model_path.shape[1] >= 3:
            accel = model_path[:, 2:] - 2.0 * model_path[:, 1:-1] + model_path[:, :-2]
            components["smoothness_loss"] = torch.linalg.norm(accel, dim=-1).mean()

        segment_lengths = torch.linalg.norm(model_path[:, 1:] - model_path[:, :-1], dim=-1)
        components["length_loss"] = segment_lengths.sum(dim=1).mean()

        total_loss = diffusion_loss
        total_loss = total_loss + self._aux_weight("reconstruction") * components["reconstruction_loss"]
        total_loss = total_loss + self._aux_weight("start") * components["start_loss"]
        total_loss = total_loss + self._aux_weight("goal") * components["goal_loss"]
        total_loss = total_loss + self._aux_weight("drivable") * components["drivable_loss"]
        total_loss = total_loss + self._aux_weight("collision") * components["collision_loss"]
        total_loss = total_loss + self._aux_weight("smooth") * components["smoothness_loss"]
        total_loss = total_loss + self._aux_weight("length") * components["length_loss"]
        total_loss = total_loss + self._aux_weight("clearance") * components["clearance_loss"]
        total_loss = total_loss + self._aux_weight("swept_clearance") * components["swept_clearance_loss"]
        total_loss = total_loss + self._aux_weight("pass_side") * components["pass_side_loss"]
        total_loss = torch.nan_to_num(total_loss, nan=0.0, posinf=1e6, neginf=0.0)
        return total_loss, components

    def _detach_loss_components(self, components):
        return {
            key: float(torch.nan_to_num(components[key].detach()).cpu().item())
            for key in self.loss_keys
        }

    def optimization_step(self, action, map_cond, env_cond, batch_size, xcloud=None, pass_side_target=None, start_world=None):
        # sample noise to add to actions
        noise = torch.randn(action.shape, device=self.device)

        # sample a diffusion iteration for each data point
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, (batch_size,), device=self.device
        ).long()

        # add noise to the clean images according to the noise magnitude at each diffusion iteration
        # (this is the forward diffusion process)
        noisy_actions = self.noise_scheduler.add_noise(action, noise, timesteps)

        # forward pass under mixed precision
        with torch.amp.autocast('cuda', enabled=self._use_amp):
            output = self.net(noisy_actions, timesteps, map_cond, env_cond, xcloud, return_side_logits=True) if self.pass_side_enabled else self.net(noisy_actions, timesteps, map_cond, env_cond, xcloud)
            noise_pred, pass_side_logits = output if self.pass_side_enabled else (output, None)
        loss, components = self._compute_loss(
            action, noisy_actions, noise, timesteps, noise_pred, map_cond, env_cond, pass_side_target, pass_side_logits, start_world
        )

        # optimize with gradient scaler (no-op when AMP disabled)
        self.scaler.scale(loss).backward()
        if self.first_batch_gradient_report is None:
            stats = {}
            for n,p in self.net.named_parameters(recurse=True):
                if p.requires_grad:
                    g=p.grad
                    stats.setdefault('all', {'tensor_count':0,'finite_gradient_tensor_count':0,'nonzero_gradient_tensor_count':0,'gradient_norm_sq':0.0,'max_abs_gradient':0.0})
                    s=stats['all']; s['tensor_count']+=1
                    if g is not None and torch.isfinite(g).all(): s['finite_gradient_tensor_count']+=1
                    if g is not None and torch.isfinite(g).all() and torch.count_nonzero(g)>0: s['nonzero_gradient_tensor_count']+=1
                    if g is not None: s['gradient_norm_sq']+=float(g.detach().float().pow(2).sum()); s['max_abs_gradient']=max(s['max_abs_gradient'],float(g.detach().abs().max()))
            stats['all']['aggregate_gradient_norm']=stats['all'].pop('gradient_norm_sq')**0.5
            self.first_batch_gradient_report=stats
        if self._use_amp:
            self.scaler.unscale_(self.optimizer)

        # Prevent auxiliary trajectory losses from producing unstable updates.
        pre_clip_norm = torch.nn.utils.clip_grad_norm_(
            self.net.parameters(),
            max_norm=10.0,
            error_if_nonfinite=False,
        )

        finite_grad = bool(
            torch.isfinite(pre_clip_norm.detach()).item()
        )

        if finite_grad:
            grad_norm = self._grad_norm()

            scale_before = (
                self.scaler.get_scale()
                if self._use_amp
                else None
            )

            # Capture parameters only until the first *actual* update. The
            # first warm-up step can have lr=0, and AMP can also skip a step;
            # neither should be recorded as the first optimizer update.
            before = None
            if self.first_optimizer_step_update is None:
                before = {
                    id(parameter): parameter.detach().clone()
                    for group in self.optimizer.param_groups
                    for parameter in group["params"]
                }

            self.scaler.step(self.optimizer)

            if before is not None:
                updates = [
                    (parameter.detach() - before[id(parameter)]).abs()
                    for group in self.optimizer.param_groups
                    for parameter in group["params"]
                ]
                report = {
                    "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
                    "updated_tensor_count": sum(
                        int(torch.count_nonzero(update) > 0)
                        for update in updates
                    ),
                    "maximum_absolute_update": max(
                        (float(update.max()) for update in updates),
                        default=0.0,
                    ),
                    "total_update_norm": float(
                        torch.sqrt(sum(update.pow(2).sum() for update in updates))
                    ),
                }
                if report["updated_tensor_count"] > 0:
                    self.first_optimizer_step_update = report

            self.scaler.update()

            step_was_skipped = (
                self._use_amp
                and self.scaler.get_scale() < scale_before
            )

            if not step_was_skipped:
                self.lr_scheduler.step()
        else:
            # Discard this update rather than propagating NaN/Inf gradients.
            grad_norm = float("nan")
            step_was_skipped = True
            self.scaler.update()

        self.last_optimizer_step_skipped = bool(step_was_skipped)
        self.last_amp_scale = float(self.scaler.get_scale())

        self.optimizer.zero_grad(set_to_none=True)

        # update Exponential Moving Average of the model weights
        if self.use_ema:
            self.ema.step(self.net.parameters())

        return loss, self._detach_loss_components(components), grad_norm

    def validation_step(self, action, map_cond, env_cond, batch_size, xcloud=None, pass_side_target=None, start_world=None):
        noise = torch.randn(action.shape, device=self.device)
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, (batch_size,), device=self.device
        ).long()
        noisy_actions = self.noise_scheduler.add_noise(action, noise, timesteps)

        with torch.amp.autocast('cuda', enabled=self._use_amp):
            output = self.net(noisy_actions, timesteps, map_cond, env_cond, xcloud, return_side_logits=True) if self.pass_side_enabled else self.net(noisy_actions, timesteps, map_cond, env_cond, xcloud)
            noise_pred, pass_side_logits = output if self.pass_side_enabled else (output, None)
        loss, components = self._compute_loss(
            action, noisy_actions, noise, timesteps, noise_pred, map_cond, env_cond, pass_side_target, pass_side_logits, start_world
        )

        return loss, self._detach_loss_components(components)

    def validate(self):
        if self.val_dataloader is None:
            return None

        was_training = self.net.training
        self.net.eval()
        total_count = 0.0
        loss_sum = 0.0
        component_sums = {key: 0.0 for key in self.loss_keys}
        with torch.no_grad():
            for nbatch in self.val_dataloader:
                map_cond, env_cond, action, B, xcloud, pass_side_target, start_world = self.prepare_inputs(nbatch)
                loss, components = self.validation_step(action, map_cond, env_cond, B, xcloud, pass_side_target, start_world)
                batch_size = int(action.shape[0])
                total_count += batch_size
                loss_sum += float(loss.item()) * batch_size
                for key in self.loss_keys:
                    component_sums[key] += float(components[key]) * batch_size
        if was_training:
            self.net.train()

        if total_count == 0:
            return None
        loss_sum, total_count, component_sums = self._reduce_validation_statistics(loss_sum, total_count, component_sums)
        denom = max(total_count, 1.0)
        reported_loss = float(loss_sum / denom)
        if getattr(self, "pass_side_enabled", False):
            reported_loss = float(
                component_sums["diffusion_loss"] / denom
                + self._aux_weight("clearance") * component_sums["clearance_loss"] / denom
                + self._aux_weight("pass_side") * component_sums["pass_side_loss"] / denom
            )
        return {
            "loss": reported_loss,
            **{key: float(component_sums[key] / denom) for key in self.loss_keys},
            "count": float(total_count),
        }

    def _reduce_validation_statistics(self, loss_sum, total_count, component_sums):
        if self.is_distributed and dist.is_available() and dist.is_initialized():
            device = torch.device(self.device)
            reduction = torch.tensor(
                [loss_sum, total_count, *[component_sums[key] for key in self.loss_keys]],
                device=device,
                dtype=torch.float64,
            )
            dist.all_reduce(reduction, op=dist.ReduceOp.SUM)
            loss_sum = float(reduction[0].item())
            total_count = float(reduction[1].item())
            for offset, key in enumerate(self.loss_keys, start=2):
                component_sums[key] = float(reduction[offset].item())
        return loss_sum, total_count, component_sums

    def train(self, num_epochs: int, save_ckpt_epoch: int = None,
              eval_fn=None, eval_every: int = 100, training_log_path=None,
              best_ckpt_path=None, early_stop_patience: Optional[int] = None,
              log_path=None, best_save_path=None, checkpoint_dir: Optional[str] = None):
        if log_path is not None:
            training_log_path = log_path
        if best_save_path is not None:
            best_ckpt_path = best_save_path

        if save_ckpt_epoch is None:
            save_ckpt_epoch = num_epochs

        # set learning rate scheduler
        self.lr_scheduler = get_scheduler(
            name=self.config["trainer"]["lr_scheduler"]["name"],
            optimizer=self.optimizer,
            num_warmup_steps=self.config["trainer"]["lr_scheduler"]["num_warmup_steps"],
            num_training_steps=len(self.dataloader) * num_epochs,
        )

        log_file = None
        log_writer = None
        if training_log_path is not None and self.is_main_process:
            training_log_path = Path(training_log_path)
            training_log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = training_log_path.open("w", newline="")
            log_writer = csv.DictWriter(
                log_file,
                fieldnames=[
                    "epoch",
                    "train_loss",
                    "val_loss",
                    "lr",
                    "train_diffusion_loss",
                    "train_reconstruction_loss",
                    "train_start_loss",
                    "train_goal_loss",
                    "train_drivable_loss",
                    "train_collision_loss",
                    "train_smoothness_loss",
                    "train_length_loss",
                    "train_clearance_loss",
                    "train_swept_clearance_loss",
                    "train_pass_side_loss",
                    "train_pass_side_accuracy",
                    "val_diffusion_loss",
                    "val_reconstruction_loss",
                    "val_start_loss",
                    "val_goal_loss",
                    "val_drivable_loss",
                    "val_collision_loss",
                    "val_smoothness_loss",
                    "val_length_loss",
                    "val_clearance_loss",
                    "val_swept_clearance_loss",
                    "val_pass_side_loss",
                    "val_pass_side_accuracy",
                    "train_grad_norm",
                    "train_optimizer_steps",
                    "train_skipped_gradient_steps",
                    "train_amp_scale",
                    "elapsed_time",
                ],
            )
            log_writer.writeheader()

        # training loop
        trn_loss = []
        val_losses = []
        best_val_loss = float("inf")
        epochs_without_improvement = 0
        start_time = time.perf_counter()
        try:
            epoch_iter = tqdm(range(num_epochs), desc="Epoch") if self.is_main_process else range(num_epochs)
            for epoch_idx in epoch_iter:
                if self.is_distributed and self.train_sampler is not None:
                    self.train_sampler.set_epoch(epoch_idx)

                epoch_loss = []
                epoch_components = {key: [] for key in self.loss_keys}
                epoch_grad_norms = []
                epoch_optimizer_steps = 0
                epoch_skipped_gradient_steps = 0

                batch_iter = tqdm(self.dataloader, desc="Batch", leave=False) if self.is_main_process else self.dataloader
                for batch_idx, nbatch in enumerate(batch_iter):
                    map_cond, env_cond, action, B, xcloud, pass_side_target, start_world = self.prepare_inputs(nbatch)
                    loss, components, grad_norm = self.optimization_step(
                        action, map_cond, env_cond, B, xcloud, pass_side_target, start_world
                    )

                    loss_cpu = float(loss.item())
                    epoch_loss.append(loss_cpu)
                    for key in self.loss_keys:
                        epoch_components[key].append(float(components[key]))
                    grad_norm = float(grad_norm)
                    if math.isfinite(grad_norm):
                        epoch_grad_norms.append(grad_norm)
                    if getattr(self, "last_optimizer_step_skipped", False):
                        epoch_skipped_gradient_steps += 1
                    else:
                        epoch_optimizer_steps += 1
                    if self.is_main_process:
                        batch_iter.set_postfix(loss=loss_cpu)
                    if self.wandb_run is not None and self.is_main_process:
                        lr = self.optimizer.param_groups[0]["lr"]
                        global_step = epoch_idx * len(self.dataloader) + batch_idx
                        log_payload = {"train/loss": loss_cpu, "train/lr": lr, "train/grad_norm": grad_norm}
                        log_payload.update({f"train/{key}": components[key] for key in self.loss_keys})
                        self.wandb_run.log(log_payload, step=global_step)

                epoch_mean = float(np.mean(epoch_loss)) if epoch_loss else 0.0
                component_means = {
                    key: float(np.mean(values)) if values else 0.0
                    for key, values in epoch_components.items()
                }
                if getattr(self, "pass_side_enabled", False):
                    epoch_mean = float(
                        component_means["diffusion_loss"]
                        + self._aux_weight("clearance") * component_means["clearance_loss"]
                        + self._aux_weight("pass_side") * component_means["pass_side_loss"]
                    )
                grad_norm_mean = (
                    float(np.mean(epoch_grad_norms))
                    if epoch_grad_norms
                    else float("nan")
                )
                val_metrics = self.validate()
                val_loss = None if val_metrics is None else val_metrics["loss"]
                if self.is_main_process:
                    postfix = {"train_loss": epoch_mean}
                    if val_loss is not None:
                        postfix["val_loss"] = val_loss
                    epoch_iter.set_postfix(**postfix)
                trn_loss.append(epoch_mean)
                val_losses.append(val_loss)
                if log_writer is not None:
                    lr = self.optimizer.param_groups[0]["lr"]
                    log_writer.writerow(
                        {
                            "epoch": epoch_idx + 1,
                            "train_loss": epoch_mean,
                            "val_loss": "" if val_loss is None else val_loss,
                            "lr": lr,
                            "train_diffusion_loss": component_means["diffusion_loss"],
                            "train_reconstruction_loss": component_means["reconstruction_loss"],
                            "train_start_loss": component_means["start_loss"],
                            "train_goal_loss": component_means["goal_loss"],
                            "train_drivable_loss": component_means["drivable_loss"],
                            "train_collision_loss": component_means["collision_loss"],
                            "train_smoothness_loss": component_means["smoothness_loss"],
                            "train_length_loss": component_means["length_loss"],
                            "train_clearance_loss": component_means["clearance_loss"],
                            "train_swept_clearance_loss": component_means["swept_clearance_loss"],
                            "train_pass_side_loss": component_means["pass_side_loss"],
                            "train_pass_side_accuracy": component_means["pass_side_accuracy"],
                            "val_diffusion_loss": "" if val_metrics is None else val_metrics["diffusion_loss"],
                            "val_reconstruction_loss": "" if val_metrics is None else val_metrics["reconstruction_loss"],
                            "val_start_loss": "" if val_metrics is None else val_metrics["start_loss"],
                            "val_goal_loss": "" if val_metrics is None else val_metrics["goal_loss"],
                            "val_drivable_loss": "" if val_metrics is None else val_metrics["drivable_loss"],
                            "val_collision_loss": "" if val_metrics is None else val_metrics["collision_loss"],
                            "val_smoothness_loss": "" if val_metrics is None else val_metrics["smoothness_loss"],
                            "val_length_loss": "" if val_metrics is None else val_metrics["length_loss"],
                            "val_clearance_loss": "" if val_metrics is None else val_metrics["clearance_loss"],
                            "val_swept_clearance_loss": "" if val_metrics is None else val_metrics["swept_clearance_loss"],
                            "val_pass_side_loss": "" if val_metrics is None else val_metrics["pass_side_loss"],
                            "val_pass_side_accuracy": "" if val_metrics is None else val_metrics["pass_side_accuracy"],
                            "train_grad_norm": grad_norm_mean,
                            "train_optimizer_steps": epoch_optimizer_steps,
                            "train_skipped_gradient_steps": epoch_skipped_gradient_steps,
                            "train_amp_scale": float(self.scaler.get_scale()),
                            "elapsed_time": time.perf_counter() - start_time,
                        }
                    )
                    log_file.flush()
                if self.wandb_run is not None and self.is_main_process:
                    log_dict = {"train/epoch_loss": trn_loss[-1]}
                    log_dict.update({f"train/epoch_{key}": value for key, value in component_means.items()})
                    log_dict["train/epoch_grad_norm"] = grad_norm_mean
                    if val_loss is not None:
                        log_dict["val/loss"] = val_loss
                    self.wandb_run.log(log_dict, step=(epoch_idx + 1) * len(self.dataloader))

                if val_loss is not None and val_loss < best_val_loss:
                    best_val_loss = val_loss
                    epochs_without_improvement = 0
                    if best_ckpt_path is not None and self.is_main_process:
                        self.save_checkpoint(path=str(best_ckpt_path))
                elif val_loss is not None:
                    epochs_without_improvement += 1

                if (epoch_idx + 1) % save_ckpt_epoch == 0 and self.is_main_process:
                    ckpt_dir = Path("ckpt") if checkpoint_dir is None else Path(checkpoint_dir)
                    self.save_checkpoint(path=str(ckpt_dir / f"ckpt_ep{epoch_idx + 1}.ckpt"))

                if eval_fn is not None and (epoch_idx + 1) % eval_every == 0 and self.is_main_process:
                    self.net.eval()
                    with torch.no_grad():
                        eval_fn(self.net, epoch_idx + 1)
                    self.net.train()

                if (
                    val_loss is not None
                    and early_stop_patience is not None
                    and early_stop_patience > 0
                    and epochs_without_improvement >= early_stop_patience
                ):
                    if self.is_main_process:
                        print(
                            f"Early stopping at epoch {epoch_idx + 1}: "
                            f"validation loss did not improve for {early_stop_patience} epochs."
                        )
                    break

                if self.is_distributed and dist.is_available() and dist.is_initialized():
                    if str(self.device).startswith("cuda"):
                        dist.barrier(device_ids=[self.local_rank])
                    else:
                        dist.barrier()
        finally:
            if log_file is not None:
                log_file.close()

        self.train_losses = trn_loss
        self.val_losses = val_losses
        return trn_loss

    def save_checkpoint(self, path: str):
        if not self.is_main_process:
            return
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        save_model = self.net.module if hasattr(self.net, "module") else self.net
        if self.config["trainer"]["use_ema"]:
            self.ema.store(save_model.parameters())
            self.ema.copy_to(save_model.parameters())
        try:
            metadata = {}
            if hasattr(save_model, "checkpoint_metadata"):
                metadata = save_model.checkpoint_metadata()
            metadata.update(
                {
                    "trainer_config": self.config.get("trainer", {}),
                    "normalizer": self.config.get("normalizer", {}),
                    "network_config": self.config.get("network_config", self.config.get("networks", {})),
                    "horizon": self.config.get("horizon"),
                    "action_dim": self.config.get("action_dim"),
                    "is_CNN": self.config.get("is_CNN", self.config.get("is_cnn", False)),
                    "representation": self.config.get("trainer", {}).get("trajectory_representation"),
                    "ddp_enabled": bool(self.ddp_info.get("enabled", False)),
                    "rank": int(self.ddp_info.get("rank", 0)),
                    "local_rank": int(self.ddp_info.get("local_rank", 0)),
                    "world_size": int(self.ddp_info.get("world_size", 1)),
                    "per_gpu_batch_size": int(self.config.get("trainer", {}).get("per_gpu_batch_size", self.config.get("trainer", {}).get("batch_size", 0))),
                    "effective_global_batch_size": int(self.config.get("trainer", {}).get("effective_global_batch_size", self.config.get("trainer", {}).get("batch_size", 0))),
                }
            )
            torch.save(
                {
                    "state_dict": save_model.state_dict(),
                    "metadata": metadata,
                },
                path,
            )
        finally:
            if self.config["trainer"]["use_ema"]:
                self.ema.restore(save_model.parameters())
