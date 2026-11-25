from copy import deepcopy
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.channel_ablation import (
    disabled_map_channel_names,
    mask_disabled_map_channels,
    validate_disabled_map_channels,
)
from core.networks.helpers import Downsample1d, Upsample1d, Conv1dBlock
from core.networks.helpers import SinusoidalPosEmb

from core.networks.vit import ViT
from core.networks.MLP import MLP
from core.networks.CNN import CNN, SharedTrunkMultiHeadCNN
from core.networks.pointnet import PointCloudEncoder



class ConditionalResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, cond_dim, kernel_size=3, n_groups=8, pass_side_dim=0):
        super().__init__()

        self.blocks = nn.ModuleList(
            [
                Conv1dBlock(in_channels, out_channels, kernel_size, n_groups=n_groups),
                Conv1dBlock(out_channels, out_channels, kernel_size, n_groups=n_groups),
            ]
        )

        # FiLM modulation https://arxiv.org/abs/1709.07871
        # predicts per-channel scale and bias
        cond_channels = out_channels * 2
        self.out_channels = out_channels
        self.cond_encoder = nn.Sequential(
            nn.Linear(cond_dim, cond_dim), nn.Mish(), nn.Linear(cond_dim, cond_channels), nn.Unflatten(-1, (-1, 1))
        )
        self.pass_side_encoder = None
        self.pass_side_scale = 1.0
        if int(pass_side_dim) > 0:
            self.pass_side_encoder = nn.Sequential(
                nn.Linear(int(pass_side_dim), int(pass_side_dim)),
                nn.Mish(),
                nn.Linear(int(pass_side_dim), cond_channels),
                nn.Unflatten(-1, (-1, 1)),
            )
            nn.init.zeros_(self.pass_side_encoder[2].weight)
            nn.init.zeros_(self.pass_side_encoder[2].bias)

        # make sure dimensions compatible
        self.residual_conv = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, cond, pass_side=None):
        """
        x : [ batch_size x in_channels x horizon ]
        cond : [ batch_size x cond_dim]

        returns:
        out : [ batch_size x out_channels x horizon ]
        """
        out = self.blocks[0](x)
        embed = self.cond_encoder(cond)
        if self.pass_side_encoder is not None and pass_side is not None:
            embed = embed + float(self.pass_side_scale) * self.pass_side_encoder(pass_side)

        embed = embed.reshape(embed.shape[0], 2, self.out_channels, 1)
        scale = embed[:, 0, ...]
        bias = embed[:, 1, ...]
        out = scale * out + bias

        out = self.blocks[1](out)
        out = out + self.residual_conv(x)
        return out


class ConditionalUnet1D(nn.Module):
    def __init__(
        self,
        input_dim,
        global_cond_dim,
        diffusion_step_embed_dim=256,
        down_dims=[256, 512, 1024],
        kernel_size=5,
        n_groups=8,
        network_config={},
        is_cnn=False,
        conditioning_variant: str = "global_raster_film",
        conditioning_groups: Optional[Mapping[str, Sequence[int]]] = None,
    ):
        """
        input_dim: Dim of actions.
        global_cond_dim: Dim of global conditioning applied with FiLM
          in addition to diffusion step embedding. This is usually obs_horizon * obs_dim
        diffusion_step_embed_dim: Size of positional encoding for diffusion iteration k
        down_dims: Channel size for each UNet level.
          The length of this array determines numebr of levels.
        kernel_size: Conv kernel size
        n_groups: Number of groups for GroupNorm
        """
        super().__init__()
        self.conditioning_variant = str(conditioning_variant)
        self.conditioning_groups = self._normalize_conditioning_groups(conditioning_groups)
        self.network_config = deepcopy(network_config)
        self.disabled_map_channels = validate_disabled_map_channels(
            self.network_config.get("disabled_map_channels", ())
        )
        self.network_config["disabled_map_channels"] = list(self.disabled_map_channels)
        self.is_cnn = bool(is_cnn)
        self.input_dim = int(input_dim)
        self.global_cond_dim = int(global_cond_dim)
        self.diffusion_step_embed_dim = int(diffusion_step_embed_dim)
        self.down_dims = list(down_dims)
        self.kernel_size = int(kernel_size)
        self.n_groups = int(n_groups)
        all_dims = [input_dim] + list(down_dims)
        self.start_dim = down_dims[0]
        self.all_dims = list(all_dims)
        self.in_out = list(zip(all_dims[:-1], all_dims[1:]))
        self.mid_dim = all_dims[-1]

        dsed = diffusion_step_embed_dim
        diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(dsed),
            nn.Linear(dsed, dsed * 4),
            nn.Mish(),
            nn.Linear(dsed * 4, dsed),
        )
        self.diffusion_step_encoder = diffusion_step_encoder
        self._time_cond_dim = dsed
        self._base_cond_dim = dsed + global_cond_dim

        if self.conditioning_variant not in {"global_raster_film", "global_raster_film_matched", "two_stream_film", "three_stream_obstacle_film", "three_stream_obstacle_film_pass_side"}:
            raise ValueError(f"Unsupported conditioning_variant: {self.conditioning_variant}")

        self.use_xcloud = bool(network_config.get("use_xcloud", False))
        self.xcloud_config = network_config.get(
            "xcloud_encoder", {"point_dim": 2, "hidden_dims": [64, 128], "embed_dim": 64}
        )
        self.env_cond = MLP(**network_config["mlp_config"]) if "mlp_config" in network_config else None
        self._env_embed_dim = int(network_config["mlp_config"]["embed_dim"]) if "mlp_config" in network_config else 0

        if self.conditioning_variant in {"two_stream_film", "three_stream_obstacle_film", "three_stream_obstacle_film_pass_side"} and not is_cnn:
            raise ValueError("multi-stream conditioning variants require CNN encoders")
        if self.conditioning_variant in {"two_stream_film", "three_stream_obstacle_film", "three_stream_obstacle_film_pass_side"} and self.use_xcloud:
            raise ValueError("multi-stream conditioning variants do not support xcloud conditioning")
        if self.conditioning_variant == "global_raster_film_matched" and (not is_cnn or self.use_xcloud):
            raise ValueError("global_raster_film_matched requires a CNN raster encoder")

        self._build_map_encoders(network_config, is_cnn, global_cond_dim)
        self._build_residual_stack()

    def _normalize_conditioning_groups(
        self,
        conditioning_groups: Optional[Mapping[str, Sequence[int]]],
    ) -> Dict[str, Tuple[int, ...]]:
        default_groups = {
            "safety": (0, 3, 4, 5, 6, 7, 8, 11),
            "route": (1, 2, 9, 10, 12),
            "geometry": (3, 4, 5, 6, 7, 8),
            "obstacle": (0, 11),
        }
        if conditioning_groups is None:
            return default_groups
        out: Dict[str, Tuple[int, ...]] = {}
        for key in ("safety", "route", "geometry", "obstacle"):
            values = conditioning_groups.get(key, default_groups[key])
            out[key] = tuple(int(v) for v in values)
        return out

    def _clone_cnn_config(self, network_config: Dict[str, Any], in_channels: int) -> Dict[str, Any]:
        cnn_config = deepcopy(network_config.get("cnn_config", {}))
        if not cnn_config:
            cnn_config = {"image_size": 64, "output_dim": 128, "in_channels": in_channels}
        cnn_config["in_channels"] = int(in_channels)
        return cnn_config

    def _build_map_encoders(self, network_config: Dict[str, Any], is_cnn: bool, global_cond_dim: int) -> None:
        self.map_encoder = None
        self.safety_map_encoder = None
        self.route_map_encoder = None
        self.geometry_map_encoder = None
        self.obstacle_map_encoder = None

        if self.use_xcloud:
            xcloud_cfg = dict(self.xcloud_config)
            xcloud_cfg.pop("total_points", None)
            self.xcloud_encoder = PointCloudEncoder(**xcloud_cfg)
            return

        self.xcloud_encoder = None

        if self.conditioning_variant == "global_raster_film":
            if is_cnn:
                cnn_config = self._clone_cnn_config(network_config, int(network_config.get("cnn_config", {}).get("in_channels", 13)))
                self.map_encoder = CNN(**cnn_config)
            else:
                self.vit_config = network_config["vit_config"]
                self.map_encoder = ViT(**self.vit_config)
            return

        if self.conditioning_variant == "global_raster_film_matched":
            cnn_config = self._clone_cnn_config(
                network_config,
                int(network_config.get("cnn_config", {}).get("in_channels", 13)),
            )
            cnn_config["num_heads"] = int(network_config.get("matched_head_count", 3))
            self.map_encoder = SharedTrunkMultiHeadCNN(**cnn_config)
            return

        if self.conditioning_variant in {"three_stream_obstacle_film", "three_stream_obstacle_film_pass_side"}:
            route_cfg = self._clone_cnn_config(network_config, len(self.conditioning_groups["route"]))
            geometry_cfg = self._clone_cnn_config(network_config, len(self.conditioning_groups["geometry"]))
            # raw, 3x3, 7x7, 15x15 occupancy plus trigger channel.
            obstacle_cfg = self._clone_cnn_config(network_config, 5)
            self.route_cnn_config, self.geometry_cnn_config, self.obstacle_cnn_config = route_cfg, geometry_cfg, obstacle_cfg
            self.obstacle_pyramid_kernels = tuple(int(v) for v in network_config.get("obstacle_pyramid_kernels", [3, 7, 15]))
            self.obstacle_film_locations = list(network_config.get("obstacle_film_locations", ["mid", "up"]))
            if (not self.obstacle_film_locations
                    or len(set(self.obstacle_film_locations)) != len(self.obstacle_film_locations)
                    or not set(self.obstacle_film_locations) <= {"mid", "up"}):
                raise ValueError("obstacle_film_locations must be mid, up, or both")
            self.route_map_encoder = CNN(**route_cfg)
            self.geometry_map_encoder = CNN(**geometry_cfg)
            self.obstacle_map_encoder = CNN(**obstacle_cfg)
            self.map_encoder = None
            if self.conditioning_variant == "three_stream_obstacle_film_pass_side":
                self.pass_side_dim = int(network_config.get("pass_side_embed_dim", 32))
                total_stream_dim = int(route_cfg["output_dim"]) + int(geometry_cfg["output_dim"]) + int(obstacle_cfg["output_dim"])
                self.pass_side_head = nn.Sequential(
                    nn.Linear(total_stream_dim + self._env_embed_dim, self.pass_side_dim),
                    nn.Mish(), nn.Dropout(float(network_config.get("pass_side_dropout", 0.1))),
                    nn.Linear(self.pass_side_dim, 3),
                )
                self.pass_side_embedding = nn.Parameter(torch.randn(3, self.pass_side_dim) * 0.02)
            else:
                self.pass_side_dim = 0
                self.pass_side_head = None
                self.pass_side_embedding = None
            return

        # two_stream_film: independent CNNs for safety and route channels.
        safety_channels = len(self.conditioning_groups["safety"])
        route_channels = len(self.conditioning_groups["route"])
        safety_cfg = self._clone_cnn_config(network_config, safety_channels)
        route_cfg = self._clone_cnn_config(network_config, route_channels)
        self.safety_cnn_config = safety_cfg
        self.route_cnn_config = route_cfg
        self.safety_map_encoder = CNN(**safety_cfg)
        self.route_map_encoder = CNN(**route_cfg)
        self.map_encoder = None

    def _build_residual_stack(
        self,
    ) -> None:
        dsed = self._time_cond_dim
        if self.conditioning_variant == "global_raster_film":
            cond_dims = {
                "down": self._base_cond_dim + self._env_embed_dim,
                "mid": self._base_cond_dim + self._env_embed_dim,
                "up": self._base_cond_dim + self._env_embed_dim,
            }
        elif self.conditioning_variant == "two_stream_film":
            safety_embed_dim = int(self.network_config.get("cnn_config", {}).get("output_dim", self.global_cond_dim))
            route_embed_dim = int(self.network_config.get("cnn_config", {}).get("output_dim", self.global_cond_dim))
            cond_dims = {
                "down": dsed + safety_embed_dim + self._env_embed_dim,
                "mid": dsed + safety_embed_dim + route_embed_dim + self._env_embed_dim,
                "up": dsed + route_embed_dim + self._env_embed_dim,
            }
        else:
            embed_dim = int(self.network_config.get("cnn_config", {}).get("output_dim", self.global_cond_dim))
            cond_dims = {
                "down": dsed + embed_dim + embed_dim + self._env_embed_dim,
                "mid": dsed + embed_dim + embed_dim + embed_dim + self._env_embed_dim,
                "up": dsed + embed_dim + embed_dim + embed_dim + self._env_embed_dim,
            }
        if self.conditioning_variant != "three_stream_obstacle_film_pass_side":
            self.pass_side_dim = 0

        self.mid_modules = nn.ModuleList(
            [
                ConditionalResidualBlock1D(
                    self.mid_dim,
                    self.mid_dim,
                    cond_dim=cond_dims["mid"],
                    kernel_size=self.kernel_size,
                    n_groups=self.n_groups,
                    pass_side_dim=self.pass_side_dim,
                ),
                ConditionalResidualBlock1D(
                    self.mid_dim,
                    self.mid_dim,
                    cond_dim=cond_dims["mid"],
                    kernel_size=self.kernel_size,
                    n_groups=self.n_groups,
                    pass_side_dim=self.pass_side_dim,
                ),
            ]
        )

        down_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(self.in_out):
            is_last = ind >= (len(self.in_out) - 1)
            down_modules.append(
                nn.ModuleList(
                    [
                        ConditionalResidualBlock1D(
                            dim_in,
                            dim_out,
                            cond_dim=cond_dims["down"],
                            kernel_size=self.kernel_size,
                            n_groups=self.n_groups,
                            pass_side_dim=self.pass_side_dim,
                        ),
                        ConditionalResidualBlock1D(
                            dim_out,
                            dim_out,
                            cond_dim=cond_dims["down"],
                            kernel_size=self.kernel_size,
                            n_groups=self.n_groups,
                            pass_side_dim=self.pass_side_dim,
                        ),
                        Downsample1d(dim_out) if not is_last else nn.Identity(),
                    ]
                )
            )

        up_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(reversed(self.in_out[1:])):
            is_last = ind >= (len(self.in_out) - 1)
            up_modules.append(
                nn.ModuleList(
                    [
                        ConditionalResidualBlock1D(
                            dim_out * 2,
                            dim_in,
                            cond_dim=cond_dims["up"],
                            kernel_size=self.kernel_size,
                            n_groups=self.n_groups,
                            pass_side_dim=self.pass_side_dim,
                        ),
                        ConditionalResidualBlock1D(
                            dim_in,
                            dim_in,
                            cond_dim=cond_dims["up"],
                            kernel_size=self.kernel_size,
                            n_groups=self.n_groups,
                            pass_side_dim=self.pass_side_dim,
                        ),
                        Upsample1d(dim_in) if not is_last else nn.Identity(),
                    ]
                )
            )

        final_conv = nn.Sequential(
            Conv1dBlock(self.start_dim, self.start_dim, kernel_size=self.kernel_size),
            nn.Conv1d(self.start_dim, self.input_dim, 1),
        )

        self.up_modules = up_modules
        self.down_modules = down_modules
        self.final_conv = final_conv
        self._cached_metadata = None

    @staticmethod
    def obstacle_pyramid(obstacle_mask: torch.Tensor, kernels: Sequence[int] = (3, 7, 15)) -> Tuple[torch.Tensor, ...]:
        """Raw occupancy followed by same-resolution max-pooled dilation levels."""
        raw = obstacle_mask.clamp(0.0, 1.0)
        return (raw, *[F.max_pool2d(raw, kernel_size=int(k), stride=1, padding=int(k) // 2) for k in kernels])

    def _encode_map_condition(self, map_cond: torch.Tensor) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        map_cond = mask_disabled_map_channels(map_cond, self.disabled_map_channels)
        if self.conditioning_variant in {"global_raster_film", "global_raster_film_matched"}:
            if self.map_encoder is None:
                raise ValueError("map_encoder is not initialized and use_xcloud is False.")
            return self.map_encoder(map_cond)
        if self.conditioning_variant in {"three_stream_obstacle_film", "three_stream_obstacle_film_pass_side"}:
            if self.route_map_encoder is None or self.geometry_map_encoder is None or self.obstacle_map_encoder is None:
                raise ValueError("three-stream encoders are not initialized")
            route_map = map_cond[:, list(self.conditioning_groups["route"])]
            geometry_map = map_cond[:, list(self.conditioning_groups["geometry"])]
            raw = map_cond[:, 0:1]
            trigger = map_cond[:, 11:12]
            obstacle_map = torch.cat((*self.obstacle_pyramid(raw, self.obstacle_pyramid_kernels), trigger), dim=1)
            return self.route_map_encoder(route_map), self.geometry_map_encoder(geometry_map), self.obstacle_map_encoder(obstacle_map)
        if self.safety_map_encoder is None or self.route_map_encoder is None:
            raise ValueError("two_stream encoders are not initialized")
        safety_idx = list(self.conditioning_groups["safety"])
        route_idx = list(self.conditioning_groups["route"])
        safety_map = map_cond[:, safety_idx, ...]
        route_map = map_cond[:, route_idx, ...]
        return self.safety_map_encoder(safety_map), self.route_map_encoder(route_map)

    def _build_global_feature(
        self,
        time_embed: torch.Tensor,
        env_cond_embed: Optional[torch.Tensor],
        map_embed: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        stream: str = "all",
    ) -> torch.Tensor:
        if self.conditioning_variant == "global_raster_film":
            pieces = [time_embed, map_embed]  # type: ignore[list-item]
            if env_cond_embed is not None:
                pieces.append(env_cond_embed)
            return torch.cat(pieces, dim=-1)

        if self.conditioning_variant == "global_raster_film_matched":
            primary_embed, secondary_embed, context_embed = map_embed  # type: ignore[misc]
            pieces = [time_embed, primary_embed, secondary_embed]
            if stream in {"mid", "up"}:
                pieces.append(context_embed)
        elif self.conditioning_variant in {"three_stream_obstacle_film", "three_stream_obstacle_film_pass_side"}:
            route_embed, geometry_embed, obstacle_embed = map_embed  # type: ignore[misc]
            pieces = [time_embed, route_embed, geometry_embed]
            if stream in {"mid", "up"}:
                # Preserve conditioning widths and registered parameter count.
                # Disabled-stage projection columns receive zero input.
                pieces.append(obstacle_embed if stream in self.obstacle_film_locations
                              else torch.zeros_like(obstacle_embed))
        else:
            safety_embed, route_embed = map_embed  # type: ignore[misc]
            if stream == "down":
                pieces = [time_embed, safety_embed]
            elif stream == "mid":
                pieces = [time_embed, safety_embed, route_embed]
            elif stream == "up":
                pieces = [time_embed, route_embed]
            else:
                raise ValueError(f"Unknown conditioning stream: {stream}")
        if env_cond_embed is not None: pieces.append(env_cond_embed)
        return torch.cat(pieces, dim=-1)

    def _pass_side_condition(self, map_embed, env_cond_embed, mode="predicted", labels=None):
        route_embed, geometry_embed, obstacle_embed = map_embed
        pieces = [route_embed, geometry_embed, obstacle_embed]
        if env_cond_embed is not None:
            pieces.append(env_cond_embed)
        logits = self.pass_side_head(torch.cat(pieces, dim=-1))
        temperature = float(self.network_config.get("pass_side_temperature", 1.0))
        probabilities = torch.softmax(logits / max(temperature, 1e-6), dim=-1)
        if mode == "disabled":
            probabilities = torch.zeros_like(probabilities)
        elif mode == "oracle":
            if labels is None:
                raise ValueError("oracle pass-side mode requires labels")
            probabilities = F.one_hot(labels.long(), num_classes=3).to(logits.dtype)
        elif mode != "predicted":
            raise ValueError(f"unsupported pass_side_mode={mode}")
        return probabilities @ self.pass_side_embedding, logits
        safety_embed, route_embed = map_embed  # type: ignore[misc]
        if stream == "down":
            pieces = [time_embed, safety_embed]
        elif stream == "mid":
            pieces = [time_embed, safety_embed, route_embed]
        elif stream == "up":
            pieces = [time_embed, route_embed]
        else:
            raise ValueError(f"Unknown conditioning stream: {stream}")
        if env_cond_embed is not None:
            pieces.append(env_cond_embed)
        return torch.cat(pieces, dim=-1)

    def checkpoint_metadata(self) -> Dict[str, Any]:
        metadata = {
            "conditioning_variant": self.conditioning_variant,
            "conditioning_groups": {k: list(v) for k, v in self.conditioning_groups.items()},
            "disabled_map_channels": list(self.disabled_map_channels),
            "disabled_map_channel_names": disabled_map_channel_names(
                self.disabled_map_channels
            ),
            "input_dim": self.input_dim,
            "global_cond_dim": self.global_cond_dim,
            "diffusion_step_embed_dim": self.diffusion_step_embed_dim,
            "down_dims": list(self.down_dims),
            "kernel_size": self.kernel_size,
            "is_cnn": self.is_cnn,
            "network_config": deepcopy(self.network_config),
        }
        if self.conditioning_variant in {"three_stream_obstacle_film", "three_stream_obstacle_film_pass_side"}:
            metadata.update({"obstacle_pyramid_kernels": list(self.obstacle_pyramid_kernels),
                             "obstacle_film_locations": list(self.obstacle_film_locations),
                             "encoder_dimensions": {"route": self.route_cnn_config["output_dim"], "geometry": self.geometry_cnn_config["output_dim"], "obstacle": self.obstacle_cnn_config["output_dim"]}})
        if self.conditioning_variant == "global_raster_film_matched":
            metadata.update({
                "capacity_control": "shared_all_channel_trunk_three_projection_heads",
                "matched_head_count": int(self.network_config.get("matched_head_count", 3)),
            })
        if self.conditioning_variant == "three_stream_obstacle_film_pass_side":
            metadata.update({
                "pass_side_classes": {"NO_AVOIDANCE": 0, "PASS_LEFT": 1, "PASS_RIGHT": 2},
                "pass_side_embed_dim": int(self.pass_side_dim),
                "pass_side_temperature": float(self.network_config.get("pass_side_temperature", 1.0)),
                "pass_side_min_offset": float(self.network_config.get("pass_side_min_offset", 0.25)),
            })
        return metadata

    def forward(
        self,
        sample: torch.Tensor,
        timestep: Union[torch.Tensor, float, int],
        map_cond=None,
        env_cond=None,
        xcloud=None,
        pass_side_mode="predicted",
        pass_side_labels=None,
        return_side_logits=False,
    ):
        """
        x: (B,T,input_dim)
        timestep: (B,) or int, diffusion step
        map_cond: (B,map_cond(B, 1, 8, 8))
        env_cond: (B, env_cond(B, start: {obs_dim}, goal: {obs_dim}))
        xcloud: (B, N, 2) optional point cloud
        output: (B,T,input_dim)
        """
        # (B,T,C)
        sample = sample.moveaxis(-1, -2)
        # (B,C,T)
        
        env_cond_embed = None
        if self.env_cond is not None and env_cond is not None:
            env_cond_embed = self.env_cond(env_cond)

        if self.use_xcloud:
            if self.xcloud_encoder is None:
                raise ValueError("xcloud_encoder is not initialized but use_xcloud is True.")
            xcloud_embed = self.xcloud_encoder(xcloud)
        else:
            xcloud_embed = self._encode_map_condition(map_cond)
        pass_side_embed = None
        pass_side_logits = None
        if self.conditioning_variant == "three_stream_obstacle_film_pass_side" and pass_side_mode != "disabled":
            pass_side_embed, pass_side_logits = self._pass_side_condition(
                xcloud_embed, env_cond_embed, mode=pass_side_mode, labels=pass_side_labels
            )
        elif self.conditioning_variant == "three_stream_obstacle_film_pass_side" and return_side_logits:
            pass_side_logits = torch.zeros(sample.shape[0], 3, device=sample.device, dtype=sample.dtype)
        # 1. time
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            # TODO: this requires sync between CPU and GPU. So try to pass timesteps as tensors if you can
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=sample.device)
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)
        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        timesteps = timesteps.expand(sample.shape[0])

        time_embed = self.diffusion_step_encoder(timesteps)

        x = sample
        h = []
        for _, (resnet, resnet2, downsample) in enumerate(self.down_modules):
            global_feature = self._build_global_feature(time_embed, env_cond_embed, xcloud_embed, stream="down")
            x = resnet(x, global_feature, pass_side_embed)
            x = resnet2(x, global_feature, pass_side_embed)
            h.append(x)
            x = downsample(x)

        for mid_module in self.mid_modules:
            global_feature = self._build_global_feature(time_embed, env_cond_embed, xcloud_embed, stream="mid")
            x = mid_module(x, global_feature, pass_side_embed)

        for _, (resnet, resnet2, upsample) in enumerate(self.up_modules):
            global_feature = self._build_global_feature(time_embed, env_cond_embed, xcloud_embed, stream="up")
            x = torch.cat((x, h.pop()), dim=1)
            x = resnet(x, global_feature, pass_side_embed)
            x = resnet2(x, global_feature, pass_side_embed)
            x = upsample(x)

        x = self.final_conv(x)

        # (B,C,T)
        x = x.moveaxis(-1, -2)
        # (B,T,C)
        if return_side_logits:
            return x, pass_side_logits
        return x
