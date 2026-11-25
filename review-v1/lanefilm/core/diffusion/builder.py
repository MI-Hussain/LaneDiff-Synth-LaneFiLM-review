from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, Mapping, Tuple

import torch

from core.diffusion.ddpm import DDPMScheduler
from core.networks.embedUnet import ConditionalUnet1D
from core.datasets.raster_schema import STRUCTURED_STREAMS_V1


DEFAULT_CONDITIONING_GROUPS = {
    "safety": [0, 3, 4, 5, 6, 7, 8, 11],
    "route": list(STRUCTURED_STREAMS_V1["route"]),
}


def extract_state_dict(ckpt: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for key in [
            "model_state_dict",
            "state_dict",
            "net",
            "model",
            "ema_model_state_dict",
            "ema_state_dict",
        ]:
            value = ckpt.get(key)
            if isinstance(value, dict):
                return {
                    k[len("module."):] if k.startswith("module.") else k: v
                    for k, v in value.items()
                }
        if all(torch.is_tensor(v) for v in ckpt.values()):
            return {
                k[len("module."):] if k.startswith("module.") else k: v
                for k, v in ckpt.items()
            }
        for value in ckpt.values():
            if isinstance(value, dict) and len(value) > 0 and all(torch.is_tensor(v) for v in value.values()):
                return {
                    k[len("module."):] if k.startswith("module.") else k: v
                    for k, v in value.items()
                }
    raise ValueError("Could not find model state_dict inside checkpoint.")


def extract_checkpoint_metadata(ckpt: Any) -> Dict[str, Any]:
    if isinstance(ckpt, dict):
        for key in ["metadata", "model_metadata", "run_metadata", "meta"]:
            value = ckpt.get(key)
            if isinstance(value, dict):
                return deepcopy(value)
    return {}


def _config_block(config: Dict[str, Any]) -> Dict[str, Any]:
    if "network_config" in config:
        return deepcopy(config["network_config"])
    if "networks" in config:
        return deepcopy(config["networks"])
    return deepcopy(config)


def _normalize_conditioning_groups(
    groups: Mapping[str, Any] | None,
) -> Dict[str, list[int]]:
    if not isinstance(groups, Mapping):
        groups = DEFAULT_CONDITIONING_GROUPS
    return {
        "safety": [int(v) for v in groups.get("safety", DEFAULT_CONDITIONING_GROUPS["safety"])],
        "route": [int(v) for v in groups.get("route", DEFAULT_CONDITIONING_GROUPS["route"])],
        "geometry": [int(v) for v in groups.get("geometry", STRUCTURED_STREAMS_V1["geometry"])],
        "obstacle": [int(v) for v in groups.get("obstacle", STRUCTURED_STREAMS_V1["obstacle"])],
    }


def _prepare_network_config(
    network_config: Dict[str, Any],
    checkpoint_metadata: Mapping[str, Any] | None = None,
) -> Tuple[str, Dict[str, list[int]], Dict[str, Any]]:
    metadata = dict(checkpoint_metadata or {})
    variant = str(
        metadata.get(
            "conditioning_variant",
            network_config.get("conditioning_variant", "global_raster_film"),
        )
    )
    groups = _normalize_conditioning_groups(
        metadata.get(
            "conditioning_groups",
            network_config.get("conditioning_groups", DEFAULT_CONDITIONING_GROUPS),
        )
    )
    network_config = deepcopy(network_config)
    network_config["conditioning_variant"] = variant
    network_config["conditioning_groups"] = groups
    for key in (
        "obstacle_pyramid_kernels",
        "obstacle_film_locations",
        "encoder_dimensions",
        "disabled_map_channels",
    ):
        if key in metadata:
            network_config[key] = deepcopy(metadata[key])
    return variant, groups, network_config


def build_networks_from_config(
    config: Dict,
    checkpoint_metadata: Dict[str, Any] | None = None,
) -> ConditionalUnet1D:
    """
    Build ConditionalUnet1D from a config dict and optional checkpoint metadata.

    Default behavior remains the original single-stream global-raster-FiLM path.
    When checkpoint metadata is provided, the architecture is reconstructed from
    the stored conditioning variant and channel groups.
    """
    config_block = _config_block(config)
    network_config = deepcopy(
        checkpoint_metadata["network_config"]
        if checkpoint_metadata is not None and isinstance(checkpoint_metadata.get("network_config"), dict)
        else config_block
    )
    variant, groups, network_config = _prepare_network_config(network_config, checkpoint_metadata)

    action_dim = config.get("action_dim", network_config.get("unet_config", {}).get("action_dim", 2))
    if "unet_config" in network_config:
        action_dim = network_config["unet_config"].get("action_dim", action_dim)

    use_xcloud = bool(network_config.get("use_xcloud", False))
    if use_xcloud:
        global_cond_dim = int(network_config["xcloud_encoder"]["embed_dim"])
    elif "cnn_config" in network_config:
        global_cond_dim = int(network_config["cnn_config"]["output_dim"])
    else:
        global_cond_dim = int(network_config["vit_config"]["num_classes"])

    diffusion_step_embed_dim = int(
        (checkpoint_metadata or {}).get(
            "diffusion_step_embed_dim",
            network_config.get("diffusion_step_embed_dim", 256),
        )
    )
    down_dims = list(
        (checkpoint_metadata or {}).get(
            "down_dims",
            network_config.get("down_dims", [256, 512, 1024]),
        )
    )
    kernel_size = int((checkpoint_metadata or {}).get("kernel_size", network_config.get("kernel_size", 5)))
    n_groups = int((checkpoint_metadata or {}).get("n_groups", network_config.get("n_groups", 8)))

    return ConditionalUnet1D(
        input_dim=action_dim,
        global_cond_dim=global_cond_dim,
        diffusion_step_embed_dim=diffusion_step_embed_dim,
        down_dims=down_dims,
        kernel_size=kernel_size,
        n_groups=n_groups,
        network_config=network_config,
        is_cnn=config.get("is_CNN", config.get("is_cnn", False)),
        conditioning_variant=variant,
        conditioning_groups=groups,
    )


def build_noise_scheduler_from_config(config: Dict):
    """Build a diffusers noise scheduler from a config dict."""
    scheduler_type = config["noise_scheduler"]["type"].lower()
    if scheduler_type == "ddpm":
        return DDPMScheduler(
            num_train_timesteps=config["noise_scheduler"]["ddpm"]["num_train_timesteps"],
            beta_schedule=config["noise_scheduler"]["ddpm"]["beta_schedule"],
            clip_sample=config["noise_scheduler"]["ddpm"]["clip_sample"],
            prediction_type=config["noise_scheduler"]["ddpm"]["prediction_type"],
        )
    raise NotImplementedError(f"Unsupported scheduler type: {scheduler_type}")
