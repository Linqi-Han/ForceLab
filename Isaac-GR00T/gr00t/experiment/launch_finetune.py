# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by ForceLab Authors (2026): extended for ForceLab force-token / MoE /
# action-LoRA / observation-history fine-tuning and evaluation support.

# Launch finetuning for N1.7 on "single node".
# This script tries to provide a similar user experience as current OSS.

import json
import os
from pathlib import Path

import tyro

from gr00t.configs.base_config import get_default_config
from gr00t.configs.finetune_config import FinetuneConfig
from gr00t.experiment.experiment import run


# Make sure the user provided modality config is registered.
def load_modality_config(modality_config_path: str):
    import importlib
    import sys

    path = Path(modality_config_path)
    if path.exists() and path.suffix == ".py":
        sys.path.append(str(path.parent))
        importlib.import_module(path.stem)
        print(f"Loaded modality config: {path}")
    else:
        raise FileNotFoundError(f"Modality config path does not exist: {modality_config_path}")


if __name__ == "__main__":
    # Set LOGURU_LEVEL environment variable if not already set (default: INFO)
    if "LOGURU_LEVEL" not in os.environ:
        os.environ["LOGURU_LEVEL"] = "INFO"
    # Use tyro for clean CLI
    ft_config = tyro.cli(FinetuneConfig, description=__doc__)
    from gr00t.data.embodiment_tags import EmbodimentTag

    ft_config.embodiment_tag = EmbodimentTag.resolve(ft_config.embodiment_tag)
    embodiment_tag = ft_config.embodiment_tag.value

    # all rank workers should register for the modality config
    if ft_config.modality_config_path is not None:
        load_modality_config(ft_config.modality_config_path)

    dataset_paths = [path for path in ft_config.dataset_path.split(os.pathsep) if path]

    config = get_default_config().load_dict(
        {
            "data": {
                "download_cache": False,
                "datasets": [
                    {
                        "dataset_paths": dataset_paths,
                        "mix_ratio": 1.0,
                        "embodiment_tag": embodiment_tag,
                    }
                ],
            }
        }
    )
    config.load_config_path = None

    if ft_config.observation_history_length is not None:
        from copy import deepcopy

        active = deepcopy(config.data.modality_configs[embodiment_tag])
        offsets = list(range(1 - ft_config.observation_history_length, 1))
        active["video"].delta_indices = offsets.copy()
        active["state"].delta_indices = offsets.copy()
        active["video"].delta_indices_by_key = None
        active["state"].delta_indices_by_key = None
        config.data.modality_configs = {embodiment_tag: active}
        config.model.state_history_length = ft_config.observation_history_length

    if ft_config.action_horizon is not None:
        from copy import deepcopy

        active_modality = deepcopy(config.data.modality_configs[embodiment_tag])
        action = active_modality["action"]
        action.delta_indices = list(range(ft_config.action_horizon))
        action.delta_indices_by_key = None
        config.data.modality_configs = {embodiment_tag: active_modality}
        config.model.action_horizon = ft_config.action_horizon

    # overwrite with finetune config supplied by the user
    config.model.tune_llm = ft_config.tune_llm
    config.model.tune_visual = ft_config.tune_visual
    config.model.action_use_percentiles = ft_config.action_use_percentiles
    config.model.tune_projector = ft_config.tune_projector
    config.model.tune_diffusion_model = ft_config.tune_diffusion_model
    from gr00t.model.modules.action_lora import LORA_FIELDS

    for key in LORA_FIELDS:
        setattr(config.model, key, getattr(ft_config, key))
    config.model.state_dropout_prob = ft_config.state_dropout_prob
    config.model.use_action_loss_mask = ft_config.use_action_loss_mask
    config.model.use_recovery_sample_weight = ft_config.use_recovery_sample_weight
    config.model.force_fusion_architecture = ft_config.force_fusion_architecture
    config.model.force_moe_num_experts = ft_config.force_moe_num_experts
    config.model.force_moe_attention_heads = ft_config.force_moe_attention_heads
    config.model.force_moe_fusion_width = ft_config.force_moe_fusion_width
    config.model.force_moe_expert_hidden_dim = ft_config.force_moe_expert_hidden_dim
    config.model.force_moe_routing = ft_config.force_moe_routing
    config.model.use_force_tokens = ft_config.use_force_tokens
    config.model.force_dim = ft_config.force_dim
    config.model.force_hidden_dim = ft_config.force_hidden_dim
    config.model.force_state_key = ft_config.force_state_key
    config.model.force_history_length = ft_config.force_history_length
    config.model.force_history_stride = ft_config.force_history_stride
    config.model.force_num_tokens = ft_config.force_num_tokens
    config.model.force_latent_dim = ft_config.force_latent_dim
    config.model.force_encoder_type = ft_config.force_encoder_type
    config.model.random_rotation_angle = ft_config.random_rotation_angle
    config.model.color_jitter_params = ft_config.color_jitter_params
    config.model.use_percentiles = ft_config.use_percentiles
    if (ft_config.shortest_image_edge is None) != (ft_config.crop_fraction is None):
        raise ValueError("shortest_image_edge and crop_fraction must be set together")
    if ft_config.shortest_image_edge is not None:
        config.model.shortest_image_edge = ft_config.shortest_image_edge
        config.model.crop_fraction = ft_config.crop_fraction
        config.model.image_crop_size = None
        config.model.image_target_size = None
    if ft_config.extra_augmentation_config:
        config.model.extra_augmentation_config = json.loads(ft_config.extra_augmentation_config)
    else:
        config.model.extra_augmentation_config = None

    config.model.load_bf16 = False
    if ft_config.backbone_from_config and ft_config.skip_weight_loading:
        raise ValueError("backbone_from_config requires full checkpoint weight loading")
    config.model.backbone_from_config = ft_config.backbone_from_config
    config.model.reproject_vision = False
    config.model.model_name = "nvidia/Cosmos-Reason2-2B"
    config.model.backbone_trainable_params_fp32 = True
    config.model.use_relative_action = True

    config.training.experiment_name = ft_config.experiment_name
    config.training.start_from_checkpoint = ft_config.base_model_path
    config.training.optim = "adamw_torch"
    config.training.global_batch_size = ft_config.global_batch_size
    config.training.dataloader_num_workers = ft_config.dataloader_num_workers
    config.training.learning_rate = ft_config.learning_rate
    config.training.gradient_accumulation_steps = ft_config.gradient_accumulation_steps
    config.training.output_dir = ft_config.output_dir
    config.training.save_steps = ft_config.save_steps
    config.training.save_total_limit = ft_config.save_total_limit
    config.training.num_gpus = ft_config.num_gpus
    config.training.use_wandb = ft_config.use_wandb
    config.training.max_steps = ft_config.max_steps
    config.training.weight_decay = ft_config.weight_decay
    config.training.warmup_ratio = ft_config.warmup_ratio
    config.training.wandb_project = ft_config.wandb_project

    config.data.shard_size = ft_config.shard_size
    config.data.allow_padding = ft_config.allow_padding
    config.data.episode_sampling_rate = ft_config.episode_sampling_rate
    config.data.num_shards_per_epoch = ft_config.num_shards_per_epoch
    config.data.ds_weights_alpha = ft_config.ds_weights_alpha

    config.training.save_only_model = ft_config.save_only_model
    config.training.resume_from_checkpoint = ft_config.resume_from_checkpoint
    config.training.skip_weight_loading = ft_config.skip_weight_loading

    run(config)
