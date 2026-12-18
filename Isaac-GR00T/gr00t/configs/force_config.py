# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared validation and checkpoint fields for the optional force architecture."""

FORCE_ENCODER_TYPES = ("mlp", "temporal_conv", "transformer")
FORCE_ARCHITECTURE_FIELDS = (
    "force_fusion_architecture",
    "force_moe_num_experts",
    "force_moe_attention_heads",
    "force_moe_fusion_width",
    "force_moe_expert_hidden_dim",
    "force_moe_routing",
    "force_dim",
    "force_hidden_dim",
    "force_state_key",
    "force_history_length",
    "force_history_stride",
    "force_num_tokens",
    "force_latent_dim",
    "force_encoder_type",
)


def validate_force_config(config):
    architecture = getattr(config, "force_fusion_architecture", "prefix")
    if architecture not in ("prefix", "moe"):
        raise ValueError("force_fusion_architecture must be prefix or moe")
    if architecture == "moe" and (not config.use_force_tokens or config.force_num_tokens != 1):
        raise ValueError("moe requires use_force_tokens=True and force_num_tokens=1")
    for key in (
        "force_moe_num_experts",
        "force_moe_attention_heads",
        "force_moe_fusion_width",
        "force_moe_expert_hidden_dim",
    ):
        value = getattr(config, key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config.force_moe_fusion_width % config.force_moe_attention_heads:
        raise ValueError("force_moe_fusion_width must be divisible by force_moe_attention_heads")
    if config.force_moe_routing not in ("top-1", "soft"):
        raise ValueError("force_moe_routing must be 'top-1' or 'soft'")
    for key in (
        "force_dim",
        "force_hidden_dim",
        "force_history_length",
        "force_history_stride",
        "force_num_tokens",
        "force_latent_dim",
    ):
        value = getattr(config, key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config.force_hidden_dim != config.force_latent_dim:
        raise ValueError("force_hidden_dim is an alias; it must equal force_latent_dim")
    if config.force_encoder_type not in FORCE_ENCODER_TYPES:
        raise ValueError(f"force_encoder_type must be one of {FORCE_ENCODER_TYPES}")
    if not isinstance(config.use_force_tokens, bool):
        raise ValueError("use_force_tokens must be a boolean")
    if not isinstance(config.force_state_key, str) or not config.force_state_key:
        raise ValueError("force_state_key must be a non-empty string")
