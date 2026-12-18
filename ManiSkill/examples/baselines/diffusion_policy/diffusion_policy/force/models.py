# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ForceConditionalUnet1D adapts ConditionalUnet1D from Diffusion Policy
# (https://github.com/real-stanford/diffusion_policy, Copyright (c) 2023
# Columbia Artificial Intelligence and Robotics Lab / Cheng Chi et al., MIT License;
# see THIRD_PARTY_LICENSES.md in the repository root).

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from diffusion_policy.conditional_unet1d import (
    ConditionalResidualBlock1D,
    Conv1dBlock,
    Downsample1d,
    SinusoidalPosEmb,
    Upsample1d,
)
from diffusion_policy.plain_conv import PlainConv, make_mlp
from diffusion_policy.force.data import transform_force_history_torch


ForceInput = Literal["none", "history"]
ForceEncoderKind = Literal["none", "concat_mlp", "temporal_transformer"]
ForceInteraction = Literal["none", "token_concat", "contact_gate", "token_moe"]
ForcePositionEncoding = Literal["learnable", "sinusoidal"]
ForceTimeMode = Literal["multi", "single"]
MoERoutingMode = Literal["top-1", "soft"]

FORCE_CONFIG_PRESETS = {
    "no_force": ("no_force", "multi"),
    "mlp_encoding": ("mlp_encoding", "multi"),
    "temporal_encoding": ("temporal_encoding", "multi"),
    "contact_gating": ("contact_gating", "multi"),
    "multi_step_moe": ("moe_fusion", "multi"),
    "single_step_moe": ("moe_fusion", "single"),
    "mlp": ("mlp_encoding", "multi"),
    "temporal": ("temporal_encoding", "multi"),
}

DESIGN_ALIASES = {
    "no_force": "no_force",
    "mlp_encoding": "mlp_encoding",
    "mlp": "mlp_encoding",
    "temporal_encoding": "temporal_encoding",
    "temporal": "temporal_encoding",
    "contact_gating": "contact_gating",
    "moe_fusion": "moe_fusion",
    "moe": "moe_fusion",
}


def resolve_force_design(name: str) -> str:
    key = DESIGN_ALIASES.get(str(name).strip()) or DESIGN_ALIASES.get(str(name).strip().lower())
    if key is None:
        raise ValueError(f"Unknown force_design={name!r}. Valid force designs: {list(DESIGNS)}")
    return key

# Cross-modal Transformer/MoE fuses vision, state, and force tokens in a shared 256-D space.
MOE_FUSION_DIM = 256


def align_force_history_time(
    force_history: torch.Tensor,
    obs_horizon: int,
    mode: ForceTimeMode,
) -> torch.Tensor:
    """Align force history with observation slots without changing model shape.

    ``multi`` preserves the existing per-observation semantics: observation slot
    ``h`` receives the K-step force window ending at that observation's time.
    ``single`` selects the latest (decision-time) K-step window and repeats that
    exact window across every observation slot.
    """
    if mode not in {"multi", "single"}:
        raise ValueError(
            f"force_time_mode must be 'multi' or 'single', got {mode!r}"
        )
    if force_history.ndim == 3:
        force_history = force_history[:, None, :, :]
    elif force_history.ndim != 4:
        raise ValueError(
            "force_history must be (B, obs_horizon, force_window, 6) "
            f"or (B, force_window, 6), got {tuple(force_history.shape)}"
        )
    if force_history.shape[1] not in {1, obs_horizon}:
        raise ValueError(
            f"force_history horizon {force_history.shape[1]} does not match "
            f"obs_horizon={obs_horizon}"
        )
    if mode == "single":
        force_history = force_history[:, -1:, :, :]
    if force_history.shape[1] == 1 and obs_horizon != 1:
        force_history = force_history.expand(-1, obs_horizon, -1, -1)
    return force_history


@dataclass(frozen=True)
class ForceDesign:
    force_input: ForceInput
    encoder_kind: ForceEncoderKind
    interaction: ForceInteraction
    description: str = ""


DESIGNS = {
    "no_force": ForceDesign(
        "none",
        "none",
        "none",
        description="No-Force: RGB + proprioception baseline without wrench input.",
    ),
    "mlp_encoding": ForceDesign(
        "history",
        "concat_mlp",
        "token_concat",
        description="MLP Encoding: flatten multi-step 6D wrench history, project via MLP, and concatenate.",
    ),
    "temporal_encoding": ForceDesign(
        "history",
        "temporal_transformer",
        "token_concat",
        description="Temporal Encoding: per-timestep wrench embeddings + positional encoding + temporal Transformer.",
    ),
    "contact_gating": ForceDesign(
        "history",
        "concat_mlp",
        "contact_gate",
        description="Contact Gating: modulate wrench representation by predicted contact probability p_t^c.",
    ),
    "moe_fusion": ForceDesign(
        "history",
        "concat_mlp",
        "token_moe",
        description="MoE Fusion: cross-modal self-attention over visual, state, and wrench tokens + expert routing.",
    ),
}


def describe_designs() -> str:
    rows = []
    for key, spec in DESIGNS.items():
        rows.append(
            f"{key}: input={spec.force_input}, encoder={spec.encoder_kind}, "
            f"interaction={spec.interaction} | "
            f"{spec.description}"
        )
    return "\n".join(rows)


def make_1d_sinusoidal_position_encoding(length: int, d_model: int) -> torch.Tensor:
    """Return fixed 1D sinusoidal positional encodings."""
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )
    encoding = torch.zeros(length, d_model, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(position * div_term)
    # Keep the helper valid if a caller chooses an odd token dimension with one attention head.
    encoding[:, 1::2] = torch.cos(position * div_term[: encoding[:, 1::2].shape[1]])
    return encoding


class ForceTemporalTransformerLayer(nn.Module):
    """Temporal self-attention with positional embeddings added to Q and K."""

    def __init__(self, d_model: int, num_heads: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout_ffn = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, tokens: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        if position.ndim == 2:
            position = position.unsqueeze(0)
        query = tokens + position
        key = tokens + position
        attention, _ = self.self_attn(query, key, tokens, need_weights=False)
        tokens = self.norm1(tokens + self.dropout1(attention))
        feedforward = self.linear2(self.dropout_ffn(self.activation(self.linear1(tokens))))
        return self.norm2(tokens + self.dropout2(feedforward))


class ForceTokenEncoder(nn.Module):
    """Encode a K-frame 6D force history into one policy-conditioning token."""

    def __init__(
        self,
        force_dim: int,
        token_dim: int,
        force_window: int,
        encoder_kind: ForceEncoderKind,
        hidden_dim: int,
        num_heads: int = 4,
        position_encoding: ForcePositionEncoding = "learnable",
        normalize_force: bool = True,
        force_clip: float = 5.0,
    ) -> None:
        super().__init__()
        self.force_dim = int(force_dim)
        self.token_dim = int(token_dim)
        self.force_window = int(force_window)
        self.encoder_kind = encoder_kind
        self.position_encoding = position_encoding
        self.register_buffer("force_mean", torch.zeros(self.force_dim))
        self.register_buffer("force_std", torch.ones(self.force_dim))
        self.normalize_force = bool(normalize_force)
        self.force_clip = float(force_clip)
        if encoder_kind == "none":
            self.out_dim = 0
            return

        if encoder_kind == "concat_mlp":
            self.encoder = make_mlp(force_dim * force_window, [hidden_dim, token_dim], last_act=False)
            self.output_norm = nn.LayerNorm(token_dim)
        elif encoder_kind == "temporal_transformer":
            if token_dim % num_heads != 0:
                raise ValueError("force_token_dim must be divisible by force_attn_heads")
            if position_encoding not in {"learnable", "sinusoidal"}:
                raise ValueError(
                    "temporal_position_encoding must be 'learnable' or 'sinusoidal', "
                    f"got {position_encoding!r}"
                )
            self.step_mlp = make_mlp(force_dim, [hidden_dim, token_dim], last_act=False)
            self.output_norm = nn.LayerNorm(token_dim)
            if position_encoding == "learnable":
                self.pos_embed = nn.Parameter(torch.zeros(force_window, token_dim))
                layer = nn.TransformerEncoderLayer(
                    d_model=token_dim,
                    nhead=num_heads,
                    dim_feedforward=hidden_dim,
                    dropout=0.0,
                    batch_first=True,
                    activation="gelu",
                )
                self.temporal = nn.TransformerEncoder(layer, num_layers=1)
            else:
                self.register_buffer(
                    "pos_embed",
                    make_1d_sinusoidal_position_encoding(force_window, token_dim),
                )
                self.temporal = ForceTemporalTransformerLayer(
                    d_model=token_dim,
                    num_heads=num_heads,
                    hidden_dim=hidden_dim,
                    dropout=0.0,
                )
            self.pool = nn.Sequential(nn.Linear(token_dim, 1), nn.Softmax(dim=1))
        else:
            raise ValueError(f"Unsupported force encoder_kind={encoder_kind!r}")
        self.out_dim = token_dim

    def set_normalization(
        self,
        mean: torch.Tensor,
        std: torch.Tensor,
        *,
        enabled: bool = True,
        clip: float = 5.0,
    ) -> None:
        if mean.numel() != self.force_dim or std.numel() != self.force_dim:
            raise ValueError(
                f"force normalization stats must have {self.force_dim} values, "
                f"got mean={tuple(mean.shape)}, std={tuple(std.shape)}"
            )
        self.force_mean.copy_(mean.detach().float().reshape(self.force_dim).to(self.force_mean.device))
        self.force_std.copy_(std.detach().float().reshape(self.force_dim).clamp_min(1e-6).to(self.force_std.device))
        self.normalize_force = bool(enabled)
        self.force_clip = float(clip)

    def _preprocess_force(self, force_history: torch.Tensor) -> torch.Tensor:
        if not self.normalize_force:
            return force_history
        force = (force_history - self.force_mean.view(1, 1, -1)) / self.force_std.view(1, 1, -1)
        if self.force_clip > 0:
            force = force.clamp(-self.force_clip, self.force_clip)
        return force

    def encode_tokens(self, force_history: torch.Tensor) -> torch.Tensor:
        if force_history.ndim != 3:
            raise ValueError(f"force_history must be (B, K, D), got {tuple(force_history.shape)}")
        if force_history.shape[1] != self.force_window:
            raise ValueError(
                f"force_history window {force_history.shape[1]} does not match force_window={self.force_window}"
            )

        if self.encoder_kind == "none":
            return force_history.new_zeros((force_history.shape[0], 0, self.token_dim))
        force_history = self._preprocess_force(force_history)
        if self.encoder_kind == "concat_mlp":
            return self.output_norm(self.encoder(force_history.flatten(start_dim=1)))[:, None, :]
        tokens = self.step_mlp(force_history)
        if self.position_encoding == "learnable":
            tokens = self.temporal(tokens + self.pos_embed[None, :, :])
        else:
            tokens = self.temporal(tokens, self.pos_embed)
        return self.output_norm(tokens)

    def forward(self, force_history: torch.Tensor) -> torch.Tensor:
        if self.encoder_kind == "none":
            return force_history.new_zeros((force_history.shape[0], 0))
        tokens = self.encode_tokens(force_history)
        if self.encoder_kind == "concat_mlp":
            return tokens[:, 0, :]
        weights = self.pool(tokens)
        return (tokens * weights).sum(dim=1)

    def encode_sequence(self, force_history: torch.Tensor) -> torch.Tensor:
        if force_history.ndim == 3:
            return self.forward(force_history)[:, None, :]
        if force_history.ndim != 4:
            raise ValueError(
                f"force_history must be (B, H, K, D) or (B, K, D), got {tuple(force_history.shape)}"
            )
        batch_size, horizon, window, force_dim = force_history.shape
        flat_history = force_history.reshape(batch_size * horizon, window, force_dim)
        flat_feature = self.forward(flat_history)
        return flat_feature.reshape(batch_size, horizon, -1)


class ObservationTokenBuilder(nn.Module):
    def __init__(
        self,
        visual_dim: int,
        state_dim: int,
        token_dim: int,
        *,
        bypass_visual_projection_when_matched: bool = False,
    ) -> None:
        super().__init__()
        self.visual_proj = (
            nn.Identity()
            if bypass_visual_projection_when_matched and visual_dim == token_dim
            else nn.Linear(visual_dim, token_dim)
        )
        self.state_proj = nn.Linear(state_dim, token_dim)
        self.type_embed = nn.Parameter(torch.zeros(3, token_dim))


class TokenSparseMoEFusion(nn.Module):
    """Cross-modal self-attention and Mixture-of-Experts fusion module.

    Supports sparse top-1 expert routing (``routing="top-1"``) and dense
    probability-weighted expert routing (``routing="soft"``).
    """

    def __init__(
        self,
        token_dim: int,
        hidden_dim: int,
        num_experts: int,
        num_heads: int,
        routing: MoERoutingMode = "top-1",
    ) -> None:
        super().__init__()
        if routing not in {"top-1", "soft"}:
            raise ValueError(f"Unsupported MoE routing mode: {routing!r}")
        self.routing: MoERoutingMode = routing
        self.encoder = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
        )
        self.router = nn.Linear(token_dim, num_experts)
        self.experts = nn.ModuleList(
            [make_mlp(token_dim, [hidden_dim, token_dim], last_act=False) for _ in range(num_experts)]
        )
        self.pool = nn.Sequential(nn.Linear(token_dim, 1), nn.Softmax(dim=1))
        self.norm = nn.LayerNorm(token_dim)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        encoded = self.encoder(tokens)
        route_prob = torch.softmax(self.router(encoded), dim=-1)
        expert_outputs = torch.stack([expert(encoded) for expert in self.experts], dim=2)
        if self.routing == "soft":
            expert_mix = (route_prob.unsqueeze(-1) * expert_outputs).sum(dim=2)
            fused_tokens = self.norm(encoded + expert_mix)
        else:
            top_idx = route_prob.argmax(dim=-1)
            gather_idx = top_idx[:, :, None, None].expand(-1, -1, 1, encoded.shape[-1])
            selected = expert_outputs.gather(dim=2, index=gather_idx).squeeze(2)
            selected_weight = route_prob.gather(dim=-1, index=top_idx.unsqueeze(-1))
            fused_tokens = self.norm(encoded + selected_weight * selected)
        pooled = (self.pool(fused_tokens) * fused_tokens).sum(dim=1)
        return pooled, fused_tokens, route_prob


class ContactGateTokenFusion(nn.Module):
    """Contact-probability gating over wrench representations."""

    def __init__(self, token_dim: int, hidden_dim: int, num_tokens: int = 1, visual_dim: int = 0) -> None:
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.visual_dim = int(visual_dim)
        self.neutral_force = nn.Embedding(self.num_tokens, token_dim)
        self.predictor = make_mlp(token_dim + self.visual_dim, [hidden_dim, 1], last_act=False)

    def forward(
        self,
        force_token: torch.Tensor,
        visual_feature: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if force_token.ndim == 3:
            current_force = force_token[:, -1, :]
        else:
            current_force = force_token
        if self.visual_dim > 0:
            if visual_feature is None:
                raise ValueError("visual_feature is required when ContactGateTokenFusion.visual_dim > 0")
            if visual_feature.ndim == 3:
                current_visual = visual_feature[:, -1, :]
            elif visual_feature.ndim == 2:
                current_visual = visual_feature
            else:
                raise ValueError(f"visual_feature must be (B, H, D) or (B, D), got {tuple(visual_feature.shape)}")
            predictor_input = torch.cat([current_visual, current_force], dim=-1)
        else:
            predictor_input = current_force
        contact_logit = self.predictor(predictor_input).squeeze(-1)
        if force_token.ndim == 3:
            horizon = force_token.shape[1]
            neutral = self.neutral_force.weight[:horizon][None, :, :].expand_as(force_token)
            contact_prob = torch.sigmoid(contact_logit)[:, None, None]
        else:
            neutral = self.neutral_force.weight[:1].expand_as(force_token)
            contact_prob = torch.sigmoid(contact_logit)[:, None]
        gated_force = contact_prob * force_token + (1.0 - contact_prob) * neutral
        return gated_force, contact_logit


class ForceConditionalUnet1D(nn.Module):
    def __init__(
        self,
        input_dim: int,
        obs_cond_dim: int,
        diffusion_step_embed_dim: int = 64,
        down_dims: Sequence[int] = (64, 128, 256),
        kernel_size: int = 5,
        n_groups: int = 8,
    ) -> None:
        super().__init__()
        all_dims = [input_dim] + list(down_dims)
        start_dim = down_dims[0]
        dsed = diffusion_step_embed_dim
        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(dsed),
            nn.Linear(dsed, dsed * 4),
            nn.Mish(),
            nn.Linear(dsed * 4, dsed),
        )
        cond_dim = dsed + obs_cond_dim
        in_out = list(zip(all_dims[:-1], all_dims[1:]))
        mid_dim = all_dims[-1]

        self.mid_modules = nn.ModuleList(
            [
                ConditionalResidualBlock1D(mid_dim, mid_dim, cond_dim, kernel_size, n_groups),
                ConditionalResidualBlock1D(mid_dim, mid_dim, cond_dim, kernel_size, n_groups),
            ]
        )
        self.down_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= len(in_out) - 1
            self.down_modules.append(
                nn.ModuleList(
                    [
                        ConditionalResidualBlock1D(dim_in, dim_out, cond_dim, kernel_size, n_groups),
                        ConditionalResidualBlock1D(dim_out, dim_out, cond_dim, kernel_size, n_groups),
                        Downsample1d(dim_out) if not is_last else nn.Identity(),
                    ]
                )
            )
        self.up_modules = nn.ModuleList([])
        reversed_in_out = list(reversed(in_out[1:]))
        for ind, (dim_in, dim_out) in enumerate(reversed_in_out):
            is_last = ind >= len(in_out) - 1
            self.up_modules.append(
                nn.ModuleList(
                    [
                        ConditionalResidualBlock1D(dim_out * 2, dim_in, cond_dim, kernel_size, n_groups),
                        ConditionalResidualBlock1D(dim_in, dim_in, cond_dim, kernel_size, n_groups),
                        Upsample1d(dim_in) if not is_last else nn.Identity(),
                    ]
                )
            )
        self.final_conv = nn.Sequential(
            Conv1dBlock(start_dim, start_dim, kernel_size=kernel_size),
            nn.Conv1d(start_dim, input_dim, 1),
        )

    def forward(
        self,
        sample: torch.Tensor,
        timestep,
        obs_cond: torch.Tensor,
    ):
        sample = sample.moveaxis(-1, -2)
        if not torch.is_tensor(timestep):
            timesteps = torch.tensor([timestep], dtype=torch.long, device=sample.device)
        elif torch.is_tensor(timestep) and len(timestep.shape) == 0:
            timesteps = timestep[None].to(sample.device)
        else:
            timesteps = timestep.to(sample.device)
        timesteps = timesteps.expand(sample.shape[0])

        global_cond = torch.cat([self.diffusion_step_encoder(timesteps), obs_cond], dim=-1)

        x = sample
        h = []
        for resnet, resnet2, downsample in self.down_modules:
            x = resnet(x, global_cond)
            x = resnet2(x, global_cond)
            h.append(x)
            x = downsample(x)
        for mid_module in self.mid_modules:
            x = mid_module(x, global_cond)
        for resnet, resnet2, upsample in self.up_modules:
            x = torch.cat((x, h.pop()), dim=1)
            x = resnet(x, global_cond)
            x = resnet2(x, global_cond)
            x = upsample(x)
        x = self.final_conv(x)
        return x.moveaxis(-1, -2)


class ForceAblationAgent(nn.Module):
    def __init__(self, env, args) -> None:
        super().__init__()
        self.obs_horizon = args.obs_horizon
        self.act_horizon = args.act_horizon
        self.pred_horizon = args.pred_horizon
        self.force_window = args.force_window
        args.force_design = resolve_force_design(args.force_design)
        self.design = DESIGNS[args.force_design]
        self.force_input = self.design.force_input
        self.force_encoder_kind = self.design.encoder_kind
        self.force_interaction = self.design.interaction
        self.contact_aux_loss_weight = getattr(args, "contact_aux_loss_weight", 0.1)
        self.force_dropout = float(getattr(args, "force_dropout", 0.0))
        self.force_time_mode: ForceTimeMode = getattr(args, "force_time_mode", "multi")
        if self.force_time_mode not in {"multi", "single"}:
            raise ValueError(
                "force_time_mode must be 'multi' or 'single', got "
                f"{self.force_time_mode!r}"
            )
        self.force_input_transform = getattr(args, "force_input_transform", "full6")
        self.force_aug_torque_dropout = float(
            getattr(args, "force_aug_torque_dropout", 0.0)
        )
        self.force_aug_bias_std = float(getattr(args, "force_aug_bias_std", 0.0))
        self.force_aug_scale_min = float(getattr(args, "force_aug_scale_min", 1.0))
        self.force_aug_scale_max = float(getattr(args, "force_aug_scale_max", 1.0))
        self.force_aug_noise_std = float(getattr(args, "force_aug_noise_std", 0.0))
        self.force_aug_max_delay = int(getattr(args, "force_aug_max_delay", 0))
        self.force_aug_frame_dropout = float(
            getattr(args, "force_aug_frame_dropout", 0.0)
        )
        self.force_dim = 6

        self.act_dim = env.single_action_space.shape[0]
        self.diffusion_dim = self.act_dim
        state_dim = env.single_observation_space["state"].shape[-1]
        rgb_channels = env.single_observation_space["rgb"].shape[-1]
        visual_dim = args.visual_feature_dim
        token_dim = MOE_FUSION_DIM if self.force_interaction == "token_moe" else args.force_token_dim
        self.visual_encoder = PlainConv(
            in_channels=rgb_channels,
            out_dim=visual_dim,
            pool_feature_map=True,
        )
        self.token_builder = (
            ObservationTokenBuilder(
                visual_dim,
                state_dim,
                token_dim,
                bypass_visual_projection_when_matched=True,
            )
            if self.force_interaction == "token_moe"
            else None
        )

        obs_step_dim = visual_dim + state_dim
        force_obs_step_dim = visual_dim + state_dim + token_dim
        raw_obs_cond_dim = self.obs_horizon * obs_step_dim
        if self.force_interaction in {"token_concat", "contact_gate"}:
            self.obs_cond_dim = self.obs_horizon * force_obs_step_dim
        elif self.force_interaction == "token_moe":
            self.obs_cond_dim = self.obs_horizon * token_dim
        else:
            self.obs_cond_dim = raw_obs_cond_dim

        self.force_token_encoder = ForceTokenEncoder(
            force_dim=self.force_dim,
            token_dim=token_dim,
            force_window=self.force_window,
            encoder_kind=self.force_encoder_kind,
            hidden_dim=args.force_hidden_dim,
            num_heads=args.force_attn_heads,
            position_encoding=getattr(args, "temporal_position_encoding", "learnable"),
            normalize_force=bool(getattr(args, "force_normalize", True)),
            force_clip=float(getattr(args, "force_norm_clip", 5.0)),
        )
        self.noise_pred_net = ForceConditionalUnet1D(
            input_dim=self.diffusion_dim,
            obs_cond_dim=self.obs_cond_dim,
            diffusion_step_embed_dim=args.diffusion_step_embed_dim,
            down_dims=args.unet_dims,
            n_groups=args.n_groups,
        )
        self.contact_gate = None
        if self.force_interaction == "contact_gate":
            self.contact_gate = ContactGateTokenFusion(
                token_dim,
                args.force_hidden_dim,
                self.obs_horizon,
                visual_dim=visual_dim,
            )
        self.token_moe = None
        if self.force_interaction == "token_moe":
            self.token_moe = TokenSparseMoEFusion(
                token_dim=token_dim,
                hidden_dim=args.force_hidden_dim,
                num_experts=args.force_num_experts,
                num_heads=args.force_attn_heads,
                routing=getattr(args, "moe_routing", "top-1"),
            )
        self.num_diffusion_iters = args.num_diffusion_iters
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=self.num_diffusion_iters,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=args.clip_sample,
            prediction_type="epsilon",
        )

    def set_force_normalization(
        self,
        mean: torch.Tensor,
        std: torch.Tensor,
        *,
        enabled: bool = True,
        clip: float = 5.0,
    ) -> None:
        self.force_token_encoder.set_normalization(mean, std, enabled=enabled, clip=clip)

    def _force_history_for_design(self, obs_seq: dict) -> Optional[torch.Tensor]:
        if self.force_input == "none":
            return None
        history = obs_seq["force_history"].float()
        if self.force_time_mode == "single":
            # Select before nuisance augmentation so stochastic augmentation is
            # applied once; all OH copies remain exactly identical afterwards.
            if history.ndim == 4:
                if history.shape[1] not in {1, self.obs_horizon}:
                    raise ValueError(
                        f"force_history horizon {history.shape[1]} does not match "
                        f"obs_horizon={self.obs_horizon}"
                    )
                history = history[:, -1:, :, :]
            elif history.ndim == 3:
                history = history[:, None, :, :]
            else:
                raise ValueError(
                    "force_history must be (B, obs_horizon, force_window, 6) "
                    f"or (B, force_window, 6), got {tuple(history.shape)}"
                )
            if self.training:
                history = self._augment_force_history(history)
            history = transform_force_history_torch(
                history, self.force_input_transform
            )
            return align_force_history_time(
                history, self.obs_horizon, self.force_time_mode
            )

        history = align_force_history_time(
            history, self.obs_horizon, self.force_time_mode
        )
        if self.training:
            history = self._augment_force_history(history)
        return transform_force_history_torch(history, self.force_input_transform)

    def _augment_force_history(self, history: torch.Tensor) -> torch.Tensor:
        """Apply causal, training-only wrench nuisance augmentation."""
        if not any(
            (
                self.force_aug_torque_dropout > 0,
                self.force_aug_bias_std > 0,
                self.force_aug_scale_min != 1.0,
                self.force_aug_scale_max != 1.0,
                self.force_aug_noise_std > 0,
                self.force_aug_max_delay > 0,
                self.force_aug_frame_dropout > 0,
            )
        ):
            return history

        augmented = history.clone()
        batch_size = augmented.shape[0]
        stat_shape = (1,) * (augmented.ndim - 1) + (self.force_dim,)
        raw_mean = self.force_token_encoder.force_mean.view(stat_shape).to(augmented)
        raw_std = self.force_token_encoder.force_std.view(stat_shape).to(augmented)

        max_delay = min(self.force_aug_max_delay, augmented.shape[-2] - 1)
        if max_delay > 0:
            delays = torch.randint(
                0,
                max_delay + 1,
                (batch_size,),
                device=augmented.device,
            )
            original = augmented.clone()
            for delay in range(1, max_delay + 1):
                delayed = torch.cat(
                    [
                        original[..., :1, :].expand(*original.shape[:-2], delay, self.force_dim),
                        original[..., :-delay, :],
                    ],
                    dim=-2,
                )
                sample_mask = (delays == delay).view(
                    batch_size, *([1] * (augmented.ndim - 1))
                )
                augmented = torch.where(sample_mask, delayed, augmented)

        if self.force_aug_scale_min != 1.0 or self.force_aug_scale_max != 1.0:
            scale = torch.empty(
                (batch_size, *([1] * (augmented.ndim - 1))),
                device=augmented.device,
                dtype=augmented.dtype,
            ).uniform_(self.force_aug_scale_min, self.force_aug_scale_max)
            augmented = augmented * scale

        if self.force_aug_bias_std > 0:
            bias = torch.randn(
                (batch_size, *([1] * (augmented.ndim - 2)), self.force_dim),
                device=augmented.device,
                dtype=augmented.dtype,
            )
            augmented = augmented + bias * raw_std * self.force_aug_bias_std

        if self.force_aug_noise_std > 0:
            augmented = augmented + torch.randn_like(augmented) * raw_std * self.force_aug_noise_std

        if self.force_aug_frame_dropout > 0:
            drop = torch.rand(
                augmented.shape[:-1], device=augmented.device
            ) < self.force_aug_frame_dropout
            previous = torch.cat(
                [augmented[..., :1, :], augmented[..., :-1, :]], dim=-2
            )
            augmented = torch.where(drop.unsqueeze(-1), previous, augmented)

        if self.force_aug_torque_dropout > 0:
            drop_torque = torch.rand(
                (batch_size, 1, 1, 3), device=augmented.device
            ) < self.force_aug_torque_dropout
            torque_mean = raw_mean[..., 3:].expand_as(augmented[..., 3:])
            augmented[..., 3:] = torch.where(
                drop_torque.expand_as(augmented[..., 3:]),
                torque_mean,
                augmented[..., 3:],
            )
        return augmented

    def _force_features(self, obs_seq: dict) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.force_input == "none":
            empty = obs_seq["state"].new_zeros((obs_seq["state"].shape[0], self.obs_horizon, 0))
            return empty, None
        history = self._force_history_for_design(obs_seq)
        assert history is not None
        force_feature = self.force_token_encoder.encode_sequence(history)
        if self.training and self.force_dropout > 0:
            keep_prob = 1.0 - self.force_dropout
            mask = torch.empty(
                force_feature.shape[0],
                1,
                1,
                device=force_feature.device,
                dtype=force_feature.dtype,
            ).bernoulli_(keep_prob)
            force_feature = force_feature * mask / max(keep_prob, 1e-6)
        return force_feature, force_feature

    def encode_obs(
        self,
        obs_seq: dict,
        eval_mode: bool,
        phase_id: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], dict]:
        rgb = obs_seq["rgb"].float() / 255.0
        batch_size = rgb.shape[0]
        img_seq = rgb.flatten(end_dim=1)
        visual_feature = self.visual_encoder(img_seq)
        visual_feature = visual_feature.reshape(batch_size, self.obs_horizon, visual_feature.shape[-1])
        state = obs_seq["state"].float()
        step_feature = torch.cat([visual_feature, state], dim=-1)

        raw_obs_cond = step_feature.flatten(start_dim=1)
        force_feature, force_tokens = self._force_features(obs_seq)
        extras = {}
        empty_force_cond = raw_obs_cond.new_zeros((batch_size, 0))

        if self.force_interaction == "token_concat":
            obs_cond = torch.cat([visual_feature, state, force_feature], dim=-1).flatten(start_dim=1)
            return obs_cond, empty_force_cond, force_tokens, extras

        if self.contact_gate is not None and force_feature.shape[-1] > 0:
            gated_force, contact_logit = self.contact_gate(force_feature, visual_feature)
            contact_prob = torch.sigmoid(contact_logit)
            obs_cond = torch.cat([visual_feature, state, gated_force], dim=-1).flatten(start_dim=1)
            extras["contact_prob"] = contact_prob
            extras["contact_logit"] = contact_logit
            if phase_id is not None:
                contact_target = (phase_id.to(contact_logit.device) == 2).float()
                if contact_target.ndim > 1:
                    contact_target = contact_target[..., -1]
                extras["contact_target"] = contact_target.reshape_as(contact_logit)
            return obs_cond, empty_force_cond, force_tokens, extras

        if self.token_moe is not None and force_feature.shape[-1] > 0:
            visual_tokens = self.token_builder.visual_proj(visual_feature) + self.token_builder.type_embed[0]
            state_tokens = self.token_builder.state_proj(state.float()) + self.token_builder.type_embed[1]
            force_tokens_for_moe = force_feature + self.token_builder.type_embed[2]
            per_step_tokens = torch.stack([visual_tokens, state_tokens, force_tokens_for_moe], dim=2)
            flat_tokens = per_step_tokens.reshape(batch_size * self.obs_horizon, 3, per_step_tokens.shape[-1])
            mixed_token, _, route_prob = self.token_moe(flat_tokens)
            obs_cond = mixed_token.reshape(batch_size, self.obs_horizon, -1).flatten(start_dim=1)
            extras["moe_entropy"] = (-(route_prob * (route_prob + 1e-8).log()).sum(dim=-1)).mean()
            extras["moe_top1_expert_index_mean"] = route_prob.argmax(dim=-1).float().mean()
            return obs_cond, empty_force_cond, force_tokens, extras

        obs_cond = raw_obs_cond
        return obs_cond, empty_force_cond, force_tokens, extras

    def compute_loss(
        self,
        obs_seq: dict,
        action_seq: torch.Tensor,
        phase_id: Optional[torch.Tensor] = None,
        action_loss_mask: Optional[torch.Tensor] = None,
        action_loss_weight: Optional[torch.Tensor] = None,
    ):
        batch_size = obs_seq["state"].shape[0]
        obs_cond, force_cond, force_tokens, extras = self.encode_obs(obs_seq, eval_mode=False, phase_id=phase_id)
        if action_loss_mask is None:
            valid_action_mask = action_seq.new_ones(
                (batch_size, self.pred_horizon),
                dtype=torch.bool,
            )
        else:
            expected_mask_shape = (batch_size, self.pred_horizon)
            if tuple(action_loss_mask.shape) != expected_mask_shape:
                raise ValueError(
                    "action_loss_mask must have shape "
                    f"{expected_mask_shape}, got {tuple(action_loss_mask.shape)}"
                )
            valid_action_mask = action_loss_mask.to(
                device=action_seq.device,
                dtype=torch.bool,
            )

        noise = torch.randn_like(action_seq)
        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (batch_size,),
            device=action_seq.device,
        ).long()
        noisy_action_seq = self.noise_scheduler.add_noise(action_seq, noise, timesteps)
        noise_pred = self.noise_pred_net(
            noisy_action_seq,
            timesteps,
            obs_cond=obs_cond,
        )
        action_squared_error = (
            noise_pred[..., : self.act_dim] - noise[..., : self.act_dim]
        ).square()
        if action_loss_weight is None:
            timestep_action_weight = action_squared_error.new_ones(
                (batch_size, self.pred_horizon)
            )
        else:
            if tuple(action_loss_weight.shape) == (batch_size,):
                timestep_action_weight = action_loss_weight[:, None].expand(
                    -1, self.pred_horizon
                )
            elif tuple(action_loss_weight.shape) == (batch_size, self.pred_horizon):
                timestep_action_weight = action_loss_weight
            else:
                raise ValueError(
                    "action_loss_weight must have shape "
                    f"{(batch_size,)} or {(batch_size, self.pred_horizon)}, got "
                    f"{tuple(action_loss_weight.shape)}"
                )
            timestep_action_weight = timestep_action_weight.to(
                device=action_squared_error.device,
                dtype=action_squared_error.dtype,
            )
        action_mask = (
            valid_action_mask.to(action_squared_error.dtype)
            * timestep_action_weight
        ).unsqueeze(-1)
        valid_action_elements = action_mask.sum() * self.act_dim
        action_loss = (action_squared_error * action_mask).sum() / (
            valid_action_elements.clamp_min(1.0)
        )
        total_loss = action_loss
        logs = {
            "action_loss": action_loss.detach(),
            "action_valid_fraction": valid_action_mask.float().mean().detach(),
            "action_loss_weight_mean": timestep_action_weight.mean().detach(),
        }
        if "contact_target" in extras:
            contact_loss = F.binary_cross_entropy_with_logits(extras["contact_logit"], extras["contact_target"])
            total_loss = total_loss + self.contact_aux_loss_weight * contact_loss
            logs["contact_loss"] = contact_loss.detach()
            logs["contact_prob"] = extras["contact_prob"].mean().detach()
        if "moe_entropy" in extras:
            logs["moe_entropy"] = extras["moe_entropy"].detach()
        if "moe_top1_expert_index_mean" in extras:
            logs["moe_top1_expert_index_mean"] = extras["moe_top1_expert_index_mean"].detach()
        logs["total_loss"] = total_loss.detach()
        return total_loss, logs

    def get_action(self, obs_seq: dict) -> torch.Tensor:
        with torch.no_grad():
            obs_in = {**obs_seq, "rgb": obs_seq["rgb"].permute(0, 1, 4, 2, 3)}
            obs_cond, force_cond, force_tokens, _ = self.encode_obs(obs_in, eval_mode=True)
            noisy_action_seq = torch.randn(
                (obs_seq["state"].shape[0], self.pred_horizon, self.diffusion_dim),
                device=obs_seq["state"].device,
            )
            for k in self.noise_scheduler.timesteps:
                noise_pred = self.noise_pred_net(
                    noisy_action_seq,
                    k,
                    obs_cond=obs_cond,
                )
                noisy_action_seq = self.noise_scheduler.step(
                    model_output=noise_pred,
                    timestep=k,
                    sample=noisy_action_seq,
                ).prev_sample
        # Observations and actions are aligned at the same decision step.
        return noisy_action_seq[:, : self.act_horizon, : self.act_dim]
