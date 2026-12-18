# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Encode a causal force/torque history as clean DiT condition tokens."""

import torch
from torch import nn
import torch.nn.functional as F


class ForceEncoder(nn.Module):
    def __init__(
        self,
        force_dim: int,
        hidden_dim: int,
        output_dim: int,
        history_length: int = 1,
        num_tokens: int = 1,
        encoder_type: str = "mlp",
    ):
        super().__init__()
        for name, value in {
            "force_dim": force_dim,
            "hidden_dim": hidden_dim,
            "output_dim": output_dim,
            "history_length": history_length,
            "num_tokens": num_tokens,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"Force encoder {name} must be a positive integer")
        if encoder_type not in ("mlp", "temporal_conv", "transformer"):
            raise ValueError(
                f"Unsupported force encoder_type {encoder_type!r}; "
                "expected 'mlp', 'temporal_conv', or 'transformer'"
            )
        self.force_dim = force_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.history_length = history_length
        self.num_tokens = num_tokens
        self.encoder_type = encoder_type

        if encoder_type == "mlp":
            self.layer1 = nn.Linear(history_length * force_dim, hidden_dim)
            self.layer2 = nn.Linear(hidden_dim, num_tokens * output_dim)
        elif encoder_type == "temporal_conv":
            self.conv1 = nn.Conv1d(force_dim, hidden_dim, kernel_size=3, padding=1)
            self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
            self.output_projection = nn.Linear(history_length * hidden_dim, num_tokens * output_dim)
        else:
            self.input_projection = nn.Linear(force_dim, hidden_dim)
            self.position_embedding = nn.Parameter(torch.empty(1, history_length, hidden_dim))
            nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=1,
                dim_feedforward=2 * hidden_dim,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.temporal_transformer = nn.TransformerEncoder(
                layer, num_layers=1, enable_nested_tensor=False
            )
            self.output_projection = nn.Linear(history_length * hidden_dim, num_tokens * output_dim)

    def reset_parameters(self) -> None:
        """Initialize only this new branch after loading a checkpoint without force weights."""
        if self.encoder_type == "mlp":
            self.layer1.reset_parameters()
            self.layer2.reset_parameters()
        elif self.encoder_type == "temporal_conv":
            self.conv1.reset_parameters()
            self.conv2.reset_parameters()
            self.output_projection.reset_parameters()
        else:
            self.input_projection.reset_parameters()
            nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)
            for layer in self.temporal_transformer.layers:
                # MultiheadAttention has a packed QKV parameter that is not an
                # nn.Linear child. Reset it explicitly as well as out_proj.
                layer.self_attn.out_proj.reset_parameters()
                layer.self_attn._reset_parameters()
                layer.linear1.reset_parameters()
                layer.linear2.reset_parameters()
                layer.norm1.reset_parameters()
                layer.norm2.reset_parameters()
            self.output_projection.reset_parameters()

    def forward(self, force: torch.Tensor) -> torch.Tensor:
        expected = (self.history_length, self.force_dim)
        if (
            not isinstance(force, torch.Tensor)
            or force.ndim != 3
            or tuple(force.shape[1:]) != expected
        ):
            actual = tuple(force.shape) if isinstance(force, torch.Tensor) else type(force).__name__
            raise ValueError(
                f"force must have shape [B, {expected[0]}, {expected[1]}]; got {actual}"
            )
        if not force.is_floating_point() or not torch.isfinite(force).all():
            raise ValueError("force must contain finite floating-point normalized observations")
        batch_size = force.shape[0]
        if self.encoder_type == "mlp":
            hidden = force.reshape(batch_size, 1, self.history_length * self.force_dim)
            encoded = self.layer2(F.silu(self.layer1(hidden)))
        elif self.encoder_type == "temporal_conv":
            hidden = F.silu(self.conv1(force.transpose(1, 2)))
            hidden = F.silu(self.conv2(hidden)).transpose(1, 2)
            encoded = self.output_projection(hidden.reshape(batch_size, -1))
        else:
            hidden = self.input_projection(force) + self.position_embedding
            hidden = self.temporal_transformer(hidden)
            encoded = self.output_projection(hidden.reshape(batch_size, -1))
        return encoded.reshape(batch_size, self.num_tokens, self.output_dim)
