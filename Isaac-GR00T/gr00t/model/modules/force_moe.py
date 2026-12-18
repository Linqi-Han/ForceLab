# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cross-modal force-aware Mixture-of-Experts encoder for GR00T N1.7."""

import torch
from torch import nn

from gr00t.model.modules.force_encoder import ForceEncoder


class ForceMoEEncoder(ForceEncoder):
    """Encode causal force history and fuse VL, state, and force into a DiT prefix token.

    Supports sparse top-1 expert routing (``routing="top-1"``) and dense
    softmax-weighted expert routing (``routing="soft"``), evaluating all experts
    so every expert remains active in the distributed computation graph.
    """

    def __init__(
        self,
        *,
        backbone_dim,
        num_experts=4,
        attention_heads=4,
        fusion_width=256,
        expert_hidden_dim=256,
        routing="top-1",
        **kwargs,
    ):
        super().__init__(**kwargs)
        if fusion_width % attention_heads:
            raise ValueError("fusion_width must be divisible by attention_heads")
        if routing not in ("top-1", "soft"):
            raise ValueError("ForceMoEEncoder routing must be 'top-1' or 'soft'")
        self.num_experts = num_experts
        self.attention_heads = attention_heads
        self.fusion_width = fusion_width
        self.expert_hidden_dim = expert_hidden_dim
        self.routing = routing
        width = fusion_width
        self.vl_projection = nn.Linear(backbone_dim, width)
        self.state_projection = nn.Linear(self.output_dim, width)
        self.force_projection = nn.Linear(self.output_dim, width)
        self.type_embedding = nn.Parameter(torch.zeros(3, width))
        self.fusion_attention = nn.TransformerEncoderLayer(
            width,
            attention_heads,
            dim_feedforward=expert_hidden_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.router = nn.Linear(width, num_experts)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(width, expert_hidden_dim),
                    nn.ReLU(),
                    nn.Linear(expert_hidden_dim, width),
                )
                for _ in range(num_experts)
            ]
        )
        self.fusion_norm = nn.LayerNorm(width)
        self.pool = nn.Linear(width, 1)
        self.output_projection_moe = nn.Linear(width, self.output_dim)

    def reset_parameters(self):
        super().reset_parameters()
        # Explicitly cover packed QKV and standalone parameters after HF meta loading.
        for name in (
            "vl_projection",
            "state_projection",
            "force_projection",
            "router",
            "fusion_norm",
            "pool",
            "output_projection_moe",
        ):
            getattr(self, name).reset_parameters()
        nn.init.zeros_(self.type_embedding)
        layer = self.fusion_attention
        layer.self_attn._reset_parameters()
        layer.self_attn.out_proj.reset_parameters()
        for name in ("linear1", "linear2", "norm1", "norm2"):
            getattr(layer, name).reset_parameters()
        for expert in self.experts:
            expert[0].reset_parameters()
            expert[2].reset_parameters()

    def fuse(self, visual_language, state, force, attention_mask):
        if attention_mask.shape != visual_language.shape[:2]:
            raise ValueError("MoE requires a [B,L] backbone attention mask")
        valid = attention_mask.to(device=visual_language.device, dtype=torch.bool)
        if not valid.any(dim=1).all():
            raise ValueError("MoE requires at least one valid VL token per sample")
        # Summarize valid VL tokens; original full VL context remains in the DiT.
        visual = visual_language.masked_fill(~valid.unsqueeze(-1), 0).sum(dim=1)
        visual = visual / valid.sum(dim=1, keepdim=True).to(visual.dtype)
        tokens = (
            torch.stack(
                (
                    self.vl_projection(visual),
                    self.state_projection(state.mean(dim=1)),
                    self.force_projection(force.mean(dim=1)),
                ),
                dim=1,
            )
            + self.type_embedding
        )
        encoded = self.fusion_attention(tokens)
        probabilities = self.router(encoded).float().softmax(dim=-1)
        outputs = torch.stack([expert(encoded) for expert in self.experts], dim=2)
        if self.routing == "soft":
            # Dense softmax-weighted expert aggregation.
            mixed = (probabilities.to(encoded.dtype).unsqueeze(-1) * outputs).sum(dim=2)
            fused = self.fusion_norm(encoded + mixed)
        else:
            # Sparse top-1 token expert routing.
            selected_index = probabilities.argmax(dim=-1, keepdim=True)
            selected = outputs.gather(
                2, selected_index.unsqueeze(-1).expand(-1, -1, 1, encoded.shape[-1])
            ).squeeze(2)
            weight = probabilities.gather(-1, selected_index).to(encoded.dtype)
            fused = self.fusion_norm(encoded + weight * selected)
        pooled = (self.pool(fused).float().softmax(dim=1).to(fused.dtype) * fused).sum(
            dim=1, keepdim=True
        )
        return self.output_projection_moe(pooled)
