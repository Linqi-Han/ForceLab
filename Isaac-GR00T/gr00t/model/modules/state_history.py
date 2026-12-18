# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Expand a strictly loaded single-frame state projector without discarding weights."""

import torch
from torch import nn


def expand_state_history(model, target_length):
    source_length = model.config.state_history_length
    if source_length == target_length:
        return
    if source_length != 1 or target_length < 2:
        raise ValueError(f"Unsupported state history migration {source_length} -> {target_length}")
    layer = model.action_head.state_encoder.layer1
    weight = layer.W
    dim = model.config.max_state_dim
    if weight.shape[1] != dim or weight.is_meta:
        raise ValueError("State history migration requires fully loaded single-frame weights")
    # Inputs are oldest first. Initially preserve the original current-frame map.
    expanded = weight.new_zeros(weight.shape[0], dim * target_length, weight.shape[2])
    expanded[:, -dim:] = weight.detach()
    layer.W = nn.Parameter(expanded, requires_grad=weight.requires_grad)
    model.config.state_history_length = target_length
    model.action_head.config.state_history_length = target_length
    model.config.state_history_initialization = "current_frame_copy_past_zero"
