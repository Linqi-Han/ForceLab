# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GR00T N1.7 modality contract for ForceLab 18-D proprioceptive state data."""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)


forcelab_modality_config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["base_camera"]),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=["joint_position", "joint_velocity"],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(40)),
        modality_keys=["eef_delta", "gripper"],
        action_configs=[
            ActionConfig(
                # The stored command is already a Cartesian delta. ABSOLUTE here
                # means "do not subtract state again" in GR00T's processor.
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.EEF,
                format=ActionFormat.XYZ_ROTVEC,
            ),
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.task_description"],
    ),
}

register_modality_config(
    forcelab_modality_config,
    embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
)
