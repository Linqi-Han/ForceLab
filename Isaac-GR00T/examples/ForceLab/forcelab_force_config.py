# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)


forcelab_force_modality_config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["base_camera"]),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=["joint_position", "joint_velocity", "wrench"],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(40)),
        modality_keys=["eef_delta", "gripper"],
        action_configs=[
            ActionConfig(
                # The stored EEF command is already a delta: do not subtract state.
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
        delta_indices=[0], modality_keys=["annotation.human.task_description"]
    ),
}

register_modality_config(
    forcelab_force_modality_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT
)
