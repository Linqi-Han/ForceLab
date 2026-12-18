# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Canonical 8-task ForceLab specifications for GR00T N1.7 conversion, training, and evaluation."""
from __future__ import annotations

TASKS: dict[str, dict[str, object]] = {
    "can_uprighting": {
        "display_name": "Can Uprighting",
        "dataset": "can_uprighting",
        "env_id": "CanUprighting",
        "registration_module": "task_force.envs.can_uprighting",
        "max_episode_steps": 420,
        "execution_horizon": 5,
        "prompt": "Extract the horizontal can gently from the compliant cradle, lift it upright with the grasped end facing up without damage, and hold it stable above the table.",
    },
    "occluded_grasping": {
        "display_name": "Occluded Grasping",
        "dataset": "occluded_grasping",
        "env_id": "OccludedGrasping",
        "registration_module": "task_force.envs.occluded_grasping",
        "max_episode_steps": 400,
        "execution_horizon": 2,
        "prompt": "Find the occluded red cube by vision and touch, grasp it, move it to the green goal, release it, and hold still.",
    },
    "stamping": {
        "display_name": "Stamping",
        "dataset": "stamping",
        "env_id": "Stamping",
        "registration_module": "task_force.envs.stamping",
        "max_episode_steps": 240,
        "execution_horizon": 10,
        "prompt": "Keep holding the red stamp, align its face flat on the paper, press steadily until the mark is made without sliding, then lift and hold still.",
    },
    "weight_sorting": {
        "display_name": "Weight Sorting",
        "dataset": "weight_sorting",
        "env_id": "WeightSorting",
        "registration_module": "task_force.envs.weight_sorting",
        "max_episode_steps": 340,
        "execution_horizon": 5,
        "prompt": "Weigh the visually identical peg through interaction, then place light pegs on green and heavy pegs on red.",
    },
    "cylindrical_peg_insertion": {
        "display_name": "Cylindrical Peg Insertion",
        "dataset": "cylindrical_peg_insertion",
        "env_id": "CylindricalPegInsertion",
        "registration_module": "task_force.envs.cylindrical_peg_insertion",
        "max_episode_steps": 240,
        "execution_horizon": 2,
        "prompt": "Grasp the peg, precisely align it with the socket, insert it fully without jamming, and hold the robot still.",
    },
    "usb_insertion": {
        "display_name": "USB Insertion",
        "dataset": "usb_insertion",
        "env_id": "USBInsertion",
        "registration_module": "task_force.envs.usb_insertion",
        "max_episode_steps": 320,
        "execution_horizon": 1,
        "prompt": "Keep the USB plug gently grasped, align it with the recessed compliant carrier, insert it fully without overload, and hold it seated and still.",
    },
    "planar_erasing": {
        "display_name": "Planar Erasing",
        "dataset": "planar_erasing",
        "env_id": "PlanarErasing",
        "registration_module": "task_force.envs.planar_erasing",
        "max_episode_steps": 300,
        "execution_horizon": 1,
        "prompt": "Keep the mounted eraser flat on the moving compliant planar surface, sweep all marked lines with controlled contact force until they are erased, then hold still.",
    },
    "curved_surface_erasing": {
        "display_name": "Curved-Surface Erasing",
        "dataset": "curved_surface_erasing",
        "env_id": "CurvedSurfaceErasing",
        "registration_module": "task_force.envs.curved_surface_erasing",
        "max_episode_steps": 300,
        "execution_horizon": 1,
        "prompt": "Grasp the eraser, keep it flat on the curved surface, sweep the marked strip with controlled contact force until it is erased, then lift and hold still.",
    },
}

TASK_ALIASES: dict[str, str] = {
    **{k: k for k in TASKS},
    "canuprighting": "can_uprighting",
    "occludedgrasping": "occluded_grasping",
    "stamping": "stamping",
    "weightsorting": "weight_sorting",
    "cylindricalpeginsertion": "cylindrical_peg_insertion",
    "usbinsertion": "usb_insertion",
    "planarerasing": "planar_erasing",
    "curvedsurfaceerasing": "curved_surface_erasing",
}

ARCHITECTURE_ALIASES: dict[str, str] = {
    "no_force": "no_force",
    "noforce": "no_force",
    "no-force": "no_force",
    "multi_step_moe": "multi_step_moe",
    "moe": "multi_step_moe",
    "force-moe": "multi_step_moe",
    "force_moe": "multi_step_moe",
}


def normalize_task_name(name: str) -> str:
    key = TASK_ALIASES.get(name.strip()) or TASK_ALIASES.get(name.strip().lower().replace("-", "_"))
    if key is None:
        raise ValueError(f"Unknown ForceLab task {name!r}; expected one of {list(TASKS)}")
    return key


def normalize_architecture_name(name: str) -> str:
    key = ARCHITECTURE_ALIASES.get(name.strip().lower())
    if key is None:
        raise ValueError(f"Unknown architecture {name!r}; expected 'no_force' or 'multi_step_moe'")
    return key


DEFAULT_EXECUTION_HORIZONS: dict[str, int] = {
    key: int(spec["execution_horizon"]) for key, spec in TASKS.items()
}
