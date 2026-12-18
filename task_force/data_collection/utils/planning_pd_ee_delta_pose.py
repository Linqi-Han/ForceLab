# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Portions adapted from ManiSkill (https://github.com/haosulab/ManiSkill), Apache-2.0 License.

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_DC_DIR = _Path(__file__).resolve().parent
_REPO_ROOT = _DC_DIR.parents[2]
_UTILS_DIR = _DC_DIR
for _p in (_REPO_ROOT, _REPO_ROOT / "ManiSkill", _UTILS_DIR):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))


from typing import Any, Callable

import numpy as np
import sapien
import torch

from mani_skill.agents.controllers import PDEEPoseController
from mani_skill.trajectory.utils.actions.conversion import delta_pose_to_pd_ee_delta


class JointTargetToEEDeltaPose:

    def __init__(self, joint_target_provider: Callable[..., Any]) -> None:
        self.joint_target_provider = joint_target_provider
        self.pin_model = None
        self.move_group_link_id = None
        self.arm_controller = None
        self.clip_position_steps = 0
        self.clip_rotation_steps = 0
        self.steps = 0

    def _initialize(self, base_env: Any) -> None:
        controller = base_env.agent.controller
        if "arm" not in controller.controllers or "gripper" not in controller.controllers:
            raise RuntimeError("Panda CombinedController must expose arm and gripper controllers")
        arm_controller = controller.controllers["arm"]
        if not isinstance(arm_controller, PDEEPoseController):
            raise TypeError(
                "pd_ee_delta_pose adapter requires PDEEPoseController, got "
                f"{type(arm_controller).__name__}"
            )
        if not arm_controller.config.use_delta or not arm_controller.config.normalize_action:
            raise RuntimeError("EE pose controller must use normalized delta actions")
        if arm_controller.config.frame != "root_translation:root_aligned_body_rotation":
            raise RuntimeError(f"Unsupported EE controller frame: {arm_controller.config.frame}")
        planning_solver = getattr(self.joint_target_provider, "planner", None)
        mplib_planner = getattr(planning_solver, "planner", None)
        if mplib_planner is None:
            raise RuntimeError(
                "The wrapped expert must initialize PandaArmMotionPlanningSolver "
                "before its first joint target is converted"
            )
        self.arm_controller = arm_controller
        self.pin_model = mplib_planner.pinocchio_model
        self.move_group_link_id = int(mplib_planner.move_group_link_id)


    @staticmethod
    def _numpy_action(action: Any) -> np.ndarray:
        if torch.is_tensor(action):
            action = action.detach().cpu().numpy()
        action = np.asarray(action, dtype=np.float32)
        if action.ndim == 2:
            if action.shape[0] != 1:
                raise ValueError(f"Expected one environment action, got {action.shape}")
            action = action[0]
        if action.shape != (8,):
            raise ValueError(
                "Joint-target planning provider must return 7 arm joints + gripper; "
                f"got {action.shape}"
            )
        if not np.isfinite(action).all():
            raise ValueError("Planning action contains NaN or Inf")
        return action

    def __call__(self, base_env: Any, info: dict[str, Any], step: int) -> np.ndarray:
        joint_action = self._numpy_action(
            self.joint_target_provider(base_env, info, step)
        )
        direct_ee = getattr(
            self.joint_target_provider, "_direct_ee_action", None
        )
        if direct_ee is not None:
            self.joint_target_provider._direct_ee_action = None
            direct_ee = np.asarray(direct_ee, dtype=np.float32).reshape(7)
            if not np.isfinite(direct_ee).all() or np.max(np.abs(direct_ee)) > 1.0:
                raise ValueError("invalid direct normalized EE action override")
            self.steps += 1
            return direct_ee[None]
        if self.arm_controller is None:
            self._initialize(base_env)
        assert self.arm_controller is not None
        assert self.pin_model is not None
        assert self.move_group_link_id is not None
        articulation = self.arm_controller.articulation
        full_qpos = articulation.get_qpos().detach().cpu().numpy()[0].copy()
        self.pin_model.compute_forward_kinematics(full_qpos)
        current_pose7 = np.asarray(
            self.pin_model.get_link_pose(self.move_group_link_id), dtype=np.float64
        )
        fk_current = sapien.Pose(current_pose7[:3], current_pose7[3:])
        full_qpos[self.arm_controller.active_joint_indices.detach().cpu().numpy()] = joint_action[:7]
        self.pin_model.compute_forward_kinematics(full_qpos)

        target_pose7 = np.asarray(
            self.pin_model.get_link_pose(self.move_group_link_id), dtype=np.float64
        )
        current_tcp = self.arm_controller.ee_link.pose.sp
        target_tcp = current_tcp * fk_current.inv() * sapien.Pose(
            target_pose7[:3], target_pose7[3:]
        )
        root_inv = articulation.pose.sp.inv()
        current_tcp_at_base = root_inv * current_tcp
        target_tcp_at_base = root_inv * target_tcp
        delta_position = target_tcp_at_base.p - current_tcp_at_base.p

        delta_quaternion = (current_tcp_at_base * target_tcp_at_base.inv()).q
        delta_pose = sapien.Pose(
            delta_position,
            delta_quaternion,
        )
        arm_action = np.asarray(
            delta_pose_to_pd_ee_delta(self.arm_controller, delta_pose),
            dtype=np.float32,
        )

        if np.max(np.abs(arm_action[:3])) > 1.0:
            self.clip_position_steps += 1
            arm_action[:3] = np.clip(arm_action[:3], -1.0, 1.0)
        rotation_norm = float(np.linalg.norm(arm_action[3:]))
        if rotation_norm > 1.0:
            self.clip_rotation_steps += 1
            arm_action[3:] /= rotation_norm
        self.steps += 1
        return np.concatenate([arm_action, joint_action[-1:]]).astype(np.float32)[None]


def adapt_action_provider(provider: Callable[..., Any], control_mode: str):

    if control_mode == "pd_joint_pos":
        return provider
    if control_mode == "pd_ee_delta_pose":
        return JointTargetToEEDeltaPose(provider)
    raise ValueError(f"Unsupported planning control mode: {control_mode}")
