# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Portions adapted from ManiSkill (https://github.com/haosulab/ManiSkill), Apache-2.0 License.

from __future__ import annotations

import math
from typing import Any, Union

import numpy as np
import sapien
import sapien.render
import torch
from transforms3d.euler import euler2quat

import mani_skill.envs.utils.randomization as randomization
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.geometry import rotation_conversions
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose

from .base_env import ForceLabTableBaseEnv

ENV_ID = "Stamping"


@register_env(ENV_ID, max_episode_steps=240, asset_download_ids=["ReplicaCAD"])
class StampingEnv(ForceLabTableBaseEnv):

    paper_half_size = (0.105, 0.074, 0.0008)
    stamp_face_half_size = (0.0045, 0.019, 0.017)
    stamp_handle_radius = 0.0075
    stamp_handle_half_length = 0.011
    stamp_mass = 0.08
    stamp_handle_static_friction = 1.0
    stamp_handle_dynamic_friction = 0.7
    stamp_restitution = 0.0
    paper_static_friction = 0.8
    paper_dynamic_friction = 0.5
    print_half_size = (0.019, 0.017, 0.00035)

    paper_local_xy = (0.10, 0.10)
    paper_local_xy_half_range = (0.08, 0.06)

    press_force_min = 4.0
    press_force_target = 12.0
    press_force_target_tolerance = 3.0
    press_force_progress_start = 0.35
    reward_press_force_soft_max = 45.0
    reward_press_failure_threshold = 200.0
    lift_height_min = 0.03
    lift_height_target = 0.05
    lift_height_max = 0.07
    lift_height_sigma = 0.015
    press_contact_hold_required = 10
    contact_height_thresh = 0.0035
    stamp_face_corner_gap_thresh = 0.0018
    stamp_face_corner_penetration_tolerance = 0.008
    stamp_face_corner_span_thresh = 0.0030
    stamp_face_contact_ratio_required = 1.0
    press_axis_align_thresh = np.deg2rad(5.0)
    stamp_yaw_align_thresh = np.deg2rad(5.0)
    press_axis_print_thresh = np.deg2rad(5.0)
    stamp_yaw_print_thresh = np.deg2rad(12.0)
    stamp_static_ang_vel_thresh = 1.5
    stamp_print_ang_vel_thresh = 4.0
    stamp_tangent_speed_thresh = 0.035
    stamp_stable_tangent_speed_thresh = 0.055
    stamp_tangent_speed_soft_limit = 0.16
    stamp_press_center_drift_thresh = 0.0025
    stamp_press_center_drift_soft_limit = 0.008
    stamp_xy_success_thresh = 0.022
    stamp_xy_print_thresh = 0.040
    reward_press_xy_contact_gate_thresh = 0.032
    print_contact_hold_required = 8
    print_success_threshold = 1.0
    task_grasp_handle_dist_thresh = 0.035
    task_grasp_closed_width = 0.018
    robot_static_thresh = 0.25
    _reward_normalize_scale = 100.0
    stamp_init_lift_height = 0.075
    stamp_init_joint1_delta = 0.15
    preprint_max_lift_height = 0.055
    preprint_xy_soft_limit = 0.12
    preprint_xy_hard_limit = 0.28
    preprint_lift_soft_limit = 0.12
    preprint_lift_hard_limit = 0.24
    stamp_linear_speed_soft_limit = 0.35
    guided_press_ang_speed_thresh = 1.5
    guided_press_linear_speed_thresh = 0.18
    guided_press_stable_ang_speed_thresh = 1.2
    guided_approach_xy_thresh = 0.028
    guided_approach_height_margin = 0.006
    guided_approach_gain_z = 8.0
    guided_approach_action_clip = 0.30
    guided_press_xy_thresh = 0.028
    reward_press_xy_gate_thresh = 0.055
    reward_press_xy_full_thresh = 0.022
    reward_press_z_coarse_decay = 70.0
    reward_press_z_fine_sigma = 0.010
    reward_press_z_gate_start = 0.032
    reward_press_z_gate_full = 0.0015
    guided_press_lift_margin = 0.002
    guided_press_action_z = -0.65
    guided_lift_action_z = 0.60
    post_print_camera_clearance_start = 0.010
    post_print_camera_clearance_target = 0.055

    def __init__(
        self,
        *args,
        robot_init_qpos_noise: float = 0.01,
        keep_gripper_gently_closed: bool = False,
        grasp_hold_width: float = 0.0060,
        planning_force_challenge: bool = True,
        planning_force_min_n: float = 8.0,
        planning_force_max_n: float = 12.0,
        planning_print_hold_steps: int = 12,
        planning_post_print_hold_steps: int = 8,
        planning_terminal_hold_steps: int = 8,
        planning_overforce_fail_n: float = 28.0,
        planning_paper_height_jitter_m: float = 0.0035,
        **kwargs,
    ):
        self.keep_gripper_gently_closed = bool(keep_gripper_gently_closed)
        self.grasp_hold_width = float(grasp_hold_width)
        self.planning_force_challenge = bool(planning_force_challenge)
        self.planning_force_min_n = float(planning_force_min_n)
        self.planning_force_max_n = float(planning_force_max_n)
        self.planning_print_hold_steps = int(planning_print_hold_steps)
        self.planning_post_print_hold_steps = int(planning_post_print_hold_steps)
        self.planning_terminal_hold_steps = int(planning_terminal_hold_steps)
        self.planning_overforce_fail_n = float(planning_overforce_fail_n)
        self.planning_paper_height_jitter_m = float(planning_paper_height_jitter_m)
        if not 0.0 < self.planning_force_min_n < self.planning_force_max_n:
            raise ValueError("planning force window must satisfy 0 < min < max")
        if min(
            self.planning_print_hold_steps,
            self.planning_post_print_hold_steps,
            self.planning_terminal_hold_steps,
        ) <= 0:
            raise ValueError("planning hold requirements must be positive")
        if self.planning_overforce_fail_n <= self.planning_force_max_n:
            raise ValueError("planning overforce failure threshold must exceed force max")
        if self.planning_paper_height_jitter_m < 0.0:
            raise ValueError("planning paper-height jitter must be non-negative")
        self.robot_init_qpos_noise_episode = float(robot_init_qpos_noise)
        kwargs.pop("keep_gripper_gently_closed", None)
        kwargs.pop("grasp_hold_width", None)
        super().__init__(*args, robot_init_qpos_noise=self.robot_init_qpos_noise_episode, **kwargs)

    def _table_local_to_world_batch(
        self, lx: torch.Tensor, ly: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = float(np.cos(float(self.table_yaw)))
        s = float(np.sin(float(self.table_yaw)))
        cx = float(self.table_xy[0])
        cy = float(self.table_xy[1])
        wx = cx + c * lx - s * ly
        wy = cy + s * lx + c * ly
        return wx, wy

    def _x_axis_vertical_quat_batch(self, b: int) -> torch.Tensor:
        q = np.asarray(euler2quat(0.0, -math.pi / 2.0, 0.0), dtype=np.float32)
        return torch.tensor(q, device=self.device, dtype=torch.float32).unsqueeze(0).repeat(b, 1)

    @staticmethod
    def _normalized_panda_gripper_action(finger_qpos_target: float) -> float:
        low, high = -0.01, 0.04
        cmd = float(np.clip(finger_qpos_target, low, high))
        mid = 0.5 * (low + high)
        half_span = 0.5 * (high - low)
        return float(np.clip((cmd - mid) / half_span, -1.0, 1.0))

    def _gripper_action_indices(self) -> tuple[int, int]:
        ctrl = getattr(self.agent, "controller", None)
        m = getattr(ctrl, "action_mapping", None)
        if isinstance(m, dict) and "gripper" in m:
            s, e = m["gripper"]
            return (int(s), int(e))
        adim = 0
        shp = getattr(ctrl, "single_action_space", None)
        if shp is not None and hasattr(shp, "shape"):
            adim = int(np.prod(shp.shape))
        if adim == 7:
            return (6, 7)
        if adim == 8:
            return (7, 8)
        return (6, 7)

    def _sync_gpu_after_robot_state_update(self):
        if getattr(self, "gpu_sim_enabled", False):
            self.scene._gpu_apply_all()
            self.scene.px.gpu_update_articulation_kinematics()
            self.scene._gpu_fetch_all()

    def _reset_controller_targets(self):
        ctrl = getattr(self.agent, "controller", None)
        if ctrl is not None and hasattr(ctrl, "reset"):
            ctrl.reset()

    def _place_stamp_in_gripper_once(self, env_idx: torch.Tensor | None = None):
        if env_idx is None:
            env_idx = torch.arange(self.num_envs, device=self.device)
        if int(env_idx.shape[0]) == 0:
            return
        stamp_quat = self._x_axis_vertical_quat_batch(self.num_envs)
        stamp_axis_world = rotation_conversions.quaternion_to_matrix(stamp_quat)[:, :, 0]
        pad_mid = 0.5 * (self.agent.finger1pad_link.pose.p + self.agent.finger2pad_link.pose.p)
        p_keep = self.stamp.pose.p.clone()
        q_keep = self.stamp.pose.q.clone()
        p_keep[env_idx] = pad_mid[env_idx] - stamp_axis_world[env_idx] * float(self.stamp_handle_half_length)
        q_keep[env_idx] = stamp_quat[env_idx]
        self.stamp.set_pose(Pose.create_from_pq(p=p_keep[env_idx], q=q_keep[env_idx]))

    @property
    def _default_sensor_configs(self):
        tx, ty = self._offset_world(*self.paper_local_xy)
        pose = sapien_utils.look_at(
            eye=[tx + 0.40, ty - 0.36, self.table_height + 0.55],
            target=[tx, ty, self.table_height + 0.035],
        )
        return [CameraConfig("base_camera", pose, 224, 224, 0.65, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        tx, ty = self._offset_world(*self.paper_local_xy)
        pose = sapien_utils.look_at(
            eye=[tx + 0.40, ty - 0.36, self.table_height + 0.55],
            target=[tx, ty, self.table_height + 0.035],
        )
        return CameraConfig("render_camera", pose, 1024, 768, 0.65, 0.01, 100)

    def _build_stamp_actor(self):
        builder = self.scene.create_actor_builder()
        builder.set_initial_pose(sapien.Pose([100.0, 100.0, 100.0]))

        red_mat = sapien.render.RenderMaterial(base_color=[0.72, 0.08, 0.07, 1.0])
        red_mat.set_roughness(0.55)
        red_mat.set_specular(0.18)

        dark_red_mat = sapien.render.RenderMaterial(base_color=[0.55, 0.05, 0.05, 1.0])
        dark_red_mat.set_roughness(0.65)
        dark_red_mat.set_specular(0.12)

        face_x = float(self.stamp_face_half_size[0])
        face_y = float(self.stamp_face_half_size[1])
        face_z = float(self.stamp_face_half_size[2])
        handle_half = float(self.stamp_handle_half_length)
        handle_radius = float(self.stamp_handle_radius)
        face_volume = 8.0 * face_x * face_y * face_z
        handle_volume = math.pi * handle_radius * handle_radius * (2.0 * handle_half)
        stamp_density = float(self.stamp_mass) / (face_volume + handle_volume)
        stamp_material = sapien.pysapien.physx.PhysxMaterial(
            static_friction=float(self.stamp_handle_static_friction),
            dynamic_friction=float(self.stamp_handle_dynamic_friction),
            restitution=float(self.stamp_restitution),
        )

        handle_center_x = handle_half
        face_center_x = -face_x

        builder.add_box_collision(
            pose=sapien.Pose([face_center_x, 0.0, 0.0]),
            half_size=[face_x, face_y, face_z],
            density=stamp_density,
            material=stamp_material,
        )
        builder.add_box_visual(
            pose=sapien.Pose([face_center_x, 0.0, 0.0]),
            half_size=[face_x, face_y, face_z],
            material=red_mat,
        )
        builder.add_cylinder_collision(
            pose=sapien.Pose([handle_center_x, 0.0, 0.0]),
            radius=handle_radius,
            half_length=handle_half,
            density=stamp_density,
            material=stamp_material,
        )
        builder.add_cylinder_visual(
            pose=sapien.Pose([handle_center_x, 0.0, 0.0]),
            radius=handle_radius,
            half_length=handle_half,
            material=dark_red_mat,
        )
        stamp = builder.build("stamp")
        try:
            stamp.set_mass(float(self.stamp_mass))
        except Exception:
            pass
        return stamp

    def _build_paper(self):
        px, py = self._offset_world(*self.paper_local_xy)
        builder = self.scene.create_actor_builder()
        paper_material = sapien.pysapien.physx.PhysxMaterial(
            static_friction=float(self.paper_static_friction),
            dynamic_friction=float(self.paper_dynamic_friction),
            restitution=0.0,
        )
        paper_render_material = sapien.render.RenderMaterial(base_color=[0.97, 0.96, 0.94, 1.0])
        paper_render_material.set_roughness(0.9)
        paper_render_material.set_specular(0.02)
        builder.add_box_collision(
            half_size=list(self.paper_half_size),
            material=paper_material,
        )
        builder.add_box_visual(
            half_size=list(self.paper_half_size),
            material=paper_render_material,
        )
        builder.set_initial_pose(
            sapien.Pose(
                p=[px, py, self.table_height + self.paper_half_size[2]],
                q=self._table_yaw_quat(),
            )
        )
        return builder.build_kinematic("stamp_paper")

    def _build_print_mark(self):
        builder = self.scene.create_actor_builder()
        builder.set_initial_pose(sapien.Pose([120.0, 120.0, 120.0]))
        mark_mat = sapien.render.RenderMaterial(base_color=[0.76, 0.10, 0.08, 1.0])
        mark_mat.set_roughness(0.75)
        mark_mat.set_specular(0.08)

        top = float(self.print_half_size[1])
        side = float(self.print_half_size[0])
        thin = float(self.print_half_size[2])
        stroke = 0.0022
        center = 0.0068

        visuals = [
            ([0.0, top - stroke / 2.0, 0.0], [side, stroke, thin]),
            ([0.0, -top + stroke / 2.0, 0.0], [side, stroke, thin]),
            ([-side + stroke / 2.0, 0.0, 0.0], [stroke, top, thin]),
            ([side - stroke / 2.0, 0.0, 0.0], [stroke, top, thin]),
            ([0.0, 0.0, 0.0], [stroke, center, thin]),
            ([0.0, 0.0, 0.0], [center, stroke, thin]),
        ]
        for pose_p, half_size in visuals:
            builder.add_box_visual(
                pose=sapien.Pose(pose_p),
                half_size=half_size,
                material=mark_mat,
            )
        return builder.build_kinematic("stamp_print")

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        with torch.device(self.device):
            n = int(self.num_envs)
            paper_x, paper_y = self._offset_world(*self.paper_local_xy)
            self.paper = self._build_paper()
            self.stamp = self._build_stamp_actor()
            self.stamp_print = self._build_print_mark()

            hidden_stamp_p = torch.full((n, 3), 100.0, device=self.device, dtype=torch.float32)
            hidden_stamp_q = torch.tensor(
                [1.0, 0.0, 0.0, 0.0], device=self.device, dtype=torch.float32
            ).unsqueeze(0).repeat(n, 1)
            hidden_print_p = torch.full((n, 3), 120.0, device=self.device, dtype=torch.float32)
            hidden_print_q = torch.tensor(
                [1.0, 0.0, 0.0, 0.0], device=self.device, dtype=torch.float32
            ).unsqueeze(0).repeat(n, 1)
            self.stamp_hidden_pose = Pose.create_from_pq(p=hidden_stamp_p, q=hidden_stamp_q)
            self.stamp_print_hidden_pose = Pose.create_from_pq(p=hidden_print_p, q=hidden_print_q)

            self.paper_world_xy = torch.tensor([paper_x, paper_y], device=self.device, dtype=torch.float32)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        self._sync_gpu_after_robot_state_update()
        with torch.device(self.device):
            n = int(self.num_envs)
            b = len(env_idx)
            dev = self.device

            paper_nom = torch.tensor(self.paper_local_xy, device=dev, dtype=torch.float32).view(1, 2)
            paper_half = torch.tensor(
                self.paper_local_xy_half_range, device=dev, dtype=torch.float32
            ).view(1, 2)
            paper_lxy = randomization.uniform(
                low=paper_nom - paper_half,
                high=paper_nom + paper_half,
                size=(b, 2),
            )
            paper_lx = paper_lxy[:, 0]
            paper_ly = paper_lxy[:, 1]
            if not hasattr(self, "_paper_lx") or self._paper_lx.shape[0] != n:
                self._paper_lx = torch.zeros((n,), device=dev, dtype=torch.float32)
                self._paper_ly = torch.zeros((n,), device=dev, dtype=torch.float32)
            self._paper_lx[env_idx] = paper_lx
            self._paper_ly[env_idx] = paper_ly

            if not hasattr(self, "_stamp_printed") or self._stamp_printed.shape[0] != n:
                self._stamp_printed = torch.zeros((n,), device=dev, dtype=torch.bool)
            if not hasattr(self, "_press_hold_steps") or self._press_hold_steps.shape[0] != n:
                self._press_hold_steps = torch.zeros((n,), device=dev, dtype=torch.int32)
            if not hasattr(self, "_print_contact_steps") or self._print_contact_steps.shape[0] != n:
                self._print_contact_steps = torch.zeros((n,), device=dev, dtype=torch.int32)
            if not hasattr(self, "_press_contact_anchor_xy") or self._press_contact_anchor_xy.shape[0] != n:
                self._press_contact_anchor_xy = torch.zeros((n, 2), device=dev, dtype=torch.float32)
            if not hasattr(self, "_press_contact_anchor_valid") or self._press_contact_anchor_valid.shape[0] != n:
                self._press_contact_anchor_valid = torch.zeros((n,), device=dev, dtype=torch.bool)
            if not hasattr(self, "_print_progress") or self._print_progress.shape[0] != n:
                self._print_progress = torch.zeros((n,), device=dev, dtype=torch.float32)
            if not hasattr(self, "_stamp_print_pos") or self._stamp_print_pos.shape[0] != n:
                self._stamp_print_pos = torch.zeros((n, 3), device=dev, dtype=torch.float32)
            if not hasattr(self, "_stamp_print_q") or self._stamp_print_q.shape[0] != n:
                self._stamp_print_q = torch.tensor(
                    [1.0, 0.0, 0.0, 0.0], device=dev, dtype=torch.float32
                ).unsqueeze(0).repeat(n, 1)
            if not hasattr(self, "_stamp_damaged") or self._stamp_damaged.shape[0] != n:
                self._stamp_damaged = torch.zeros((n,), device=dev, dtype=torch.bool)
            if not hasattr(self, "_planning_force_certified") or self._planning_force_certified.shape[0] != n:
                self._planning_force_certified = torch.zeros((n,), device=dev, dtype=torch.bool)
                self._planning_post_print_force_steps = torch.zeros((n,), device=dev, dtype=torch.int32)
                self._planning_terminal_hold_steps = torch.zeros((n,), device=dev, dtype=torch.int32)
                self._planning_paper_height_offset = torch.zeros((n,), device=dev, dtype=torch.float32)
            if not hasattr(self, "_last_stamp_update_step") or self._last_stamp_update_step.shape[0] != n:
                self._last_stamp_update_step = torch.full((n,), -1, device=dev, dtype=torch.int32)
            if not hasattr(self, "last_press_force") or self.last_press_force.shape[0] != n:
                self.last_press_force = torch.zeros((n,), device=dev, dtype=torch.float32)
            if not hasattr(self, "last_tcp_z_force") or self.last_tcp_z_force.shape[0] != n:
                self.last_tcp_z_force = torch.zeros((n,), device=dev, dtype=torch.float32)
            if not hasattr(self, "last_press_axis_align") or self.last_press_axis_align.shape[0] != n:
                self.last_press_axis_align = torch.zeros((n,), device=dev, dtype=torch.float32)
            if not hasattr(self, "last_stamp_yaw_align") or self.last_stamp_yaw_align.shape[0] != n:
                self.last_stamp_yaw_align = torch.zeros((n,), device=dev, dtype=torch.float32)
            if not hasattr(self, "last_stamp_ang_speed") or self.last_stamp_ang_speed.shape[0] != n:
                self.last_stamp_ang_speed = torch.zeros((n,), device=dev, dtype=torch.float32)
            if not hasattr(self, "last_task_grasped") or self.last_task_grasped.shape[0] != n:
                self.last_task_grasped = torch.zeros((n,), device=dev, dtype=torch.bool)
            if not hasattr(self, "last_grip_handle_dist") or self.last_grip_handle_dist.shape[0] != n:
                self.last_grip_handle_dist = torch.zeros((n,), device=dev, dtype=torch.float32)
            if not hasattr(self, "last_finger_gap") or self.last_finger_gap.shape[0] != n:
                self.last_finger_gap = torch.zeros((n,), device=dev, dtype=torch.float32)
            if not hasattr(self, "last_stamp_xy_dist") or self.last_stamp_xy_dist.shape[0] != n:
                self.last_stamp_xy_dist = torch.zeros((n,), device=dev, dtype=torch.float32)
            if not hasattr(self, "last_stamp_xy_ok") or self.last_stamp_xy_ok.shape[0] != n:
                self.last_stamp_xy_ok = torch.zeros((n,), device=dev, dtype=torch.bool)
            if not hasattr(self, "last_stamp_to_press_target_xyz") or self.last_stamp_to_press_target_xyz.shape[0] != n:
                self.last_stamp_to_press_target_xyz = torch.zeros((n, 3), device=dev, dtype=torch.float32)
            if not hasattr(self, "last_stamp_to_press_target_dist") or self.last_stamp_to_press_target_dist.shape[0] != n:
                self.last_stamp_to_press_target_dist = torch.zeros((n,), device=dev, dtype=torch.float32)
            if not hasattr(self, "last_tcp_to_press_target_dist") or self.last_tcp_to_press_target_dist.shape[0] != n:
                self.last_tcp_to_press_target_dist = torch.zeros((n,), device=dev, dtype=torch.float32)
            if not hasattr(self, "last_stamp_linear_speed") or self.last_stamp_linear_speed.shape[0] != n:
                self.last_stamp_linear_speed = torch.zeros((n,), device=dev, dtype=torch.float32)
            if not hasattr(self, "last_stamp_tangent_speed") or self.last_stamp_tangent_speed.shape[0] != n:
                self.last_stamp_tangent_speed = torch.zeros((n,), device=dev, dtype=torch.float32)
            if not hasattr(self, "last_stamp_face_contact_ratio") or self.last_stamp_face_contact_ratio.shape[0] != n:
                self.last_stamp_face_contact_ratio = torch.zeros((n,), device=dev, dtype=torch.float32)
            if not hasattr(self, "last_stamp_face_height_span") or self.last_stamp_face_height_span.shape[0] != n:
                self.last_stamp_face_height_span = torch.zeros((n,), device=dev, dtype=torch.float32)
            if not hasattr(self, "last_stamp_face_max_gap") or self.last_stamp_face_max_gap.shape[0] != n:
                self.last_stamp_face_max_gap = torch.zeros((n,), device=dev, dtype=torch.float32)
            if not hasattr(self, "last_stamp_face_contact_ok") or self.last_stamp_face_contact_ok.shape[0] != n:
                self.last_stamp_face_contact_ok = torch.zeros((n,), device=dev, dtype=torch.bool)
            if not hasattr(self, "last_stamp_no_slide") or self.last_stamp_no_slide.shape[0] != n:
                self.last_stamp_no_slide = torch.zeros((n,), device=dev, dtype=torch.bool)
            if not hasattr(self, "last_stamp_press_center_drift") or self.last_stamp_press_center_drift.shape[0] != n:
                self.last_stamp_press_center_drift = torch.zeros((n,), device=dev, dtype=torch.float32)
            if not hasattr(self, "last_stamp_press_center_in_place") or self.last_stamp_press_center_in_place.shape[0] != n:
                self.last_stamp_press_center_in_place = torch.zeros((n,), device=dev, dtype=torch.bool)
            if not hasattr(self, "last_stamp_far_from_paper") or self.last_stamp_far_from_paper.shape[0] != n:
                self.last_stamp_far_from_paper = torch.zeros((n,), device=dev, dtype=torch.bool)
            if not hasattr(self, "last_stable_contact") or self.last_stable_contact.shape[0] != n:
                self.last_stable_contact = torch.zeros((n,), device=dev, dtype=torch.bool)
            if not hasattr(self, "last_press_contact_broken") or self.last_press_contact_broken.shape[0] != n:
                self.last_press_contact_broken = torch.zeros((n,), device=dev, dtype=torch.bool)

            self._stamp_printed[env_idx] = False
            self._press_hold_steps[env_idx] = 0
            self._print_contact_steps[env_idx] = 0
            self._press_contact_anchor_xy[env_idx] = 0.0
            self._press_contact_anchor_valid[env_idx] = False
            self._print_progress[env_idx] = 0.0
            self._stamp_print_pos[env_idx] = 0.0
            self._stamp_print_q[env_idx] = torch.tensor(
                [1.0, 0.0, 0.0, 0.0], device=dev, dtype=torch.float32
            ).unsqueeze(0).repeat(b, 1)
            self._stamp_damaged[env_idx] = False
            self._planning_force_certified[env_idx] = False
            self._planning_post_print_force_steps[env_idx] = 0
            self._planning_terminal_hold_steps[env_idx] = 0
            if self.planning_force_challenge and self.planning_paper_height_jitter_m > 0.0:
                self._planning_paper_height_offset[env_idx] = randomization.uniform(
                    low=0.0,
                    high=self.planning_paper_height_jitter_m,
                    size=(b,),
                )
            else:
                self._planning_paper_height_offset[env_idx] = 0.0
            self._last_stamp_update_step[env_idx] = -1
            self.last_press_force[env_idx] = 0.0
            self.last_tcp_z_force[env_idx] = 0.0
            self.last_press_axis_align[env_idx] = 0.0
            self.last_stamp_yaw_align[env_idx] = 0.0
            self.last_stamp_ang_speed[env_idx] = 0.0
            self.last_task_grasped[env_idx] = False
            self.last_grip_handle_dist[env_idx] = 0.0
            self.last_finger_gap[env_idx] = 0.0
            self.last_stamp_xy_dist[env_idx] = 0.0
            self.last_stamp_xy_ok[env_idx] = False
            self.last_stamp_to_press_target_xyz[env_idx] = 0.0
            self.last_stamp_to_press_target_dist[env_idx] = 0.0
            self.last_tcp_to_press_target_dist[env_idx] = 0.0
            self.last_stamp_linear_speed[env_idx] = 0.0
            self.last_stamp_tangent_speed[env_idx] = 0.0
            self.last_stamp_face_contact_ratio[env_idx] = 0.0
            self.last_stamp_face_height_span[env_idx] = 0.0
            self.last_stamp_face_max_gap[env_idx] = 0.0
            self.last_stamp_face_contact_ok[env_idx] = False
            self.last_stamp_no_slide[env_idx] = False
            self.last_stamp_press_center_drift[env_idx] = 0.0
            self.last_stamp_press_center_in_place[env_idx] = False
            self.last_stamp_far_from_paper[env_idx] = False
            self.last_stable_contact[env_idx] = False
            self.last_press_contact_broken[env_idx] = False

            qpos = self.agent.robot.get_qpos().clone()
            qpos[env_idx, 1] += float(self.stamp_init_joint1_delta)
            qpos[env_idx, -2:] = self.grasp_hold_width
            self.agent.robot.set_qpos(qpos[env_idx])
            qvel = self.agent.robot.get_qvel().clone()
            qvel[env_idx, :] = 0.0
            self.agent.robot.set_qvel(qvel[env_idx])
            self._sync_gpu_after_robot_state_update()

            paper_pose = self.paper.pose
            paper_p = paper_pose.p.clone()
            paper_q = paper_pose.q.clone()
            paper_x, paper_y = self._table_local_to_world_batch(paper_lx, paper_ly)
            paper_p[env_idx, 0] = paper_x
            paper_p[env_idx, 1] = paper_y
            paper_p[env_idx, 2] = (
                float(self.table_height)
                + float(self.paper_half_size[2])
                + self._planning_paper_height_offset[env_idx]
            )
            paper_q[env_idx] = torch.tensor(
                self._table_yaw_quat(), device=dev, dtype=torch.float32
            ).unsqueeze(0).repeat(b, 1)
            self.paper.set_pose(Pose.create_from_pq(p=paper_p[env_idx], q=paper_q[env_idx]))

            qpos = self.agent.robot.get_qpos().clone()
            qpos[env_idx, -2:] = self.grasp_hold_width
            self.agent.robot.set_qpos(qpos[env_idx])
            qvel = self.agent.robot.get_qvel().clone()
            qvel[env_idx, :] = 0.0
            self.agent.robot.set_qvel(qvel[env_idx])
            self._sync_gpu_after_robot_state_update()

            self._place_stamp_in_gripper_once(env_idx)

            self._sync_gpu_after_robot_state_update()
            self._reset_controller_targets()
            self._sync_stamp_print_pose(env_idx)

    def _sync_stamp_print_pose(self, env_idx: torch.Tensor | None = None):
        if env_idx is None:
            env_idx = torch.arange(self.num_envs, device=self.device)
        b = int(env_idx.shape[0])
        if b == 0:
            return
        hidden_p = torch.full((b, 3), 100.0, device=self.device, dtype=torch.float32)
        hidden_q = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device, dtype=torch.float32).unsqueeze(0).repeat(b, 1)
        visible = self._stamp_printed[env_idx]
        if bool(visible.any()):
            print_pos = hidden_p.clone()
            q = hidden_q.clone()
            saved_pos = self._stamp_print_pos[env_idx]
            saved_q = self._stamp_print_q[env_idx]
            print_pos[visible] = saved_pos[visible]
            q[visible] = saved_q[visible]
            print_pos[~visible] = hidden_p[~visible]
            self.stamp_print.set_pose(Pose.create_from_pq(p=print_pos, q=q))
        else:
            self.stamp_print.set_pose(Pose.create_from_pq(p=hidden_p, q=hidden_q))
        if self.gpu_sim_enabled and getattr(self.scene, "_gpu_sim_initialized", False):
            self.scene.px.gpu_apply_rigid_dynamic_data()

    def _task_grasp_state(
        self,
        is_grasped: torch.Tensor,
        press_axis_world: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if press_axis_world is None:
            stamp_rot = rotation_conversions.quaternion_to_matrix(self.stamp.pose.q)
            press_axis_world = stamp_rot[:, :, 0]
        handle_center = self.stamp.pose.p + press_axis_world * float(self.stamp_handle_half_length)
        finger1_p = self.agent.finger1pad_link.pose.p
        finger2_p = self.agent.finger2pad_link.pose.p
        pad_mid = 0.5 * (finger1_p + finger2_p)
        finger_gap = torch.linalg.norm(finger1_p - finger2_p, dim=1)
        grip_handle_dist = torch.linalg.norm(pad_mid - handle_center, dim=1)
        finger_qpos = self.agent.robot.get_qpos()[:, -2:]
        qpos_closed = torch.max(finger_qpos, dim=1).values <= float(self.task_grasp_closed_width)
        gap_closed = finger_gap <= max(float(self.task_grasp_closed_width) * 1.5, 0.026)
        gripper_closed = qpos_closed | gap_closed
        handle_in_gripper = grip_handle_dist <= float(self.task_grasp_handle_dist_thresh)
        task_grasped = gripper_closed & (handle_in_gripper | is_grasped)
        return task_grasped, grip_handle_dist, finger_gap

    def _update_stamp_state(self, is_grasped: torch.Tensor):
        step_idx = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        if hasattr(self, "_elapsed_steps"):
            if isinstance(self._elapsed_steps, torch.Tensor) and self._elapsed_steps.numel() > 0:
                step_idx = self._elapsed_steps.to(torch.int32)
            elif not isinstance(self._elapsed_steps, torch.Tensor):
                step_idx[:] = int(self._elapsed_steps)
        same_step_mask = step_idx == self._last_stamp_update_step
        if same_step_mask.all():
            return

        self._last_stamp_update_step = step_idx.clone()

        stamp_force = self.scene.get_pairwise_contact_forces(self.stamp, self.paper)
        paper_rot = rotation_conversions.quaternion_to_matrix(self.paper.pose.q)
        paper_x = paper_rot[:, :, 0]
        paper_y = paper_rot[:, :, 1]
        paper_normal = paper_rot[:, :, 2]
        normal_force = torch.abs((stamp_force * paper_normal).sum(dim=1))

        tcp_rot = rotation_conversions.quaternion_to_matrix(self.agent.tcp.pose.q)
        tcp_z_axis = tcp_rot[:, :, 2]
        tcp_z_force = torch.abs((stamp_force * tcp_z_axis).sum(dim=1))

        stamp_rot = rotation_conversions.quaternion_to_matrix(self.stamp.pose.q)
        press_axis_world = stamp_rot[:, :, 0]
        axis_align = torch.abs((press_axis_world * paper_normal).sum(dim=1))
        stamp_face_y = stamp_rot[:, :, 1]
        stamp_face_z = stamp_rot[:, :, 2]
        stamp_face_y_xy = stamp_face_y.clone()
        paper_x_xy = paper_x.clone()
        paper_y_xy = paper_y.clone()
        stamp_face_y_xy[:, 2] = 0.0
        paper_x_xy[:, 2] = 0.0
        paper_y_xy[:, 2] = 0.0
        stamp_face_y_xy = stamp_face_y_xy / torch.clamp(
            torch.linalg.norm(stamp_face_y_xy, dim=1, keepdim=True), min=1e-6
        )
        paper_x_xy = paper_x_xy / torch.clamp(
            torch.linalg.norm(paper_x_xy, dim=1, keepdim=True), min=1e-6
        )
        paper_y_xy = paper_y_xy / torch.clamp(
            torch.linalg.norm(paper_y_xy, dim=1, keepdim=True), min=1e-6
        )
        yaw_align = torch.maximum(
            torch.abs((stamp_face_y_xy * paper_x_xy).sum(dim=1)),
            torch.abs((stamp_face_y_xy * paper_y_xy).sum(dim=1)),
        )
        stamp_ang_speed = torch.linalg.norm(self.stamp.angular_velocity, dim=1)
        task_grasped, grip_handle_dist, finger_gap = self._task_grasp_state(is_grasped, press_axis_world)

        paper_top_z = self.paper.pose.p[:, 2] + float(self.paper_half_size[2])
        stamp_face_bottom_z = self.stamp.pose.p[:, 2] - 2.0 * float(self.stamp_face_half_size[0])
        lift_height = self.stamp.pose.p[:, 2] - paper_top_z
        press_lift_target = 2.0 * float(self.stamp_face_half_size[0])
        press_target_pos = self.paper.pose.p.clone()
        press_target_pos[:, 2] = paper_top_z + press_lift_target
        stamp_to_press_target_xyz = self.stamp.pose.p - press_target_pos
        stamp_to_press_target_dist = torch.linalg.norm(stamp_to_press_target_xyz, dim=1)
        tcp_to_press_target_dist = torch.linalg.norm(self.agent.tcp.pose.p - press_target_pos, dim=1)
        stamp_xy_dist = torch.linalg.norm(self.stamp.pose.p[:, :2] - self.paper.pose.p[:, :2], dim=1)
        stamp_xy_ok = stamp_xy_dist < float(self.stamp_xy_success_thresh)
        stamp_linear_speed = torch.linalg.norm(self.stamp.linear_velocity, dim=1)
        stamp_normal_velocity = (self.stamp.linear_velocity * paper_normal).sum(dim=1, keepdim=True)
        stamp_tangent_velocity = self.stamp.linear_velocity - stamp_normal_velocity * paper_normal
        stamp_tangent_speed = torch.linalg.norm(stamp_tangent_velocity, dim=1)
        stamp_far_from_paper = (
            (stamp_xy_dist > float(self.preprint_xy_hard_limit))
            | (lift_height > float(self.preprint_lift_hard_limit))
            | (lift_height < -0.06)
        )
        lift_ok = (lift_height >= self.lift_height_min) & (lift_height <= self.lift_height_max)
        height_error = torch.abs(stamp_face_bottom_z - paper_top_z)
        height_ok = height_error < self.contact_height_thresh
        print_height_ok = height_error < max(float(self.contact_height_thresh) * 2.5, 0.008)
        corner_signs = torch.tensor(
            [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]],
            device=self.device,
            dtype=torch.float32,
        )
        face_bottom_center = self.stamp.pose.p - press_axis_world * (2.0 * float(self.stamp_face_half_size[0]))
        face_corners = (
            face_bottom_center[:, None, :]
            + stamp_face_y[:, None, :] * (corner_signs[None, :, 0:1] * float(self.stamp_face_half_size[1]))
            + stamp_face_z[:, None, :] * (corner_signs[None, :, 1:2] * float(self.stamp_face_half_size[2]))
        )
        paper_top_center = self.paper.pose.p + paper_normal * float(self.paper_half_size[2])
        face_bottom_rel = face_bottom_center - paper_top_center
        stamp_press_center_xy = torch.stack(
            [
                (face_bottom_rel * paper_x).sum(dim=1),
                (face_bottom_rel * paper_y).sum(dim=1),
            ],
            dim=1,
        )
        corner_rel = face_corners - paper_top_center[:, None, :]
        corner_heights = (corner_rel * paper_normal[:, None, :]).sum(dim=2)
        corner_paper_x = (corner_rel * paper_x[:, None, :]).sum(dim=2)
        corner_paper_y = (corner_rel * paper_y[:, None, :]).sum(dim=2)
        corner_in_paper = (
            torch.abs(corner_paper_x) <= float(self.paper_half_size[0])
        ) & (
            torch.abs(corner_paper_y) <= float(self.paper_half_size[1])
        )
        corner_near_surface = (
            corner_heights <= float(self.stamp_face_corner_gap_thresh)
        ) & (
            corner_heights >= -float(self.stamp_face_corner_penetration_tolerance)
        )
        corner_contact = corner_in_paper & corner_near_surface
        stamp_face_contact_ratio = corner_contact.float().mean(dim=1)
        stamp_face_height_span = corner_heights.max(dim=1).values - corner_heights.min(dim=1).values
        stamp_face_max_gap = corner_heights.max(dim=1).values
        stamp_face_contact_ok = (
            (stamp_face_contact_ratio >= float(self.stamp_face_contact_ratio_required))
            & (stamp_face_height_span <= float(self.stamp_face_corner_span_thresh))
            & corner_in_paper.all(dim=1)
        )
        axis_ok = axis_align >= torch.cos(torch.tensor(self.press_axis_align_thresh, device=self.device))
        yaw_ok = yaw_align >= torch.cos(torch.tensor(self.stamp_yaw_align_thresh, device=self.device))
        print_axis_ok = axis_align >= torch.cos(torch.tensor(self.press_axis_print_thresh, device=self.device))
        print_yaw_ok = yaw_align >= torch.cos(torch.tensor(self.stamp_yaw_print_thresh, device=self.device))
        stamp_static = stamp_ang_speed <= float(self.stamp_static_ang_vel_thresh)
        stamp_print_static = stamp_ang_speed <= float(self.stamp_print_ang_vel_thresh)
        stamp_no_slide = stamp_tangent_speed <= float(self.stamp_tangent_speed_thresh)
        stamp_stable_slide = stamp_tangent_speed <= float(self.stamp_stable_tangent_speed_thresh)
        if self.planning_force_challenge:
            force_ok = (
                (normal_force >= self.planning_force_min_n)
                & (normal_force <= self.planning_force_max_n)
            )
            print_hold_required = self.planning_print_hold_steps
            force_failure_threshold = self.planning_overforce_fail_n
        else:
            force_ok = normal_force >= self.press_force_min
            print_hold_required = self.print_contact_hold_required
            force_failure_threshold = self.reward_press_failure_threshold
        force_started = normal_force >= float(self.press_force_progress_start)
        force_damage_now = normal_force > float(force_failure_threshold)
        self._stamp_damaged = self._stamp_damaged | force_damage_now
        force_safe = ~self._stamp_damaged
        stamp_xy_print_ok = stamp_xy_dist < float(self.stamp_xy_print_thresh)
        press_anchor_base = (
            task_grasped
            & stamp_xy_ok
            & height_ok
            & stamp_face_contact_ok
            & force_ok
            & force_safe
            & print_axis_ok
            & print_yaw_ok
            & stamp_stable_slide
            & stamp_print_static
        )
        anchor_active = self._press_contact_anchor_valid & press_anchor_base
        press_anchor_xy = torch.where(
            anchor_active[:, None],
            self._press_contact_anchor_xy,
            stamp_press_center_xy,
        )
        stamp_press_center_drift = torch.linalg.norm(stamp_press_center_xy - press_anchor_xy, dim=1)
        stamp_press_center_in_place = press_anchor_base & (
            stamp_press_center_drift <= float(self.stamp_press_center_drift_thresh)
        )
        keep_press_anchor = anchor_active & stamp_press_center_in_place
        self._press_contact_anchor_xy = torch.where(
            keep_press_anchor[:, None],
            self._press_contact_anchor_xy,
            stamp_press_center_xy,
        )
        self._press_contact_anchor_valid = press_anchor_base

        print_contact_base = (
            press_anchor_base
            & stamp_no_slide
            & stamp_print_static
        )
        print_contact = print_contact_base & stamp_press_center_in_place
        stable_contact_base = (
            task_grasped
            & stamp_xy_ok
            & height_ok
            & stamp_face_contact_ok
            & force_ok
            & force_safe
            & axis_ok
            & yaw_ok
            & stamp_stable_slide
            & stamp_static
        )
        stable_contact = stable_contact_base & stamp_press_center_in_place
        contact_broken = (~print_contact) & (self._print_progress > 0.0) & (~self._stamp_printed)

        self._press_hold_steps = torch.where(
            stable_contact,
            self._press_hold_steps + 1,
            torch.zeros_like(self._press_hold_steps),
        )
        self._print_contact_steps = torch.where(
            print_contact,
            self._print_contact_steps + 1,
            torch.zeros_like(self._print_contact_steps),
        )
        next_print_progress = torch.clamp(
            self._print_contact_steps.float() / float(print_hold_required),
            0.0,
            1.0,
        )
        self._print_progress = torch.where(
            self._stamp_printed,
            torch.ones_like(self._print_progress),
            next_print_progress,
        )
        newly_printed = self._print_progress >= self.print_success_threshold
        first_print = (~self._stamp_printed) & newly_printed
        if bool(first_print.any()):
            print_pos = self._stamp_print_pos.clone()
            new_print_pos = self.stamp.pose.p.clone()
            new_print_pos[:, 2] = (
                paper_top_z
                + float(self.print_half_size[2])
                + 2e-4
            )
            print_pos[first_print] = new_print_pos[first_print]
            self._stamp_print_pos = print_pos

            print_q = self._stamp_print_q.clone()
            print_q[first_print] = self.paper.pose.q[first_print]
            self._stamp_print_q = print_q
        self._stamp_printed = self._stamp_printed | newly_printed
        self._print_progress = torch.where(
            self._stamp_printed,
            torch.ones_like(self._print_progress),
            self._print_progress,
        )

        if self.planning_force_challenge:
            post_print_force_ok = self._stamp_printed & stable_contact & force_ok
            self._planning_post_print_force_steps = torch.where(
                post_print_force_ok,
                self._planning_post_print_force_steps + 1,
                torch.zeros_like(self._planning_post_print_force_steps),
            )
            self._planning_force_certified = self._planning_force_certified | (
                self._planning_post_print_force_steps
                >= self.planning_post_print_hold_steps
            )
            robot_static = (
                torch.linalg.norm(self.agent.robot.get_qvel(), dim=1)
                < self.robot_static_thresh
            )
            terminal_ok = (
                self._planning_force_certified
                & self._stamp_printed
                & task_grasped
                & lift_ok
                & robot_static
                & (~self._stamp_damaged)
            )
            self._planning_terminal_hold_steps = torch.where(
                terminal_ok,
                self._planning_terminal_hold_steps + 1,
                torch.zeros_like(self._planning_terminal_hold_steps),
            )

        self.last_press_force = normal_force
        self.last_tcp_z_force = tcp_z_force
        self.last_press_axis_align = axis_align
        self.last_stamp_yaw_align = yaw_align
        self.last_stamp_ang_speed = stamp_ang_speed
        self.last_task_grasped = task_grasped
        self.last_grip_handle_dist = grip_handle_dist
        self.last_finger_gap = finger_gap
        self.last_stamp_xy_dist = stamp_xy_dist
        self.last_stamp_xy_ok = stamp_xy_ok
        self.last_stamp_to_press_target_xyz = stamp_to_press_target_xyz
        self.last_stamp_to_press_target_dist = stamp_to_press_target_dist
        self.last_tcp_to_press_target_dist = tcp_to_press_target_dist
        self.last_stamp_linear_speed = stamp_linear_speed
        self.last_stamp_tangent_speed = stamp_tangent_speed
        self.last_stamp_face_contact_ratio = stamp_face_contact_ratio
        self.last_stamp_face_height_span = stamp_face_height_span
        self.last_stamp_face_max_gap = stamp_face_max_gap
        self.last_stamp_face_contact_ok = stamp_face_contact_ok
        self.last_stamp_no_slide = stamp_no_slide
        self.last_stamp_press_center_drift = stamp_press_center_drift
        self.last_stamp_press_center_in_place = stamp_press_center_in_place
        self.last_stamp_far_from_paper = stamp_far_from_paper
        self.last_stable_contact = stable_contact
        self.last_press_contact_broken = contact_broken

        self.last_lift_height = lift_height
        self.last_lift_ok = lift_ok
        self._sync_stamp_print_pose()

    def evaluate(self):
        is_grasped = self.agent.is_grasping(self.stamp, max_angle=35)
        self._update_stamp_state(is_grasped)
        robot_static = torch.linalg.norm(self.agent.robot.get_qvel(), dim=1) < self.robot_static_thresh
        fail = self._stamp_damaged
        if self.planning_force_challenge:
            success = (
                self._planning_terminal_hold_steps
                >= self.planning_terminal_hold_steps
            ) & (~fail)
        else:
            success = self._stamp_printed & self.last_task_grasped & self.last_lift_ok & robot_static & (~fail)
        return dict(
            success=success,
            fail=fail,
            printed=self._stamp_printed,
            stamp_damaged=self._stamp_damaged,
            print_progress=self._print_progress,
            print_contact_steps=self._print_contact_steps,
            press_hold_steps=self._press_hold_steps,
            planning_force_challenge=torch.full_like(
                self._stamp_printed, self.planning_force_challenge
            ),
            planning_force_certified=self._planning_force_certified,
            planning_post_print_force_steps=self._planning_post_print_force_steps,
            planning_terminal_hold_steps=self._planning_terminal_hold_steps,
            planning_paper_height_offset=self._planning_paper_height_offset,
            robot_static=robot_static,
            is_grasped=is_grasped,
            task_grasped=self.last_task_grasped,
            grip_handle_dist=self.last_grip_handle_dist,
            finger_gap=self.last_finger_gap,
            stamp_xy_dist=self.last_stamp_xy_dist,
            stamp_xy_ok=self.last_stamp_xy_ok,
            stamp_to_press_target_xyz=self.last_stamp_to_press_target_xyz,
            stamp_to_press_target_dist=self.last_stamp_to_press_target_dist,
            tcp_to_press_target_dist=self.last_tcp_to_press_target_dist,
            stamp_linear_speed=self.last_stamp_linear_speed,
            stamp_tangent_speed=self.last_stamp_tangent_speed,
            stamp_face_contact_ratio=self.last_stamp_face_contact_ratio,
            stamp_face_height_span=self.last_stamp_face_height_span,
            stamp_face_max_gap=self.last_stamp_face_max_gap,
            stamp_face_contact_ok=self.last_stamp_face_contact_ok,
            stamp_no_slide=self.last_stamp_no_slide,
            stamp_press_center_drift=self.last_stamp_press_center_drift,
            stamp_press_center_in_place=self.last_stamp_press_center_in_place,
            stamp_far_from_paper=self.last_stamp_far_from_paper,
            stable_contact=self.last_stable_contact,
            press_contact_broken=self.last_press_contact_broken,
            press_force=self.last_press_force,
            tcp_z_force=self.last_tcp_z_force,
            press_axis_align=self.last_press_axis_align,
            stamp_yaw_align=self.last_stamp_yaw_align,
            stamp_ang_speed=self.last_stamp_ang_speed,
            lift_height=self.last_lift_height,
            lift_ok=self.last_lift_ok,
        )

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            obs.update(
                paper_pose=self.paper.pose.raw_pose,
                stamp_pose=self.stamp.pose.raw_pose,
                stamp_print_pose=self.stamp_print.pose.raw_pose,
                paper_to_stamp=self.stamp.pose.p - self.paper.pose.p,
                stamp_to_paper=self.paper.pose.p - self.stamp.pose.p,
                printed=info["printed"].unsqueeze(-1),
                stamp_damaged=info["stamp_damaged"].float().unsqueeze(-1),
                print_progress=info["print_progress"].unsqueeze(-1),
                print_contact_steps=info["print_contact_steps"].float().unsqueeze(-1),
                press_hold_steps=info["press_hold_steps"].float().unsqueeze(-1),
                press_force=info["press_force"].unsqueeze(-1),
                tcp_z_force=info["tcp_z_force"].unsqueeze(-1),
                press_axis_align=info["press_axis_align"].unsqueeze(-1),
                stamp_yaw_align=info["stamp_yaw_align"].unsqueeze(-1),
                stamp_ang_speed=info["stamp_ang_speed"].unsqueeze(-1),
                stamp_xy_dist=info["stamp_xy_dist"].unsqueeze(-1),
                stamp_xy_ok=info["stamp_xy_ok"].unsqueeze(-1),
                stamp_to_press_target_xyz=info["stamp_to_press_target_xyz"],
                stamp_to_press_target_dist=info["stamp_to_press_target_dist"].unsqueeze(-1),
                tcp_to_press_target_dist=info["tcp_to_press_target_dist"].unsqueeze(-1),
                stamp_linear_speed=info["stamp_linear_speed"].unsqueeze(-1),
                stamp_tangent_speed=info["stamp_tangent_speed"].unsqueeze(-1),
                stamp_face_contact_ratio=info["stamp_face_contact_ratio"].unsqueeze(-1),
                stamp_face_height_span=info["stamp_face_height_span"].unsqueeze(-1),
                stamp_face_max_gap=info["stamp_face_max_gap"].unsqueeze(-1),
                stamp_face_contact_ok=info["stamp_face_contact_ok"].float().unsqueeze(-1),
                stamp_no_slide=info["stamp_no_slide"].float().unsqueeze(-1),
                stamp_far_from_paper=info["stamp_far_from_paper"].float().unsqueeze(-1),
                finger_gap=info["finger_gap"].unsqueeze(-1),
                lift_height=info["lift_height"].unsqueeze(-1),
                lift_ok=info["lift_ok"].float().unsqueeze(-1),
            )
        return obs

    def step(self, action: Union[None, np.ndarray, torch.Tensor, dict]):
        if self.keep_gripper_gently_closed and action is not None:
            gn = float(self._normalized_panda_gripper_action(self.grasp_hold_width))
            gs, ge = self._gripper_action_indices()
            if isinstance(action, torch.Tensor):
                if action.shape[-1] >= ge:
                    action = action.clone()
                    action[..., gs:ge] = gn
            elif isinstance(action, np.ndarray) and action.shape[-1] >= ge:
                action = action.copy()
                action[..., gs:ge] = gn
        obs, reward, terminated, truncated, info = super().step(action)
        fail_t = info["fail"].to(dtype=torch.bool, device=terminated.device)
        succ_t = info["success"].to(dtype=torch.bool, device=terminated.device)
        terminated = torch.logical_or(terminated, fail_t)
        terminated = torch.logical_or(terminated, succ_t)

        max_episode_steps = getattr(self, "max_episode_steps", None)
        if max_episode_steps is not None:
            force_truncated = (self.elapsed_steps >= max_episode_steps).to(dtype=truncated.dtype, device=truncated.device)
            force_truncated = force_truncated & ~terminated
            truncated = torch.logical_or(truncated, force_truncated)

        merged = dict(info)
        merged["fail"] = fail_t.to(dtype=torch.bool, device=self.device)
        merged["success"] = succ_t.to(dtype=torch.bool, device=self.device)
        return obs, reward, terminated, truncated, merged

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        task_grasped = info["task_grasped"].float()
        stamp_damaged = info["stamp_damaged"].float()
        printed = info["printed"].float()
        pre_print = 1.0 - printed
        print_progress = info["print_progress"].float()
        press_force = info["press_force"]
        tcp_z_force = info["tcp_z_force"]
        press_axis_align = info["press_axis_align"]
        stamp_yaw_align = info["stamp_yaw_align"]
        stamp_ang_speed = info["stamp_ang_speed"]
        stamp_xy_dist = info["stamp_xy_dist"]
        stamp_xy_ok = info["stamp_xy_ok"].float()
        stamp_target_xyz = info["stamp_to_press_target_xyz"]
        stamp_target_dist = info["stamp_to_press_target_dist"]
        tcp_target_dist = info["tcp_to_press_target_dist"]
        stamp_linear_speed = info["stamp_linear_speed"]
        stamp_tangent_speed = info["stamp_tangent_speed"]
        stamp_face_contact_ratio = info["stamp_face_contact_ratio"]
        stamp_face_height_span = info["stamp_face_height_span"]
        stamp_face_max_gap = info["stamp_face_max_gap"]
        stamp_face_contact_ok = info["stamp_face_contact_ok"].float()
        stamp_no_slide = info["stamp_no_slide"].float()
        stamp_press_center_drift = info["stamp_press_center_drift"]
        stamp_press_center_in_place = info["stamp_press_center_in_place"].float()
        stable_contact = info["stable_contact"].float()
        lift_height = info["lift_height"]
        lift_ok = info["lift_ok"].float()
        robot_static = info["robot_static"].float()

        action_down = torch.zeros_like(press_force)
        action_up = torch.zeros_like(press_force)
        if isinstance(action, torch.Tensor) and action.shape[-1] >= 3:
            z_action = action[2].expand_as(press_force) if action.ndim == 1 else action[..., 2]
            action_down = torch.clamp(-z_action, 0.0, 1.0)
            action_up = torch.clamp(z_action, 0.0, 1.0)

        press_lift_target = 2.0 * float(self.stamp_face_half_size[0])
        pre_press_lift_target = float(self.preprint_max_lift_height)
        z_to_press_dist = torch.abs(lift_height - press_lift_target)

        xy_quality = torch.exp(-16.0 * stamp_xy_dist)
        xy_precise_quality = torch.exp(-55.0 * stamp_xy_dist)
        xy_gate = torch.clamp(
            (0.16 - stamp_xy_dist) / (0.16 - float(self.stamp_xy_success_thresh) + 1e-6),
            0.0,
            1.0,
        )
        xy_press_gate = torch.clamp(
            (float(self.reward_press_xy_gate_thresh) - stamp_xy_dist)
            / (
                float(self.reward_press_xy_gate_thresh)
                - float(self.reward_press_xy_full_thresh)
                + 1e-6
            ),
            0.0,
            1.0,
        )
        xy_contact_gate = torch.clamp(
            (float(self.reward_press_xy_contact_gate_thresh) - stamp_xy_dist)
            / (
                float(self.reward_press_xy_contact_gate_thresh)
                - float(self.stamp_xy_success_thresh)
                + 1e-6
            ),
            0.0,
            1.0,
        )
        xy_close_gate = torch.clamp(
            (0.075 - stamp_xy_dist) / (0.075 - float(self.stamp_xy_success_thresh) + 1e-6),
            0.0,
            1.0,
        )
        pose_quality = torch.clamp(press_axis_align, 0.0, 1.0) * torch.clamp(stamp_yaw_align, 0.0, 1.0)
        axis_coarse_min = math.cos(math.radians(12.0))
        axis_fine_min = math.cos(float(self.press_axis_align_thresh))
        axis_fine_quality = torch.clamp(
            (press_axis_align - axis_coarse_min) / (axis_fine_min - axis_coarse_min + 1e-6),
            0.0,
            1.0,
        )
        axis_success_quality = torch.clamp(
            (press_axis_align - axis_fine_min) / (1.0 - axis_fine_min + 1e-6),
            0.0,
            1.0,
        )
        yaw_fine_min = math.cos(float(self.stamp_yaw_align_thresh))
        yaw_success_quality = torch.clamp(
            (stamp_yaw_align - yaw_fine_min) / (1.0 - yaw_fine_min + 1e-6),
            0.0,
            1.0,
        )
        print_pose_quality = axis_success_quality * torch.clamp(stamp_yaw_align, 0.0, 1.0)
        pose_print_quality_thresh = math.cos(float(self.press_axis_print_thresh)) * math.cos(
            float(self.stamp_yaw_print_thresh)
        )
        pose_ready_gate = torch.clamp(
            (pose_quality - pose_print_quality_thresh)
            / (1.0 - pose_print_quality_thresh + 1e-6),
            0.0,
            1.0,
        )
        angular_quality = torch.exp(-1.1 * stamp_ang_speed)
        near_paper = (lift_height < 0.060).float() * (lift_height > -0.006).float()
        slow_linear_quality = torch.clamp(
            1.0 - stamp_linear_speed / float(self.stamp_linear_speed_soft_limit),
            0.0,
            1.0,
        )
        tangent_speed_quality = torch.clamp(
            1.0 - stamp_tangent_speed / float(self.stamp_tangent_speed_soft_limit),
            0.0,
            1.0,
        )
        print_tangent_quality = torch.clamp(
            1.0 - stamp_tangent_speed / float(self.stamp_tangent_speed_thresh),
            0.0,
            1.0,
        )
        press_center_drift_quality = torch.clamp(
            1.0 - stamp_press_center_drift / float(self.stamp_press_center_drift_soft_limit),
            0.0,
            1.0,
        )
        print_center_drift_quality = torch.clamp(
            1.0 - stamp_press_center_drift / float(self.stamp_press_center_drift_thresh),
            0.0,
            1.0,
        )
        print_static_quality = torch.clamp(
            1.0 - stamp_ang_speed / (float(self.stamp_print_ang_vel_thresh) + 1e-6),
            0.0,
            1.0,
        )
        stable_static_quality = torch.clamp(
            1.0 - stamp_ang_speed / (float(self.stamp_static_ang_vel_thresh) + 1e-6),
            0.0,
            1.0,
        )
        slow_angular_quality = torch.clamp(1.0 - stamp_ang_speed / 3.0, 0.0, 1.0)
        slow_motion_quality = slow_linear_quality * tangent_speed_quality * slow_angular_quality
        face_span_quality = torch.clamp(
            1.0 - stamp_face_height_span / (float(self.stamp_face_corner_span_thresh) + 1e-6),
            0.0,
            1.0,
        )
        face_gap_quality = torch.clamp(
            1.0
            - torch.clamp(stamp_face_max_gap, min=0.0)
            / (float(self.stamp_face_corner_gap_thresh) + 1e-6),
            0.0,
            1.0,
        )
        face_contact_quality = stamp_face_contact_ratio * (0.45 * face_span_quality + 0.55 * face_gap_quality)
        clean_press_quality = (
            face_contact_quality
            * tangent_speed_quality
            * (0.30 + 0.70 * press_center_drift_quality)
            * (0.25 + 0.75 * stable_static_quality)
        )
        print_ready_quality = (
            face_contact_quality
            * print_tangent_quality
            * (0.25 + 0.75 * print_center_drift_quality)
            * (0.25 + 0.75 * print_static_quality)
        )
        press_linear_quality = torch.clamp(1.0 - stamp_linear_speed / 1.20, 0.0, 1.0)
        press_angular_quality = torch.clamp(1.0 - stamp_ang_speed / 4.50, 0.0, 1.0)
        controlled_press_quality = 0.20 + 0.80 * press_linear_quality * press_angular_quality
        descent_progress = torch.clamp(
            (pre_press_lift_target - lift_height) / (pre_press_lift_target - press_lift_target + 1e-6),
            0.0,
            1.0,
        )
        pre_contact = (press_force < self.press_force_min).float()
        touch_quality = torch.clamp(
            (press_force - float(self.press_force_progress_start))
            / (self.press_force_min - float(self.press_force_progress_start) + 1e-6),
            0.0,
            1.0,
        )
        no_touch = 1.0 - torch.clamp(press_force / (float(self.press_force_progress_start) + 1e-6), 0.0, 1.0)
        press_height_gate_linear = torch.clamp(
            (float(self.reward_press_z_gate_start) - z_to_press_dist)
            / (
                float(self.reward_press_z_gate_start)
                - float(self.reward_press_z_gate_full)
                + 1e-6
            ),
            0.0,
            1.0,
        )
        press_height_gate = press_height_gate_linear * press_height_gate_linear * (
            3.0 - 2.0 * press_height_gate_linear
        )
        press_height_quality = press_height_gate ** 2
        xy_aligned_gate = xy_press_gate
        ready_to_press_gate = xy_aligned_gate * print_pose_quality * task_grasped * pre_print
        press_band_width = 0.020
        above_press_target = (lift_height > press_lift_target).float()
        press_band_progress = torch.clamp(
            (press_band_width - z_to_press_dist) / (press_band_width + 1e-6),
            0.0,
            1.0,
        ) * above_press_target
        press_band_quality = press_band_progress ** 2
        press_band_gate = ready_to_press_gate * pre_contact
        above_contact_gate = (
            (lift_height > (press_lift_target + 0.0015)).float()
            * (lift_height < (pre_press_lift_target + 0.040)).float()
        )

        hover_target_pos = self.paper.pose.p.clone()
        hover_target_pos[:, 2] = self.paper.pose.p[:, 2] + float(self.paper_half_size[2]) + pre_press_lift_target
        hover_dist = torch.linalg.norm(self.stamp.pose.p - hover_target_pos, dim=1)
        hover_quality = torch.exp(-24.0 * hover_dist)
        target_quality = torch.exp(-20.0 * stamp_target_dist)
        height_quality_coarse = torch.exp(-float(self.reward_press_z_coarse_decay) * z_to_press_dist)
        height_quality_fine = torch.exp(
            -((z_to_press_dist / float(self.reward_press_z_fine_sigma)) ** 2)
        )
        height_quality = 0.35 * height_quality_coarse + 0.65 * height_quality_fine
        pre_height_quality = torch.exp(-55.0 * torch.abs(lift_height - pre_press_lift_target))
        contact_blend = 0.25 + 0.75 * touch_quality
        height_blend = (1.0 - xy_aligned_gate) * pre_height_quality + xy_aligned_gate * height_quality * contact_blend
        grasp_reward = 1.5 * task_grasped * pre_print
        approach_reward = 3.0 * hover_quality * task_grasped * pre_print * (1.0 - xy_close_gate)
        xy_milestone_reward = (
            0.5 * (stamp_xy_dist < 0.12).float()
            + 0.8 * (stamp_xy_dist < 0.08).float()
            + 1.1 * (stamp_xy_dist < 0.05).float()
            + 1.8 * stamp_xy_ok
        )
        xy_align_reward = (
            (2.5 * xy_quality + 3.0 * xy_precise_quality + xy_milestone_reward)
            * task_grasped
            * pre_print
        )
        press_target_reward = 3.0 * target_quality * xy_aligned_gate * task_grasped * pre_print * contact_blend
        height_reward = 4.5 * height_blend * task_grasped * pre_print
        pose_reward = 1.5 * pose_quality * xy_aligned_gate * task_grasped * pre_print * contact_blend
        fine_axis_reward = (
            5.0
            * (0.65 * axis_fine_quality + 0.35 * axis_success_quality)
            * xy_aligned_gate
            * near_paper
            * task_grasped
            * pre_print
        )
        fine_yaw_reward = (
            1.5
            * yaw_success_quality
            * xy_aligned_gate
            * near_paper
            * task_grasped
            * pre_print
        )

        controlled_descent_gate = xy_aligned_gate * print_pose_quality * task_grasped * pre_print * pre_contact
        descent_reward = 5.0 * descent_progress * above_contact_gate * controlled_descent_gate
        press_depth_reward = 5.0 * height_quality * contact_blend * controlled_descent_gate
        press_height_reward = 8.0 * press_height_quality * ready_to_press_gate * pre_contact * contact_blend
        press_band_milestone_reward = (
            0.5 * (z_to_press_dist < 0.020).float()
            + 0.8 * (z_to_press_dist < 0.015).float()
            + 1.1 * (z_to_press_dist < 0.010).float()
            + 1.6 * (z_to_press_dist < 0.005).float()
        ) * press_band_gate * contact_blend
        press_band_descent_reward = 6.0 * press_band_quality * press_band_gate * contact_blend
        down_action_reward = (
            2.5
            * action_down
            * controlled_descent_gate
            * no_touch
            * above_contact_gate
        )
        press_band_action_reward = (
            2.0
            * action_down
            * press_band_progress
            * press_band_gate
            * no_touch
        )
        final_descent_action_reward = (
            2.5
            * action_down
            * press_height_gate
            * ready_to_press_gate
            * pre_contact
            * no_touch
        )
        controlled_approach_reward = (
            4.0
            * xy_aligned_gate
            * torch.clamp(1.0 - torch.abs(lift_height - press_lift_target) / 0.040, 0.0, 1.0)
            * controlled_press_quality
            * task_grasped
            * pre_print
            * pre_contact
        )

        force_progress = torch.clamp(press_force / (self.press_force_min + 1e-6), 0.0, 1.0)
        force_progress_shaped = torch.sqrt(force_progress)
        force_target_progress = torch.clamp(press_force / (self.press_force_target + 1e-6), 0.0, 1.0)
        force_to_target_progress = torch.clamp(
            (press_force - self.press_force_min)
            / (self.press_force_target - self.press_force_min + 1e-6),
            0.0,
            1.0,
        )
        force_to_target_shaped = torch.sqrt(force_to_target_progress)
        force_target_error = (
            press_force - float(self.press_force_target)
        ) / float(self.press_force_target_tolerance)
        force_target_quality = torch.exp(-(force_target_error**2))
        tcp_force_progress = torch.clamp(tcp_z_force / (self.press_force_min + 1e-6), 0.0, 1.0)
        contact_progress = torch.sqrt(torch.clamp(press_force / (float(self.press_force_progress_start) + 1e-6), 0.0, 1.0))
        min_force_reached = (press_force >= self.press_force_min).float()
        target_force_reached = (press_force >= self.press_force_target).float()
        below_target_force = (press_force < self.press_force_target).float()
        force_soft_excess = torch.clamp(
            (press_force - float(self.press_force_target))
            / (
                float(self.reward_press_force_soft_max)
                - float(self.press_force_target)
                + 1e-6
            ),
            0.0,
            1.0,
        )
        gentle_force_quality = 1.0 - force_soft_excess * force_soft_excess
        force_gate = (
            xy_contact_gate
            * near_paper
            * print_pose_quality
            * task_grasped
            * pre_print
            * gentle_force_quality
        )
        force_target_gate = force_gate * min_force_reached
        target_force_hold_scale = (
            min_force_reached
            * (0.30 + 0.70 * force_to_target_progress)
            * gentle_force_quality
        )
        contact_reward = 4.0 * contact_progress * force_gate
        force_build_reward = 5.0 * force_progress_shaped * force_gate
        force_target_reward = 6.0 * torch.sqrt(force_target_progress) * force_gate
        force_to_target_reward = 8.0 * force_to_target_shaped * force_target_gate
        force_target_band_reward = 18.0 * force_target_quality * force_target_gate
        min_force_reward = 5.0 * min_force_reached * force_gate
        target_force_reward = 8.0 * target_force_reached * force_gate * gentle_force_quality
        tcp_force_reward = 1.5 * torch.sqrt(tcp_force_progress) * force_gate
        target_press_action_reward = (
            3.0
            * action_down
            * below_target_force
            * force_target_gate
            * controlled_press_quality
        )
        clean_contact_gate = stamp_face_contact_ok * stamp_no_slide * stamp_press_center_in_place
        face_contact_reward = (
            10.0
            * face_contact_quality
            * touch_quality
            * xy_contact_gate
            * near_paper
            * gentle_force_quality
            * task_grasped
            * pre_print
        )
        no_slide_reward = (
            12.0
            * tangent_speed_quality
            * touch_quality
            * xy_contact_gate
            * near_paper
            * gentle_force_quality
            * task_grasped
            * pre_print
        )
        clean_press_reward = (
            24.0
            * clean_press_quality
            * clean_contact_gate
            * target_force_hold_scale
            * force_gate
        )
        hold_fraction = (info["press_hold_steps"].float() / float(self.press_contact_hold_required)).clamp(0.0, 1.0)
        hold_quality = hold_fraction ** 2
        print_hold_fraction = (
            info["print_contact_steps"].float() / float(self.print_contact_hold_required)
        ).clamp(0.0, 1.0)
        print_hold_quality = print_hold_fraction ** 2
        print_contact_active = (info["print_contact_steps"].float() > 0).float()
        valid_press_contact = torch.clamp(stable_contact + print_contact_active, 0.0, 1.0)
        print_quality = print_progress ** 2
        settle_reward = 5.0 * xy_contact_gate * near_paper * slow_motion_quality * task_grasped * pre_print
        controlled_contact_reward = (
            8.0
            * touch_quality
            * controlled_press_quality
            * xy_contact_gate
            * near_paper
            * (0.25 + 0.75 * print_pose_quality)
            * gentle_force_quality
            * task_grasped
            * pre_print
        )
        press_center_hold_reward = (
            16.0
            * press_center_drift_quality
            * stamp_press_center_in_place
            * touch_quality
            * xy_contact_gate
            * near_paper
            * target_force_hold_scale
            * task_grasped
            * pre_print
        )
        stable_press_reward = (
            16.0
            * valid_press_contact
            * target_force_hold_scale
            * (0.35 + 0.65 * print_ready_quality)
            * task_grasped
            * pre_print
        )
        hold_reward = (
            30.0
            * (0.25 * hold_fraction + 0.75 * hold_quality)
            * stable_contact
            * target_force_hold_scale
            * task_grasped
            * pre_print
        )
        print_hold_reward = (
            58.0
            * (0.45 * print_hold_fraction + 0.55 * print_hold_quality)
            * print_contact_active
            * target_force_hold_scale
            * (0.35 + 0.65 * print_ready_quality)
            * task_grasped
            * pre_print
        )
        sustained_press_reward = (
            54.0
            * (0.20 * print_hold_fraction + 0.80 * print_hold_quality)
            * clean_press_quality
            * clean_contact_gate
            * target_force_hold_scale
            * valid_press_contact
            * task_grasped
            * pre_print
        )
        print_reward = (
            48.0
            * (0.35 * print_progress + 0.65 * print_quality)
            * (0.35 + 0.65 * print_ready_quality)
            * target_force_hold_scale
            * task_grasped
            * pre_print
        )
        angular_reward = 1.0 * angular_quality * xy_aligned_gate * near_paper * task_grasped * pre_print

        pre_print_reward = (
            grasp_reward
            + approach_reward
            + press_target_reward
            + xy_align_reward
            + height_reward
            + descent_reward
            + press_depth_reward
            + press_height_reward
            + press_band_milestone_reward
            + press_band_descent_reward
            + down_action_reward
            + press_band_action_reward
            + final_descent_action_reward
            + controlled_approach_reward
            + contact_reward
            + force_build_reward
            + force_target_reward
            + force_to_target_reward
            + force_target_band_reward
            + min_force_reward
            + target_force_reward
            + target_press_action_reward
            + face_contact_reward
            + no_slide_reward
            + clean_press_reward
            + controlled_contact_reward
            + press_center_hold_reward
            + settle_reward
            + stable_press_reward
            + hold_reward
            + print_hold_reward
            + sustained_press_reward
            + print_reward
            + pose_reward
            + fine_axis_reward
            + fine_yaw_reward
            + angular_reward
            + tcp_force_reward
        )

        post_print_base_reward = torch.full_like(pre_print_reward, 75.0)

        post_print_grasp_reward = 8.0 * printed * task_grasped
        lift_progress = torch.clamp(
            (lift_height - press_lift_target) / (self.lift_height_target - press_lift_target + 1e-6),
            0.0,
            1.0,
        )
        lift_under_max = (lift_height <= float(self.lift_height_max)).float()
        lift_target_quality = torch.exp(
            -((lift_height - self.lift_height_target) / self.lift_height_sigma) ** 2
        )
        lift_window_quality = lift_ok * (0.35 + 0.65 * lift_target_quality)
        lift_progress_reward = 14.0 * lift_progress * lift_under_max * printed * task_grasped
        lift_action_reward = (
            4.0
            * action_up
            * printed
            * task_grasped
            * (lift_height < float(self.lift_height_min)).float()
        )
        lift_target_reward = 28.0 * lift_target_quality * printed * task_grasped
        lift_window_reward = 22.0 * lift_window_quality * printed * task_grasped
        post_static_reward = 28.0 * lift_ok * robot_static * printed * task_grasped
        camera_tx, camera_ty = self._offset_world(*self.paper_local_xy)
        camera_eye_xy = torch.tensor(
            [camera_tx + 0.40, camera_ty - 0.36],
            device=self.device,
            dtype=torch.float32,
        ).view(1, 2)
        print_xy = torch.where(
            (printed > 0.5).unsqueeze(1),
            self._stamp_print_pos[:, :2],
            self.paper.pose.p[:, :2],
        )
        camera_away_dir_xy = print_xy - camera_eye_xy
        camera_away_dir_xy = camera_away_dir_xy / torch.clamp(
            torch.linalg.norm(camera_away_dir_xy, dim=1, keepdim=True),
            min=1e-6,
        )
        stamp_camera_retreat = (
            (self.stamp.pose.p[:, :2] - print_xy) * camera_away_dir_xy
        ).sum(dim=1)
        tcp_camera_retreat = (
            (self.agent.tcp.pose.p[:, :2] - print_xy) * camera_away_dir_xy
        ).sum(dim=1)
        camera_clearance_dist = torch.minimum(stamp_camera_retreat, tcp_camera_retreat)
        camera_clearance_progress = torch.clamp(
            (
                camera_clearance_dist
                - float(self.post_print_camera_clearance_start)
            )
            / (
                float(self.post_print_camera_clearance_target)
                - float(self.post_print_camera_clearance_start)
                + 1e-6
            ),
            0.0,
            1.0,
        )
        camera_clearance_quality = camera_clearance_progress * camera_clearance_progress * (
            3.0 - 2.0 * camera_clearance_progress
        )
        camera_clearance_progress_reward = (
            14.0
            * camera_clearance_quality
            * lift_progress
            * printed
            * task_grasped
        )
        camera_clearance_window_reward = (
            10.0
            * camera_clearance_quality
            * lift_window_quality
            * printed
            * task_grasped
        )
        post_print_reward = (
            post_print_grasp_reward
            + lift_progress_reward
            + lift_action_reward
            + lift_target_reward
            + lift_window_reward
            + camera_clearance_progress_reward
            + camera_clearance_window_reward
            + post_static_reward
        )

        reward = torch.where(
            printed > 0.5,
            post_print_base_reward + post_print_reward,
            pre_print_reward,
        )
        reward = torch.where(info["success"], torch.full_like(reward, 180.0), reward)
        reward = torch.where(
            stamp_damaged > 0.5,
            torch.minimum(reward, torch.full_like(reward, -20.0)),
            reward,
        )
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs, action, info) / float(self._reward_normalize_scale)
