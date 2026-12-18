# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Portions adapted from ManiSkill (https://github.com/haosulab/ManiSkill), Apache-2.0 License.

from __future__ import annotations

from copy import deepcopy
from typing import Any, Union

import numpy as np
import sapien
import torch
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.geometry import rotation_conversions
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose

from .base_env import ForceLabTableBaseEnv


class USBInsertionBaseEnv(ForceLabTableBaseEnv):

    PHYSICS_PROFILES = ("planning",)

    usb_half_size = (0.0075, 0.003, 0.025)
    usb_color = [0.05, 0.05, 0.05, 1.0]
    usb_static_friction = 2.0
    usb_dynamic_friction = 1.5
    usb_restitution = 0.0

    port_outer_half = (0.03, 0.03, 0.03)
    port_hole_depth = 0.013
    hole_clearance = 0.001
    insertion_depth = 0.012
    orientation_thresh = np.deg2rad(12.0)
    cross_section_orientation_thresh = np.deg2rad(12.0)
    preinsert_xy_thresh = 0.010
    insert_orientation_thresh = np.deg2rad(15.0)
    max_progress_per_step = 0.003
    progress_reward_weight = 7.0
    aligned_stall_penalty = 2.5
    backtrack_tolerance = 0.002
    backtrack_penalty_weight = 18.0

    port_local_xy = (0.08, 0.10)
    usb_init_yaw_jitter_deg = 45.0

    insertion_spring_enabled = True
    insertion_spring_plateau_force = 2.0
    insertion_spring_detent_force = 3.5
    insertion_spring_entry_ramp_depth = 0.002
    insertion_spring_detent_start_depth = 0.009
    insertion_spring_velocity_damping = 15.0
    insertion_spring_max_damping_force = 0.50
    insertion_spring_alignment_deg = 8.0

    @staticmethod
    def _normalize_physics_profile(value: str) -> str:
        profile = str(value).strip().lower().replace("-", "_")
        if profile not in USBInsertionBaseEnv.PHYSICS_PROFILES:
            raise ValueError(
                f"unknown USBInsertion physics_profile={value!r}; expected one of "
                f"{USBInsertionBaseEnv.PHYSICS_PROFILES}"
            )
        return profile

    @property
    def _default_sim_config(self):
        config = super()._default_sim_config
        config.sim_freq = 400
        config.control_freq = 20
        config.scene_config.contact_offset = 0.002
        config.scene_config.rest_offset = 0.0
        config.scene_config.solver_position_iterations = 32
        config.scene_config.solver_velocity_iterations = 4
        config.scene_config.enable_ccd = True
        return config

    @staticmethod
    def _world_align_quat_wxyz() -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]

    def _usb_port_quat_batch(self, b: int) -> torch.Tensor:
        q = self._world_align_quat_wxyz()
        return torch.tensor(q, device=self.device, dtype=torch.float32).unsqueeze(0).repeat(b, 1)

    def _z_yaw_quat_batch(self, yaw: torch.Tensor) -> torch.Tensor:
        half = 0.5 * yaw
        q = torch.zeros((yaw.shape[0], 4), device=self.device, dtype=torch.float32)
        q[:, 0] = torch.cos(half)
        q[:, 3] = torch.sin(half)
        return q

    def _sync_gpu_after_robot_state_update(self):
        if getattr(self, "gpu_sim_enabled", False):
            self.scene._gpu_apply_all()
            self.scene.px.gpu_update_articulation_kinematics()
            self.scene._gpu_fetch_all()

    @staticmethod
    def _normalized_panda_gripper_action(finger_qpos_target: float) -> float:
        low, high = -0.01, 0.04
        cmd = float(np.clip(finger_qpos_target, low, high))
        mid = 0.5 * (low + high)
        half_span = 0.5 * (high - low)
        return float(np.clip((cmd - mid) / half_span, -1.0, 1.0))

    def __init__(
        self,
        *args,
        physics_profile: str = "planning",
        robot_init_qpos_noise: float = 0.01,
        keep_gripper_gently_closed: bool = False,
        grasp_hold_width: float = 0.0036,
        usb_init_yaw_jitter_deg: float | None = None,
        usb_use_explicit_material: bool | None = None,
        usb_static_friction: float | None = None,
        usb_dynamic_friction: float | None = None,
        usb_restitution: float | None = None,
        insertion_spring_enabled: bool | None = None,
        insertion_spring_plateau_force: float | None = None,
        insertion_spring_detent_force: float | None = None,
        insertion_spring_velocity_damping: float | None = None,
        **kwargs,
    ):
        self.physics_profile = self._normalize_physics_profile(physics_profile)
        self.robot_init_qpos_noise_episode = float(robot_init_qpos_noise)
        self.keep_gripper_gently_closed = bool(keep_gripper_gently_closed)
        self.grasp_hold_width = float(grasp_hold_width)
        if usb_init_yaw_jitter_deg is not None:
            self.usb_init_yaw_jitter_deg = float(usb_init_yaw_jitter_deg)
        if usb_use_explicit_material is None:
            usb_use_explicit_material = self.physics_profile == "planning"
        self.usb_use_explicit_material = bool(usb_use_explicit_material)
        if usb_static_friction is not None:
            self.usb_static_friction = float(usb_static_friction)
        if usb_dynamic_friction is not None:
            self.usb_dynamic_friction = float(usb_dynamic_friction)
        if usb_restitution is not None:
            self.usb_restitution = float(usb_restitution)
        if insertion_spring_enabled is None:
            insertion_spring_enabled = self.physics_profile == "planning"
        if insertion_spring_enabled is not None:
            self.insertion_spring_enabled = bool(insertion_spring_enabled)
        if insertion_spring_plateau_force is not None:
            self.insertion_spring_plateau_force = float(
                insertion_spring_plateau_force
            )
        if insertion_spring_detent_force is not None:
            self.insertion_spring_detent_force = float(insertion_spring_detent_force)
        if insertion_spring_velocity_damping is not None:
            self.insertion_spring_velocity_damping = float(
                insertion_spring_velocity_damping
            )
        super().__init__(
            *args,
            robot_init_qpos_noise=self.robot_init_qpos_noise_episode,
            **kwargs,
        )

    @property
    def _default_sensor_configs(self):
        tx, ty = self._offset_world(0.05, 0.08)
        target = [tx, ty, self.table_height + 0.04]
        eye = [
            target[0] + (0.98 - target[0]) * 0.85,
            target[1] + (-0.62 - target[1]) * 0.85,
            target[2] + (1.10 - target[2]) * 0.85,
        ]
        pose = sapien_utils.look_at(
            eye=eye,
            target=target,
        )
        return [CameraConfig("base_camera", pose, 224, 224, 0.9, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        tx, ty = self._offset_world(0.05, 0.08)
        target = [tx, ty, self.table_height + 0.04]
        eye = [
            target[0] + (0.98 - target[0]) * 0.85,
            target[1] + (-0.62 - target[1]) * 0.85,
            target[2] + (1.10 - target[2]) * 0.85,
        ]
        pose = sapien_utils.look_at(
            eye=eye,
            target=target,
        )
        return CameraConfig("render_camera", pose, 1024, 768, 0.9, 0.01, 100)

    def _build_port_with_top_hole(self):
        builder = self.scene.create_actor_builder()
        hx, hy, hz = (float(v) for v in self.port_outer_half)
        usb_hx, usb_hy, _ = (float(v) for v in self.usb_half_size)
        hole_hx = usb_hx + self.hole_clearance
        hole_hy = usb_hy + self.hole_clearance
        hole_depth = float(self.port_hole_depth)

        silver_mat = sapien.render.RenderMaterial(base_color=[0.78, 0.78, 0.80, 1.0])
        silver_mat.set_metallic(0.85)
        silver_mat.set_roughness(0.22)

        solid_height = 2 * hz - hole_depth
        bottom_half_z = solid_height / 2.0
        bottom_center_z = -hz + bottom_half_z
        builder.add_box_collision(
            pose=sapien.Pose([0.0, 0.0, bottom_center_z]),
            half_size=[hx, hy, bottom_half_z],
        )
        builder.add_box_visual(
            pose=sapien.Pose([0.0, 0.0, bottom_center_z]),
            half_size=[hx, hy, bottom_half_z],
            material=silver_mat,
        )

        top_band_half_z = hole_depth / 2.0
        top_band_center_z = hz - top_band_half_z
        wall_x_half = (hx - hole_hx) / 2.0
        wall_y_half = (hy - hole_hy) / 2.0

        for sx in (-1.0, 1.0):
            cx = sx * (hole_hx + wall_x_half)
            builder.add_box_collision(
                pose=sapien.Pose([cx, 0.0, top_band_center_z]),
                half_size=[wall_x_half, hy, top_band_half_z],
            )
            builder.add_box_visual(
                pose=sapien.Pose([cx, 0.0, top_band_center_z]),
                half_size=[wall_x_half, hy, top_band_half_z],
                material=silver_mat,
            )
        for sy in (-1.0, 1.0):
            cy = sy * (hole_hy + wall_y_half)
            builder.add_box_collision(
                pose=sapien.Pose([0.0, cy, top_band_center_z]),
                half_size=[hole_hx, wall_y_half, top_band_half_z],
            )
            builder.add_box_visual(
                pose=sapien.Pose([0.0, cy, top_band_center_z]),
                half_size=[hole_hx, wall_y_half, top_band_half_z],
                material=silver_mat,
            )
        return builder

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        with torch.device(self.device):
            usb_builder = self.scene.create_actor_builder()
            if self.usb_use_explicit_material:
                usb_physical_material = sapien.pysapien.physx.PhysxMaterial(
                    static_friction=float(self.usb_static_friction),
                    dynamic_friction=float(self.usb_dynamic_friction),
                    restitution=float(self.usb_restitution),
                )
                usb_builder.add_box_collision(
                    half_size=list(self.usb_half_size),
                    material=usb_physical_material,
                )
            else:
                usb_builder.add_box_collision(half_size=list(self.usb_half_size))
            usb_mat = sapien.render.RenderMaterial(base_color=self.usb_color)
            usb_mat.set_roughness(0.72)
            usb_builder.add_box_visual(half_size=list(self.usb_half_size), material=usb_mat)
            usb_builder.set_initial_pose(
                sapien.Pose(
                    p=[self.table_xy[0], self.table_xy[1], self.table_height + self.usb_half_size[2]]
                )
            )
            self.usb = usb_builder.build("usb")

            port_builder = self._build_port_with_top_hole()
            px, py = self._offset_world(*self.port_local_xy)
            port_builder.set_initial_pose(
                sapien.Pose(
                    p=[px, py, self.table_height + self.port_outer_half[2]],
                    q=self._world_align_quat_wxyz(),
                )
            )
            self.port = port_builder.build_kinematic("usb_port")

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        self._sync_gpu_after_robot_state_update()
        with torch.device(self.device):
            n = int(self.num_envs)
            r = len(env_idx)
            yaw_span = np.deg2rad(float(self.usb_init_yaw_jitter_deg))
            usb_yaw_sub = (
                torch.rand((r,), device=self.device, dtype=torch.float32) * 2.0 - 1.0
            ) * yaw_span

            qpos = self.agent.robot.get_qpos().clone()
            qpos[env_idx, 6] -= usb_yaw_sub
            qpos[env_idx, -2:] = self.grasp_hold_width
            self.agent.robot.set_qpos(qpos[env_idx])
            self._sync_gpu_after_robot_state_update()

            p1 = self.agent.finger1pad_link.pose.p
            p2 = self.agent.finger2pad_link.pose.p
            pad_mid = 0.5 * (p1 + p2)
            tcp_p = self.agent.tcp.pose.p
            v = pad_mid - tcp_p
            vn = torch.linalg.norm(v, dim=-1, keepdim=True) + 1e-8
            usb_pos = pad_mid + (v / vn) * 0.012
            p_keep = self.usb.pose.p.clone()
            q_keep = self.usb.pose.q.clone()
            q_yaw_sub = self._z_yaw_quat_batch(usb_yaw_sub)
            p_keep[env_idx] = usb_pos[env_idx]
            q_keep[env_idx] = q_yaw_sub
            self.usb.set_pose(Pose.create_from_pq(p_keep[env_idx], q_keep[env_idx]))

            px, py = self._offset_world(*self.port_local_xy)
            port_pos = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
            port_pos[:, 0] = px
            port_pos[:, 1] = py
            port_pos[:, 2] = self.table_height + self.port_outer_half[2]
            port_quat = self._usb_port_quat_batch(n)
            self.port.set_pose(
                Pose.create_from_pq(port_pos[env_idx], port_quat[env_idx])
            )

            if (
                not hasattr(self, "max_usb_insertion_depth_so_far")
                or self.max_usb_insertion_depth_so_far.shape[0] != n
            ):
                self.max_usb_insertion_depth_so_far = torch.zeros(
                    (n,), device=self.device, dtype=torch.float32
                )
            reset_depth = self.has_usb_inserted()[2].detach()
            self.max_usb_insertion_depth_so_far[env_idx] = reset_depth[env_idx]

            if hasattr(self, "_usb_reward_prev_tip_depth"):
                self._usb_reward_prev_tip_depth[env_idx] = reset_depth[env_idx]
            if hasattr(self, "_usb_reward_prev_xy_dist"):
                self._usb_reward_prev_xy_dist[env_idx] = self._usb_insertion_geometry()[
                    "tip_xy_dist"
                ][env_idx].detach()

            if (
                not hasattr(self, "insertion_spring_force_n")
                or self.insertion_spring_force_n.shape[0] != n
            ):
                self.insertion_spring_force_n = torch.zeros(
                    (n,), device=self.device, dtype=torch.float32
                )
                self.insertion_spring_velocity_mps = torch.zeros_like(
                    self.insertion_spring_force_n
                )
            else:
                self.insertion_spring_force_n[env_idx] = 0.0
                self.insertion_spring_velocity_mps[env_idx] = 0.0

    @staticmethod
    def _smoothstep01(x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    def _compute_insertion_spring_force(self) -> tuple[torch.Tensor, torch.Tensor]:
        geom = self._usb_insertion_geometry()
        depth = geom["tip_depth"]
        tip_local = geom["usb_tip_in_port"]

        port_rot = rotation_conversions.quaternion_to_matrix(self.port.pose.q)
        port_axis_world = port_rot[:, :, 2]
        insertion_speed = -(
            self.usb.linear_velocity * port_axis_world
        ).sum(dim=1)

        entry_depth = max(float(self.insertion_spring_entry_ramp_depth), 1e-6)
        entry = self._smoothstep01(depth / entry_depth)
        detent_span = max(
            float(self.insertion_depth)
            - float(self.insertion_spring_detent_start_depth),
            1e-6,
        )
        detent = self._smoothstep01(
            (depth - float(self.insertion_spring_detent_start_depth)) / detent_span
        )
        force = float(self.insertion_spring_plateau_force) * entry
        force = force + (
            float(self.insertion_spring_detent_force)
            - float(self.insertion_spring_plateau_force)
        ) * detent

        damping = (
            float(self.insertion_spring_velocity_damping)
            * insertion_speed.clamp(min=0.0)
        ).clamp(max=float(self.insertion_spring_max_damping_force))
        force = force + damping

        usb_hx, usb_hy, _ = (float(v) for v in self.usb_half_size)
        hole_hx = usb_hx + float(self.hole_clearance)
        hole_hy = usb_hy + float(self.hole_clearance)
        center_ok = (
            tip_local[:, 0].abs() <= hole_hx - usb_hx + 5e-4
        ) & (
            tip_local[:, 1].abs() <= hole_hy - usb_hy + 5e-4
        )
        align_cos = np.cos(np.deg2rad(float(self.insertion_spring_alignment_deg)))
        aligned = (
            geom["cos_align"] >= align_cos
        ) & (
            geom["cos_cross_section_align"] >= align_cos
        )
        depth_ok = (depth > 0.0) & (depth <= float(self.port_hole_depth))
        active = center_ok & aligned & depth_ok
        return torch.where(active, force, torch.zeros_like(force)), insertion_speed

    def _before_simulation_step(self):
        super()._before_simulation_step()
        if not bool(self.insertion_spring_enabled):
            return
        if self.scene.gpu_sim_enabled:
            self.scene.px.gpu_fetch_rigid_dynamic_data()
        spring_force, insertion_speed = self._compute_insertion_spring_force()
        port_rot = rotation_conversions.quaternion_to_matrix(self.port.pose.q)
        port_axis_world = port_rot[:, :, 2]
        self.usb.apply_force(port_axis_world * spring_force.unsqueeze(-1))
        self.insertion_spring_force_n = spring_force.detach()
        self.insertion_spring_velocity_mps = insertion_speed.detach()

    @property
    def usb_tip_pos(self):
        usb_rot = rotation_conversions.quaternion_to_matrix(self.usb.pose.q)
        usb_axis = usb_rot[:, :, 2]
        return self.usb.pose.p - usb_axis * float(self.usb_half_size[2])

    def _usb_port_orientation_geometry(self):
        usb_rot = rotation_conversions.quaternion_to_matrix(self.usb.pose.q)
        port_rot = rotation_conversions.quaternion_to_matrix(self.port.pose.q)
        usb_width_axis_world = usb_rot[:, :, 0]
        usb_thickness_axis_world = usb_rot[:, :, 1]
        usb_insert_axis_world = usb_rot[:, :, 2]
        port_width_axis_world = port_rot[:, :, 0]
        port_thickness_axis_world = port_rot[:, :, 1]
        port_insert_axis_world = port_rot[:, :, 2]

        cos_axis = (
            usb_insert_axis_world * port_insert_axis_world
        ).sum(dim=1).clamp(-1.0, 1.0).abs()
        cos_width = (
            usb_width_axis_world * port_width_axis_world
        ).sum(dim=1).clamp(-1.0, 1.0).abs()
        cos_thickness = (
            usb_thickness_axis_world * port_thickness_axis_world
        ).sum(dim=1).clamp(-1.0, 1.0).abs()
        cos_cross_section = torch.minimum(cos_width, cos_thickness)

        axis_ok = cos_axis > np.cos(self.orientation_thresh)
        cross_section_ok = cos_cross_section > np.cos(self.cross_section_orientation_thresh)
        orientation_ok = axis_ok & cross_section_ok
        return dict(
            orientation_ok=orientation_ok,
            axis_ok=axis_ok,
            cross_section_ok=cross_section_ok,
            cos_align=cos_axis,
            cos_width_align=cos_width,
            cos_thickness_align=cos_thickness,
            cos_cross_section_align=cos_cross_section,
        )

    def has_usb_inserted(self):
        usb_tip_in_port = (self.port.pose.inv() * Pose.create_from_pq(p=self.usb_tip_pos)).p
        orient = self._usb_port_orientation_geometry()
        orientation_ok = orient["orientation_ok"]

        usb_hx, usb_hy, _ = (float(v) for v in self.usb_half_size)
        hole_hx = usb_hx + self.hole_clearance
        hole_hy = usb_hy + self.hole_clearance
        xy_ok = (
            (usb_tip_in_port[:, 0].abs() <= (hole_hx - usb_hx + 5e-4))
            & (usb_tip_in_port[:, 1].abs() <= (hole_hy - usb_hy + 5e-4))
        )

        port_top_z_local = float(self.port_outer_half[2])
        tip_depth = port_top_z_local - usb_tip_in_port[:, 2]
        depth_ok = tip_depth >= self.insertion_depth
        inserted = xy_ok & depth_ok & orientation_ok
        return inserted, usb_tip_in_port, tip_depth

    def _usb_insertion_geometry(self):
        inserted, tip_local, tip_depth = self.has_usb_inserted()
        orient = self._usb_port_orientation_geometry()

        xy_dist = torch.linalg.norm(tip_local[:, :2], dim=1)
        usb_hx, usb_hy, _ = (float(v) for v in self.usb_half_size)
        hole_hx = usb_hx + float(self.hole_clearance)
        hole_hy = usb_hy + float(self.hole_clearance)
        xy_tol_x = hole_hx - usb_hx + 5e-4
        xy_tol_y = hole_hy - usb_hy + 5e-4
        xy_insert_ok = (tip_local[:, 0].abs() <= xy_tol_x) & (tip_local[:, 1].abs() <= xy_tol_y)
        preinsert_xy_ok = xy_dist <= float(self.preinsert_xy_thresh)

        return dict(
            inserted=inserted,
            usb_tip_in_port=tip_local,
            tip_depth=tip_depth,
            tip_xy_dist=xy_dist,
            xy_insert_ok=xy_insert_ok,
            preinsert_xy_ok=preinsert_xy_ok,
            orientation_ok=orient["orientation_ok"],
            axis_ok=orient["axis_ok"],
            cross_section_ok=orient["cross_section_ok"],
            cos_align=orient["cos_align"],
            cos_width_align=orient["cos_width_align"],
            cos_thickness_align=orient["cos_thickness_align"],
            cos_cross_section_align=orient["cos_cross_section_align"],
        )

    def evaluate(self):
        geom = self._usb_insertion_geometry()
        inserted = geom["inserted"]
        robot_static = torch.linalg.norm(self.agent.robot.get_qvel(), axis=1) < 0.2
        spring_force = getattr(
            self,
            "insertion_spring_force_n",
            torch.zeros_like(geom["tip_depth"]),
        )
        insertion_speed = getattr(
            self,
            "insertion_spring_velocity_mps",
            torch.zeros_like(geom["tip_depth"]),
        )
        return {
            "success": inserted & robot_static,
            "inserted": inserted,
            "robot_static": robot_static,
            "usb_tip_in_port": geom["usb_tip_in_port"],
            "tip_depth": geom["tip_depth"],
            "tip_xy_dist": geom["tip_xy_dist"],
            "xy_insert_ok": geom["xy_insert_ok"],
            "preinsert_xy_ok": geom["preinsert_xy_ok"],
            "orientation_ok": geom["orientation_ok"],
            "axis_ok": geom["axis_ok"],
            "cross_section_ok": geom["cross_section_ok"],
            "cos_align": geom["cos_align"],
            "cos_width_align": geom["cos_width_align"],
            "cos_thickness_align": geom["cos_thickness_align"],
            "cos_cross_section_align": geom["cos_cross_section_align"],
            "insertion_spring_force_n": spring_force,
            "insertion_spring_velocity_mps": insertion_speed,
        }

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            obs.update(
                usb_pose=self.usb.pose.raw_pose,
                port_pose=self.port.pose.raw_pose,
                usb_tip_pos=self.usb_tip_pos,
                tcp_to_usb_pos=self.usb.pose.p - self.agent.tcp.pose.p,
                usb_tip_in_port=info["usb_tip_in_port"],
                tip_xy_dist=info["tip_xy_dist"].unsqueeze(-1),
                tip_depth=info["tip_depth"].unsqueeze(-1),
                preinsert_xy_ok=info["preinsert_xy_ok"].unsqueeze(-1),
                xy_insert_ok=info["xy_insert_ok"].unsqueeze(-1),
                orientation_ok=info["orientation_ok"].unsqueeze(-1),
                axis_ok=info["axis_ok"].unsqueeze(-1),
                cross_section_ok=info["cross_section_ok"].unsqueeze(-1),
                cos_align=info["cos_align"].unsqueeze(-1),
                cos_width_align=info["cos_width_align"].unsqueeze(-1),
                cos_thickness_align=info["cos_thickness_align"].unsqueeze(-1),
                cos_cross_section_align=info["cos_cross_section_align"].unsqueeze(-1),
                insertion_spring_force_n=info["insertion_spring_force_n"].unsqueeze(-1),
                insertion_spring_velocity_mps=info[
                    "insertion_spring_velocity_mps"
                ].unsqueeze(-1),
            )
        return obs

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
        result = super().step(action)
        self._update_progress_state()
        return result

    def _ensure_progress_state(self):
        if (
            not hasattr(self, "max_usb_insertion_depth_so_far")
            or self.max_usb_insertion_depth_so_far.shape[0] != self.num_envs
        ):
            self.max_usb_insertion_depth_so_far = torch.zeros(
                (self.num_envs,), device=self.device, dtype=torch.float32
            )

    def _update_progress_state(self):
        self._ensure_progress_state()
        tip_depth = self.has_usb_inserted()[2]
        self.max_usb_insertion_depth_so_far = torch.maximum(
            self.max_usb_insertion_depth_so_far,
            tip_depth.detach(),
        )

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        eval_info = self.evaluate()
        info = {**info, **eval_info}
        inserted = info["inserted"]
        tip_local = info["usb_tip_in_port"]
        tip_depth = info["tip_depth"]
        tip_xy_dist = info["tip_xy_dist"]
        xy_insert_ok = info["xy_insert_ok"].float()
        dev = self.device
        b = self.num_envs

        cos_align = info["cos_align"]
        ori_thr = float(np.cos(self.orientation_thresh))
        axis_u = torch.clamp((cos_align - ori_thr) / (1.0 - ori_thr + 1e-6), 0.0, 1.0)
        cos_cross_section = info["cos_cross_section_align"]
        cross_ori_thr = float(np.cos(self.cross_section_orientation_thresh))
        cross_orient_u = torch.clamp(
            (cos_cross_section - cross_ori_thr) / (1.0 - cross_ori_thr + 1e-6),
            0.0,
            1.0,
        )
        orient_u = axis_u * cross_orient_u

        usb_hx, usb_hy, _ = (float(v) for v in self.usb_half_size)
        hole_hx = usb_hx + float(self.hole_clearance)
        hole_hy = usb_hy + float(self.hole_clearance)
        entry_radial = tip_xy_dist
        entry_dist = torch.linalg.norm(
            torch.stack([tip_local[:, 0], tip_local[:, 1], torch.relu(-tip_depth)], dim=1),
            dim=1,
        )
        radial_score = torch.exp(-85.0 * entry_radial)
        entry_score = torch.exp(-45.0 * entry_dist)
        approach_span = 0.055
        approach_depth_u = torch.clamp(
            (tip_depth + approach_span) / (approach_span + 1e-6),
            0.0,
            1.0,
        )
        depth_u = torch.clamp(
            tip_depth / (float(self.insertion_depth) + 1e-6),
            0.0,
            1.0,
        )
        insert_gate_bool = (
            info["xy_insert_ok"]
            & (cos_align > np.cos(self.insert_orientation_thresh))
            & (cos_cross_section > np.cos(self.insert_orientation_thresh))
        )
        near_entry_bool = (
            (entry_radial < 0.010)
            & (torch.relu(-tip_depth) < 0.030)
            & (cos_align > np.cos(np.deg2rad(20.0)))
            & (cos_cross_section > np.cos(np.deg2rad(20.0)))
        )
        insert_gate = insert_gate_bool.float()
        near_entry = near_entry_bool.float()

        tcp_tip_dist = torch.linalg.norm(self.agent.tcp.pose.p - self.usb_tip_pos, dim=1)
        r_track = 0.20 * torch.exp(-20.0 * tcp_tip_dist)

        if getattr(self, "keep_gripper_gently_closed", False):
            carry = torch.ones((b,), device=dev, dtype=torch.float32)
        else:
            carry = self.agent.is_grasping(self.usb, max_angle=40).float()
        gate = 0.18 + 0.82 * carry

        r_approach = (
            1.5 * radial_score
            + 1.8 * entry_score
            + near_entry * (1.0 * approach_depth_u + 0.8 * orient_u)
        )
        r_insert = insert_gate * (2.0 + 18.0 * depth_u)
        r_geom = gate * (r_approach + r_insert)

        wrong_depth_u = torch.clamp(
            tip_depth / (float(self.insertion_depth) + 1e-6),
            0.0,
            1.5,
        ) * (1.0 - xy_insert_ok)
        table_stab_penalty = (
            8.0
            * torch.clamp(tip_depth / (float(self.insertion_depth) + 1e-6), 0.0, 4.0)
            * (1.0 - insert_gate)
        )
        far_below_penalty = 20.0 * wrong_depth_u.pow(2)

        self._ensure_progress_state()
        max_depth_before = self.max_usb_insertion_depth_so_far.clone()
        positive_new_progress = torch.relu(tip_depth - max_depth_before)
        clipped_new_progress = torch.clamp(
            positive_new_progress,
            0.0,
            float(self.max_progress_per_step),
        )
        progress_ratio = clipped_new_progress / (float(self.max_progress_per_step) + 1e-8)
        r_new_depth_progress = (
            float(self.progress_reward_weight)
            * progress_ratio
            * insert_gate
            * (max_depth_before < float(self.insertion_depth)).float()
            * gate
        )
        large_backtrack = torch.relu(
            max_depth_before - tip_depth - float(self.backtrack_tolerance)
        )
        backtrack_penalty = gate * float(self.backtrack_penalty_weight) * large_backtrack

        if not hasattr(self, "_usb_reward_prev_tip_depth"):
            self._usb_reward_prev_tip_depth = torch.zeros(b, device=dev)
        if not hasattr(self, "_usb_reward_prev_xy_dist"):
            self._usb_reward_prev_xy_dist = torch.zeros(b, device=dev)
        if hasattr(self, "_elapsed_steps"):
            es = self._elapsed_steps
            if isinstance(es, torch.Tensor) and es.numel() > 0:
                first_r = es == 1
                if bool(first_r.any().item()):
                    self._usb_reward_prev_tip_depth = torch.where(
                        first_r, tip_depth.detach(), self._usb_reward_prev_tip_depth
                    )
                    self._usb_reward_prev_xy_dist = torch.where(
                        first_r, tip_xy_dist.detach(), self._usb_reward_prev_xy_dist
                    )

        step_in = tip_depth - self._usb_reward_prev_tip_depth
        step_xy = self._usb_reward_prev_xy_dist - tip_xy_dist
        self._usb_reward_prev_tip_depth = tip_depth.clone().detach()
        self._usb_reward_prev_xy_dist = tip_xy_dist.clone().detach()

        r_xy_progress = (
            torch.clamp(step_xy, 0.0, 0.006)
            * gate
            * (1.0 - torch.clamp(depth_u.detach(), 0.0, 1.0))
            * 35.0
        )
        r_progress = r_xy_progress + r_new_depth_progress

        idle_vel = torch.linalg.norm(self.agent.robot.get_qvel(), dim=1)
        r_smooth = -0.02 * idle_vel.clamp(max=2.0)
        aligned_but_not_inserted = (
            insert_gate_bool
            & (tip_depth < 0.002)
            & (idle_vel < 0.18)
        ).float()
        stall_penalty = gate * aligned_but_not_inserted * float(self.aligned_stall_penalty)

        reward = r_track + r_geom + r_progress + r_smooth
        reward -= table_stab_penalty
        reward -= far_below_penalty
        reward -= stall_penalty
        reward -= backtrack_penalty
        reward += 6.5 * inserted.float()

        succ = eval_info["success"]
        reward = torch.where(~succ & inserted, reward + 3.6, reward)
        reward = torch.where(succ, torch.full_like(reward, 50.0), reward)

        reward = torch.where(torch.isfinite(reward), reward, torch.zeros_like(reward))
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs, action, info) / 50.0


ENV_ID = "USBInsertion"


@register_env(ENV_ID, max_episode_steps=320, asset_download_ids=["ReplicaCAD"])
class USBInsertionEnv(USBInsertionBaseEnv):

    _torch_rng_current_cuda_device_only = True

    hole_clearance = .0015
    planning_port_xy_jitter_m = .004
    planning_port_yaw_jitter_deg = 8.
    ee_position_action_scale_m = .005
    ee_rotation_action_scale_rad = .05
    carrier_xy_tolerance_m = .00020
    seating_force_min_n = 1.2
    seating_force_max_n = 3.2
    insertion_hold_steps = 10
    overload_force_n = 12.
    overload_duration_s = .15

    planning_camera_eye = (0.740, -0.560, 1.030)
    planning_camera_target = (0.340, -0.350, 0.840)
    planning_camera_width = 224
    planning_camera_height = 224
    planning_camera_fov_rad = 0.78

    planning_arm_stiffness = 1000.0
    planning_arm_damping = 100.0
    planning_arm_force_limit = 100.0

    planning_grasp_reset_width = 0.0076
    planning_grasp_hold_width = 0.0076

    planning_tool_mount_enabled = True
    planning_tool_mount_swing_stiffness = 100.0
    planning_tool_mount_swing_damping = 0.5
    planning_tool_mount_swing_impulse_limit_nms = 0.005

    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at(
            eye=list(self.planning_camera_eye),
            target=list(self.planning_camera_target),
        )
        return [
            CameraConfig(
                "base_camera",
                pose,
                self.planning_camera_width,
                self.planning_camera_height,
                self.planning_camera_fov_rad,
                0.01,
                100,
            )
        ]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at(
            eye=list(self.planning_camera_eye),
            target=list(self.planning_camera_target),
        )
        return CameraConfig(
            "render_camera",
            pose,
            512,
            512,
            self.planning_camera_fov_rad,
            0.01,
            100,
        )

    def __init__(
        self,
        *args,
        physics_profile: str = "planning",
        planning_port_xy_jitter_m: float | None = None,
        planning_port_yaw_jitter_deg: float | None = None,
        **kwargs,
    ):
        kwargs['insertion_spring_enabled'] = False
        profile = self._normalize_physics_profile(physics_profile)
        if profile != "planning":
            raise ValueError(
                "USBInsertion supports physics_profile='planning' only"
            )
        requested_control_mode = kwargs.setdefault(
            "control_mode", "pd_ee_delta_pose"
        )
        if requested_control_mode != "pd_ee_delta_pose":
            raise ValueError(
                "USBInsertion requires "
                "control_mode='pd_ee_delta_pose'"
            )
        if planning_port_xy_jitter_m is not None:
            if float(planning_port_xy_jitter_m) < 0.0:
                raise ValueError("planning_port_xy_jitter_m must be non-negative")
            self.planning_port_xy_jitter_m = float(planning_port_xy_jitter_m)
        if planning_port_yaw_jitter_deg is not None:
            if float(planning_port_yaw_jitter_deg) < 0.0:
                raise ValueError("planning_port_yaw_jitter_deg must be non-negative")
            self.planning_port_yaw_jitter_deg = float(
                planning_port_yaw_jitter_deg
            )
        kwargs.setdefault("keep_gripper_gently_closed", False)
        kwargs.setdefault("grasp_hold_width", self.planning_grasp_hold_width)
        kwargs.setdefault("usb_static_friction", 8.0)
        kwargs.setdefault("usb_dynamic_friction", 6.0)
        super().__init__(*args, physics_profile="planning", **kwargs)
        self._apply_arm_drive_properties()
        self._configure_usb_action_scale()

    def _apply_arm_drive_properties(self):
        arm_controller = self.agent.controller.controllers.get("arm")
        if arm_controller is None:
            raise RuntimeError("USBInsertion requires a named Panda arm controller")
        for joint in arm_controller.joints:
            joint.set_drive_properties(
                float(self.planning_arm_stiffness),
                float(self.planning_arm_damping),
                force_limit=float(self.planning_arm_force_limit),
            )

    def _after_reconfigure(self, options):
        super()._after_reconfigure(options)
        self._apply_arm_drive_properties()
        self._configure_usb_action_scale()

    def _configure_usb_action_scale(self):
        for combined in self.agent.controllers.values():
            arm = getattr(combined, 'controllers', {}).get('arm')
            if arm is None or not hasattr(arm.config, 'pos_lower'):
                continue
            if not getattr(arm.config, 'use_delta', True):
                continue
            arm.config = deepcopy(arm.config)
            arm.config.pos_lower = -self.ee_position_action_scale_m
            arm.config.pos_upper = self.ee_position_action_scale_m
            if hasattr(arm.config, 'rot_lower'):
                arm.config.rot_lower = -self.ee_rotation_action_scale_rad
                arm.config.rot_upper = self.ee_rotation_action_scale_rad
            arm._initialize_action_space()
            if arm._normalize_action:
                arm._clip_and_scale_action_space()

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        if not bool(self.planning_tool_mount_enabled):
            return

        local_p = np.asarray([0.0, 0.0, 0.0125], dtype=np.float32)
        root_half = float(2.0**-0.5)
        local_q = np.asarray(
            [0.0, root_half, -root_half, 0.0], dtype=np.float32
        )
        self._planning_mount_local_p = torch.as_tensor(
            local_p, dtype=torch.float32, device=self.device
        )
        self._planning_mount_local_q = torch.as_tensor(
            local_q, dtype=torch.float32, device=self.device
        )

        self.planning_tool_mount = self.scene.create_drive(
            self.agent.tcp,
            sapien.Pose(p=local_p.tolist(), q=local_q.tolist()),
            self.usb,
            sapien.Pose(),
        )
        self.planning_tool_mount.set_limit_x(0.0, 0.0)
        self.planning_tool_mount.set_limit_y(0.0, 0.0)
        self.planning_tool_mount.set_limit_z(0.0, 0.0)
        for drive in self.planning_tool_mount._objs:
            drive.set_limit_twist(0.0, 0.0)
            drive.set_drive_property_swing(
                float(self.planning_tool_mount_swing_stiffness),
                float(self.planning_tool_mount_swing_damping),
                force_limit=float(
                    self.planning_tool_mount_swing_impulse_limit_nms
                ),
                mode="force",
            )

    def _mounted_usb_pose(self) -> Pose:
        local_p = self._planning_mount_local_p.unsqueeze(0).expand(
            self.num_envs, -1
        )
        local_q = self._planning_mount_local_q.unsqueeze(0).expand(
            self.num_envs, -1
        )
        return self.agent.tcp.pose * Pose.create_from_pq(p=local_p, q=local_q)

    def reset(self, *args, **kwargs):
        obs, info = super().reset(*args, **kwargs)
        controller = self.agent.controller
        subcontrollers = getattr(controller, "controllers", None)
        if subcontrollers is None:
            subcontrollers = {"agent": controller}
        for subcontroller in subcontrollers.values():
            if (
                getattr(subcontroller, "sets_target_qpos", False)
                and hasattr(subcontroller, "set_drive_targets")
                and getattr(subcontroller, "_target_qpos", None) is not None
            ):
                subcontroller.set_drive_targets(subcontroller._target_qpos)
            if (
                getattr(subcontroller, "sets_target_qvel", False)
                and hasattr(subcontroller, "set_drive_velocity_targets")
                and getattr(subcontroller, "_target_qvel", None) is not None
            ):
                subcontroller.set_drive_velocity_targets(
                    subcontroller._target_qvel
                )
        if self.gpu_sim_enabled:
            if getattr(controller, "sets_target_qpos", False):
                self.scene.px.gpu_apply_articulation_target_position()
            if getattr(controller, "sets_target_qvel", False):
                self.scene.px.gpu_apply_articulation_target_velocity()
        return obs, info

    def _sample_reset_values(
        self, env_idx: torch.Tensor
    ) -> tuple[np.ndarray, np.ndarray]:
        indices = env_idx.detach().cpu().numpy().astype(np.int64).reshape(-1)
        port_xy = []
        port_yaw = []
        for index in indices:
            rng = self._batched_episode_rng[int(index)]
            span = float(self.planning_port_xy_jitter_m)
            port_xy.append(rng.uniform(-span, span, size=2))
            yaw_span = np.deg2rad(float(self.planning_port_yaw_jitter_deg))
            port_yaw.append(float(rng.uniform(-yaw_span, yaw_span)))
            _ = int(rng.randint(0, 2))
        return (
            np.asarray(port_xy, dtype=np.float32),
            np.asarray(port_yaw, dtype=np.float32),
        )

    def _step_index(self) -> torch.Tensor:
        if isinstance(self._elapsed_steps, torch.Tensor):
            return self._elapsed_steps.to(device=self.device, dtype=torch.int32)
        return torch.full(
            (self.num_envs,),
            int(self._elapsed_steps),
            device=self.device,
            dtype=torch.int32,
        )

    def _ensure_carrier_state(self):
        if hasattr(self, 'carrier_offset_xy_m'):
            return
        n, d = self.num_envs, self.device
        self.carrier_offset_xy_m = torch.zeros((n, 2), device=d)
        self.carrier_seat_depth_m = torch.full((n,), .010, device=d)
        self.carrier_lateral_stiffness = torch.full((n,), 2200., device=d)
        self.carrier_axial_stiffness = torch.full((n,), 2500., device=d)
        self.carrier_stratum = torch.zeros(n, device=d, dtype=torch.int64)
        self.carrier_force_local = torch.zeros((n, 3), device=d)
        self.carrier_seating_force = torch.zeros(n, device=d)
        self.carrier_overload_s = torch.zeros(n, device=d)
        self.carrier_damaged = torch.zeros(n, device=d, dtype=torch.bool)
        self.carrier_hold_count = torch.zeros(n, device=d, dtype=torch.int32)
        self.carrier_last_eval_step = torch.full((n,), -1, device=d, dtype=torch.int32)
        self.carrier_last_tip = torch.zeros((n, 3), device=d)
        self.carrier_tip_speed = torch.zeros(n, device=d)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        options = dict(options or {})
        hold_width = float(self.grasp_hold_width)
        self.grasp_hold_width = float(self.planning_grasp_reset_width)
        try:
            super()._initialize_episode(env_idx, options)
        finally:
            self.grasp_hold_width = hold_width
        if bool(self.planning_tool_mount_enabled):
            mounted_pose = self._mounted_usb_pose()
            self.usb.set_pose(
                Pose.create_from_pq(
                    mounted_pose.p[env_idx], mounted_pose.q[env_idx]
                )
            )
            self.usb.set_linear_velocity(
                torch.zeros((len(env_idx), 3), device=self.device)
            )
            self.usb.set_angular_velocity(
                torch.zeros((len(env_idx), 3), device=self.device)
            )
            self._sync_gpu_after_robot_state_update()
        port_jitter, port_yaw = self._sample_reset_values(env_idx)

        with torch.device(self.device):
            jitter = torch.as_tensor(port_jitter, dtype=torch.float32)
            yaw = torch.as_tensor(port_yaw, dtype=torch.float32)
            base_x, base_y = self._offset_world(*self.port_local_xy)
            c = float(np.cos(self.table_yaw))
            s = float(np.sin(self.table_yaw))
            port_position = self.port.pose.p[env_idx].clone()
            port_position[:, 0] = base_x + c * jitter[:, 0] - s * jitter[:, 1]
            port_position[:, 1] = base_y + s * jitter[:, 0] + c * jitter[:, 1]
            port_position[:, 2] = self.table_height + float(self.port_outer_half[2])
            port_quaternion = self._z_yaw_quat_batch(yaw)
            self.port.set_pose(Pose.create_from_pq(port_position, port_quaternion))

        geometry = self._usb_insertion_geometry()
        self.max_usb_insertion_depth_so_far[env_idx] = geometry["tip_depth"][env_idx]
        if hasattr(self, "_usb_reward_prev_tip_depth"):
            self._usb_reward_prev_tip_depth[env_idx] = geometry["tip_depth"][env_idx]
        if hasattr(self, "_usb_reward_prev_xy_dist"):
            self._usb_reward_prev_xy_dist[env_idx] = geometry["tip_xy_dist"][env_idx]

        self._ensure_carrier_state()
        requested = options.get('carrier_stratum')
        if requested is not None:
            requested = np.broadcast_to(np.asarray(requested).reshape(-1), (len(env_idx),))
        rows = []
        for j, idx in enumerate(env_idx.cpu().tolist()):
            rng = self._batched_episode_rng[int(idx)]
            cell = int(rng.randint(32)) if requested is None else int(requested[j])
            if not 0 <= cell < 32:
                raise ValueError('carrier_stratum must be in [0,32)')
            sector, radial, axial = cell % 8, (cell // 8) % 2, cell // 16
            angle = rng.uniform(sector*np.pi/4, (sector+1)*np.pi/4)
            lo, hi = ((.00035, .00065), (.00065, .00095))[radial]
            radius = np.sqrt(rng.uniform(lo*lo, hi*hi))
            seat = rng.uniform(*((.0088, .0100), (.0100, .0112))[axial])
            rows.append([radius*np.cos(angle), radius*np.sin(angle), seat,
                         rng.uniform(1800., 2800.), rng.uniform(2200., 3200.), cell])
        x = torch.tensor(rows, device=self.device, dtype=torch.float32)
        self.carrier_offset_xy_m[env_idx] = x[:, :2]
        self.carrier_seat_depth_m[env_idx] = x[:, 2]
        self.carrier_lateral_stiffness[env_idx] = x[:, 3]
        self.carrier_axial_stiffness[env_idx] = x[:, 4]
        self.carrier_stratum[env_idx] = x[:, 5].long()
        for name in ['carrier_force_local', 'carrier_seating_force', 'carrier_overload_s',
                     'carrier_damaged', 'carrier_hold_count', 'carrier_tip_speed']:
            getattr(self, name)[env_idx] = 0
        self.carrier_last_eval_step[env_idx] = -1
        self.carrier_last_tip[env_idx] = self.usb_tip_pos[env_idx]

    def _carrier_contact(self):
        self._ensure_carrier_state()
        geom = self._usb_insertion_geometry()
        depth = geom['tip_depth']
        xy = geom['usb_tip_in_port'][:, :2]
        rotation = rotation_conversions.quaternion_to_matrix(self.port.pose.q)
        lever = self.usb_tip_pos-self.usb.pose.p
        tip_velocity = self.usb.linear_velocity + torch.cross(self.usb.angular_velocity, lever, dim=1)
        velocity = (rotation.transpose(-2, -1) @ tip_velocity[..., None]).squeeze(-1)
        u = ((depth-.001)/.0015).clamp(0., 1.)
        ramp = self._smoothstep01(u)
        ramp_derivative = 6.*u*(1.-u)/.0015
        eligible = (depth > 0) & (depth < .0135) & (torch.linalg.vector_norm(xy, dim=1) < .0025)
        ramp = ramp * eligible
        error = xy-self.carrier_offset_xy_m
        force = torch.zeros((self.num_envs, 3), device=self.device)
        force[:, :2] = (-self.carrier_lateral_stiffness[:, None]*error - 3.*velocity[:, :2])*ramp[:, None]
        seat = self.carrier_axial_stiffness*(depth-self.carrier_seat_depth_m).clamp_min(0)
        lead_in = .5*self.carrier_lateral_stiffness*(error*error).sum(1)*ramp_derivative
        force[:, 2] = seat + lead_in - 8.*velocity[:, 2]*ramp
        force = force*eligible[:, None]
        return force, seat*ramp, rotation

    def _before_simulation_step(self):
        super()._before_simulation_step()
        if self.scene.gpu_sim_enabled:
            self.scene.px.gpu_fetch_rigid_dynamic_data()
        force, seat, rotation = self._carrier_contact()
        self.carrier_force_local = force.detach()
        self.carrier_seating_force = seat.detach()
        world_force = (rotation @ force[..., None]).squeeze(-1)
        torque = torch.cross(self.usb_tip_pos-self.usb.pose.p, world_force, dim=1)
        if self.gpu_sim_enabled:
            self.usb.px.cuda_rigid_body_force.torch()[self.usb._body_data_index,:3] = world_force
            self.usb.px.cuda_rigid_body_torque.torch()[self.usb._body_data_index,:3] = torque
            self.usb.px.gpu_apply_rigid_dynamic_force()
            self.usb.px.gpu_apply_rigid_dynamic_torque()
        else:
            for body, f, point in zip(self.usb._bodies,world_force.cpu().numpy(),self.usb_tip_pos.cpu().numpy()):
                body.add_force_at_point(f,point)
        overload = torch.linalg.vector_norm(force, dim=1) > self.overload_force_n
        dt = 1./float(self.sim_freq)
        self.carrier_overload_s = torch.where(overload, self.carrier_overload_s+dt,
                                              (self.carrier_overload_s-dt).clamp_min(0))
        self.carrier_damaged |= self.carrier_overload_s >= self.overload_duration_s

    def evaluate(self):
        info = super().evaluate()
        self._ensure_carrier_state()
        force, seating, _ = self._carrier_contact()
        error = torch.linalg.vector_norm(info['usb_tip_in_port'][:, :2]-self.carrier_offset_xy_m, dim=1) if 'usb_tip_in_port' in info else torch.linalg.vector_norm(self._usb_insertion_geometry()['usb_tip_in_port'][:, :2]-self.carrier_offset_xy_m, dim=1)
        step = self._step_index()
        new = step != self.carrier_last_eval_step
        speed = torch.linalg.vector_norm(self.usb_tip_pos-self.carrier_last_tip, dim=1)*float(self.control_freq)
        self.carrier_tip_speed = torch.where(new, speed, self.carrier_tip_speed)
        aligned = (info['cos_align'] > np.cos(np.deg2rad(4.))) & (info['cos_cross_section_align'] > np.cos(np.deg2rad(4.)))
        good = (error <= self.carrier_xy_tolerance_m) & aligned & (seating >= self.seating_force_min_n) & (seating <= self.seating_force_max_n) & (self.carrier_tip_speed < .002) & ~self.carrier_damaged
        count = torch.where(good, self.carrier_hold_count+1, torch.zeros_like(self.carrier_hold_count))
        self.carrier_hold_count = torch.where(new, count, self.carrier_hold_count)
        self.carrier_last_tip = torch.where(new[:, None], self.usb_tip_pos, self.carrier_last_tip)
        self.carrier_last_eval_step = torch.where(new, step, self.carrier_last_eval_step)
        success = good & (self.carrier_hold_count >= self.insertion_hold_steps)
        info.update(success=success, fail=self.carrier_damaged, inserted=good,
                    carrier_error_m=error, carrier_seating_force_n=seating,
                    carrier_force_local=force, carrier_damaged=self.carrier_damaged,
                    carrier_hold_count=self.carrier_hold_count,
                    carrier_tip_speed=self.carrier_tip_speed,
                    carrier_stratum=self.carrier_stratum)
        return info
