# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Portions adapted from ManiSkill (https://github.com/haosulab/ManiSkill), Apache-2.0 License.

from __future__ import annotations

import math
from typing import Any

import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat

import mani_skill.envs.utils.randomization as randomization
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.geometry import rotation_conversions
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose

from .base_env import ForceLabTableBaseEnv


class CurvedSurfaceErasingBaseEnv(ForceLabTableBaseEnv):

    @property
    def _default_sim_config(self):
        config = super()._default_sim_config
        config.sim_freq = 200
        config.scene_config.contact_offset = 0.002
        config.scene_config.rest_offset = 0.0
        config.scene_config.solver_position_iterations = 32
        config.scene_config.solver_velocity_iterations = 4
        config.scene_config.enable_ccd = True
        return config

    surface_radius = 0.26
    surface_half_x = 0.17
    surface_half_arc = 0.105
    surface_thickness = 0.008
    surface_segments = 40
    surface_visual_x_segments = 56
    surface_visual_arc_segments = 72
    eraser_half_size = torch.tensor([0.035, 0.018, 0.02], dtype=torch.float32)
    mark_half_size = torch.tensor([0.010, 0.0045, 0.0007], dtype=torch.float32)
    num_marks = 5
    stain_tile_count = 60
    erase_dist_thresh = 0.045
    erase_height_thresh = 0.032
    success_erase_ratio = 1.0
    lift_height_min = 0.035
    lift_height_target = 0.060
    lift_height_max = 0.12
    lift_height_sigma = 0.030
    post_erase_static_thresh = 0.30

    force_min = 0.7
    force_ref = 4.0
    force_max = 28.0
    tangential_speed_min = 0.012
    tangential_speed_ref = 0.055
    directional_speed_min = 0.006
    directional_speed_ref = 0.040
    directional_speed_target = 0.075
    directional_speed_max = 0.22
    hold_steps_required = 2
    mark_sigma = 0.036
    erase_rate = 0.30
    erased_concentration_thresh = 0.18
    _reward_normalize_scale = 55.0
    contact_target_margin = -0.0008
    flat_contact_tilt_thresh = float(np.deg2rad(20.0))
    erase_tilt_gate_thresh = float(np.deg2rad(48.0))
    flat_contact_reward_tilt = float(np.deg2rad(12.0))
    flat_contact_z_spread_thresh = 0.026
    flat_contact_z_error_thresh = 0.024
    erase_z_spread_gate_thresh = 0.055
    erase_z_error_gate_thresh = 0.050
    contact_force_present_thresh = 0.45
    erase_flat_quality_min = 0.015
    erase_patch_margin_x = 0.004
    erase_patch_margin_arc = 0.003
    erase_patch_face_gap_thresh = 0.012
    contact_height_reward_sigma = 0.038
    hover_above_surface_penalty_band = 0.075
    penetration_penalty_start = 0.010
    penetration_penalty_band = 0.035
    target_grasp_top_clearance = 0.006
    min_grasp_z_above_eraser_center = 0.012
    min_finger_board_clearance = 0.006
    finger_contact_force_thresh = 2.5

    surface_yaw_offset = float(np.pi / 2.0)
    eraser_yaw_offset = float(np.pi / 2.0)

    surface_local_xy_center = (0.00, 0.12)
    stain_arc_length = 0.105
    stain_x_center = 0.0
    stain_x_jitter = 0.030
    stain_arc_center = 0.0
    stain_arc_jitter = 0.018

    def __init__(
        self,
        *args,
        robot_init_qpos_noise: float = 0.01,
        **kwargs,
    ):
        self.robot_init_qpos_noise_episode = float(robot_init_qpos_noise)
        self._last_erasing_update_step = None
        super().__init__(
            *args,
            robot_init_qpos_noise=self.robot_init_qpos_noise_episode,
            **kwargs,
        )

    @property
    def _default_sensor_configs(self):
        mx, my = float(self.table_xy[0]), float(self.table_xy[1])
        pose = sapien_utils.look_at(
            [mx + 0.48, my - 0.42, self.table_height + 0.36],
            [mx + 0.0, my + 0.10, self.table_height + 0.02],
        )
        return [CameraConfig("base_camera", pose, 224, 224, 1.0, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        mx, my = float(self.table_xy[0]), float(self.table_xy[1])
        pose = sapien_utils.look_at(
            [mx + 0.48, my - 0.42, self.table_height + 0.36],
            [mx + 0.0, my + 0.10, self.table_height + 0.02],
        )
        return CameraConfig("render_camera", pose, 512, 512, 1.0, 0.01, 100)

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

    def _surface_world_quat_batch(self, b: int, device: torch.device) -> torch.Tensor:
        q_world = np.asarray(
            euler2quat(0.0, 0.0, float(self.table_yaw) + self.surface_yaw_offset),
            dtype=np.float32,
        )
        return torch.tensor(q_world, device=device, dtype=torch.float32).unsqueeze(0).repeat(b, 1)

    def _surface_world_yaw(self) -> float:
        return float(self.table_yaw) + float(self.surface_yaw_offset)

    def _surface_max_phi(self) -> float:
        return float(self.surface_half_arc) / float(self.surface_radius)

    def _surface_edge_z(self) -> float:
        return float(self.surface_thickness) * 0.5

    def _eraser_world_quat_batch(self, b: int, device: torch.device) -> torch.Tensor:
        q_world = np.asarray(
            euler2quat(0.0, 0.0, self.eraser_yaw_offset),
            dtype=np.float32,
        )
        return torch.tensor(q_world, device=device, dtype=torch.float32).unsqueeze(0).repeat(b, 1)

    def _surface_to_world_batch(
        self,
        surface_pos: torch.Tensor,
        local_x: torch.Tensor,
        local_arc: torch.Tensor,
        radial_offset: float = 0.0,
    ) -> torch.Tensor:
        phi = (local_arc / float(self.surface_radius)).clamp(
            -self._surface_max_phi(), self._surface_max_phi()
        )
        local_y = float(self.surface_radius) * torch.sin(phi)
        local_z = (
            self._surface_edge_z()
            + float(self.surface_radius) * (torch.cos(phi) - math.cos(self._surface_max_phi()))
        )
        local_ny = -torch.sin(phi)
        local_nz = torch.cos(phi)
        local_y = local_y + float(radial_offset) * local_ny
        local_z = local_z + float(radial_offset) * local_nz
        yaw = self._surface_world_yaw()
        c = float(np.cos(yaw))
        s = float(np.sin(yaw))
        pos = torch.zeros((surface_pos.shape[0], 3), device=self.device, dtype=torch.float32)
        pos[:, 0] = surface_pos[:, 0] + c * local_x - s * local_y
        pos[:, 1] = surface_pos[:, 1] + s * local_x + c * local_y
        pos[:, 2] = surface_pos[:, 2] + local_z
        return pos

    def _world_to_surface_batch(
        self, world_pos: torch.Tensor, surface_pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        yaw = self._surface_world_yaw()
        c = float(np.cos(yaw))
        s = float(np.sin(yaw))
        dx = world_pos[:, 0] - surface_pos[:, 0]
        dy = world_pos[:, 1] - surface_pos[:, 1]
        local_x = c * dx + s * dy
        local_y = -s * dx + c * dy
        phi = torch.asin((local_y / float(self.surface_radius)).clamp(-0.95, 0.95))
        local_arc = (phi * float(self.surface_radius)).clamp(
            -float(self.surface_half_arc), float(self.surface_half_arc)
        )
        return local_x, local_arc

    def _surface_radial_normal(self, world_pos: torch.Tensor) -> torch.Tensor:
        local_x, local_arc = self._world_to_surface_batch(world_pos, self.curved_surface.pose.p)
        del local_x
        phi = local_arc / float(self.surface_radius)
        local_nx = torch.zeros_like(phi)
        local_ny = -torch.sin(phi)
        local_nz = torch.cos(phi)
        yaw = self._surface_world_yaw()
        c = float(np.cos(yaw))
        s = float(np.sin(yaw))
        normal = torch.zeros((world_pos.shape[0], 3), device=self.device, dtype=torch.float32)
        normal[:, 0] = c * local_nx - s * local_ny
        normal[:, 1] = s * local_nx + c * local_ny
        normal[:, 2] = local_nz
        return normal

    def _arc_tangent_world_batch(self, local_arc: torch.Tensor) -> torch.Tensor:
        phi = local_arc / float(self.surface_radius)
        yaw = self._surface_world_yaw()
        tangent = torch.zeros((local_arc.shape[0], 3), device=self.device, dtype=torch.float32)
        tangent[:, 0] = -float(np.sin(yaw)) * torch.cos(phi)
        tangent[:, 1] = float(np.cos(yaw)) * torch.cos(phi)
        tangent[:, 2] = -torch.sin(phi)
        return tangent

    def _surface_signed_distance(self, world_pos: torch.Tensor) -> torch.Tensor:
        surface_pos = self.curved_surface.pose.p
        if world_pos.shape[0] != surface_pos.shape[0]:
            repeat = int(world_pos.shape[0] // surface_pos.shape[0])
            surface_pos = surface_pos.repeat_interleave(repeat, dim=0)
        yaw = self._surface_world_yaw()
        c = float(np.cos(yaw))
        s = float(np.sin(yaw))
        dx = world_pos[:, 0] - surface_pos[:, 0]
        dy = world_pos[:, 1] - surface_pos[:, 1]
        local_x = c * dx + s * dy
        local_y = -s * dx + c * dy
        local_z = world_pos[:, 2] - surface_pos[:, 2]
        phi = torch.asin((local_y / float(self.surface_radius)).clamp(-0.95, 0.95)).clamp(
            -self._surface_max_phi(), self._surface_max_phi()
        )
        surf_y = float(self.surface_radius) * torch.sin(phi)
        surf_z = (
            self._surface_edge_z()
            + float(self.surface_radius) * (torch.cos(phi) - math.cos(self._surface_max_phi()))
        )
        normal_y = -torch.sin(phi)
        normal_z = torch.cos(phi)
        del local_x
        return (local_y - surf_y) * normal_y + (local_z - surf_z) * normal_z

    def _surface_mark_quat(self, local_arc: float) -> list[float]:
        phi = float(local_arc) / float(self.surface_radius)
        return euler2quat(phi, 0.0, self._surface_world_yaw())

    def _surface_local_yz_np(self, local_arc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        phi = np.clip(
            local_arc / float(self.surface_radius),
            -self._surface_max_phi(),
            self._surface_max_phi(),
        )
        local_y = float(self.surface_radius) * np.sin(phi)
        local_z = (
            self._surface_edge_z()
            + float(self.surface_radius)
            * (np.cos(phi) - math.cos(self._surface_max_phi()))
        )
        return local_y, local_z

    def _surface_normals_np(self, local_arc: np.ndarray) -> np.ndarray:
        phi = np.clip(
            local_arc / float(self.surface_radius),
            -self._surface_max_phi(),
            self._surface_max_phi(),
        )
        normals = np.zeros((local_arc.size, 3), dtype=np.float32)
        normals[:, 1] = -np.sin(phi).reshape(-1)
        normals[:, 2] = np.cos(phi).reshape(-1)
        return normals

    def _append_render_mesh(
        self,
        builder,
        vertices: np.ndarray,
        triangles: np.ndarray,
        normals: np.ndarray,
        material: sapien.render.RenderMaterial,
        *,
        pose: sapien.Pose | None = None,
    ) -> None:
        uvs = np.zeros((len(vertices), 2), dtype=np.float32)
        shape = sapien.render.RenderShapeTriangleMesh(
            vertices=np.asarray(vertices, dtype=np.float32),
            triangles=np.asarray(triangles, dtype=np.uint32),
            normals=np.asarray(normals, dtype=np.float32),
            uvs=uvs,
            material=material,
        )
        shape.local_pose = sapien.Pose() if pose is None else pose
        builder._procedural_shapes.append(shape)

    def _make_curved_surface_mesh(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs = np.linspace(
            -float(self.surface_half_x),
            float(self.surface_half_x),
            int(self.surface_visual_x_segments) + 1,
            dtype=np.float32,
        )
        arcs = np.linspace(
            -float(self.surface_half_arc),
            float(self.surface_half_arc),
            int(self.surface_visual_arc_segments) + 1,
            dtype=np.float32,
        )
        xx, aa = np.meshgrid(xs, arcs, indexing="ij")
        yy, zz = self._surface_local_yz_np(aa)
        vertices = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
        normals = self._surface_normals_np(aa.reshape(-1))

        cols = len(arcs)
        triangles = []
        for i in range(len(xs) - 1):
            for j in range(len(arcs) - 1):
                v00 = i * cols + j
                v10 = (i + 1) * cols + j
                v01 = i * cols + j + 1
                v11 = (i + 1) * cols + j + 1
                triangles.append([v00, v10, v01])
                triangles.append([v10, v11, v01])
        return vertices, np.asarray(triangles, dtype=np.uint32), normals

    def _make_stain_tile_mesh(
        self, half_x: float, half_arc: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        vertices = np.asarray(
            [
                [-half_x, -half_arc, 0.0],
                [half_x, -half_arc, 0.0],
                [-half_x, half_arc, 0.0],
                [half_x, half_arc, 0.0],
            ],
            dtype=np.float32,
        )
        normals = np.tile(np.asarray([[0.0, 0.0, 1.0]], dtype=np.float32), (4, 1))
        triangles = np.asarray([[0, 1, 2], [1, 3, 2]], dtype=np.uint32)
        return vertices, triangles, normals

    def _get_eraser_flatness_metrics(self) -> dict[str, torch.Tensor]:
        eraser_rot = rotation_conversions.quaternion_to_matrix(self.eraser.pose.q)
        board_normal = self._surface_radial_normal(self.eraser.pose.p)
        eraser_z = eraser_rot[:, :, 2]
        flatness = torch.abs((eraser_z * board_normal).sum(dim=1)).clamp(0.0, 1.0)
        tilt_angle = torch.acos(flatness.clamp(-1.0 + 1e-6, 1.0 - 1e-6))

        hx = float(self.eraser_half_size[0])
        hy = float(self.eraser_half_size[1])
        hz = float(self.eraser_half_size[2])
        x_axis = eraser_rot[:, :, 0]
        y_axis = eraser_rot[:, :, 1]
        z_axis = eraser_rot[:, :, 2]
        signs = torch.tensor(
            [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]],
            device=self.device,
            dtype=torch.float32,
        )
        corner_pos = (
            self.eraser.pose.p[:, None, :]
            + signs[None, :, 0, None] * hx * x_axis[:, None, :]
            + signs[None, :, 1, None] * hy * y_axis[:, None, :]
            - hz * z_axis[:, None, :]
        )
        corner_dist = self._surface_signed_distance(corner_pos.reshape(-1, 3)).reshape(self.num_envs, 4)
        bottom_z_spread = corner_dist.max(dim=1).values - corner_dist.min(dim=1).values
        bottom_z_error = torch.abs(corner_dist).mean(dim=1)
        flat_ok = (
            (tilt_angle <= float(self.flat_contact_tilt_thresh))
            & (bottom_z_spread <= float(self.flat_contact_z_spread_thresh))
            & (bottom_z_error <= float(self.flat_contact_z_error_thresh))
        )
        return dict(
            flatness=flatness,
            tilt_angle=tilt_angle,
            bottom_z_spread=bottom_z_spread,
            bottom_z_error=bottom_z_error,
            flat_ok=flat_ok,
        )

    def _speed_window_quality(self, speed: torch.Tensor) -> torch.Tensor:
        target = float(self.directional_speed_target)
        min_s = float(self.directional_speed_min)
        max_s = float(self.directional_speed_max)
        rise = torch.clamp((speed - min_s) / (target - min_s + 1e-6), 0.0, 1.0)
        fall = torch.clamp((max_s - speed) / (max_s - target + 1e-6), 0.0, 1.0)
        return rise * fall

    def _get_eraser_stain_patch_metrics(self) -> dict[str, torch.Tensor]:
        mark_xy = self.mark_local_xy
        b, m = mark_xy.shape[:2]
        surface_pos = self.curved_surface.pose.p[:, None, :].expand(-1, m, -1).reshape(-1, 3)
        mark_pos = self._surface_to_world_batch(
            surface_pos,
            mark_xy[:, :, 0].reshape(-1),
            mark_xy[:, :, 1].reshape(-1),
            radial_offset=0.0,
        ).reshape(b, m, 3)

        eraser_rot = rotation_conversions.quaternion_to_matrix(self.eraser.pose.q)
        x_axis = eraser_rot[:, :, 0]
        y_axis = eraser_rot[:, :, 1]
        z_axis = eraser_rot[:, :, 2]
        rel = mark_pos - self.eraser.pose.p[:, None, :]
        eraser_local_x = (rel * x_axis[:, None, :]).sum(dim=2)
        eraser_local_y = (rel * y_axis[:, None, :]).sum(dim=2)
        eraser_local_z = (rel * z_axis[:, None, :]).sum(dim=2)

        hx = float(self.eraser_half_size[0])
        hy = float(self.eraser_half_size[1])
        hz = float(self.eraser_half_size[2])
        x_limit = hx + float(self.mark_half_size[0]) + float(self.erase_patch_margin_x)
        y_limit = hy + float(self.mark_half_size[1]) + float(self.erase_patch_margin_arc)
        x_over = torch.clamp(torch.abs(eraser_local_x) - x_limit, min=0.0)
        y_over = torch.clamp(torch.abs(eraser_local_y) - y_limit, min=0.0)
        patch_dist = torch.linalg.norm(torch.stack([x_over, y_over], dim=-1), dim=-1)
        face_gap = torch.minimum(
            torch.abs(eraser_local_z - hz),
            torch.abs(eraser_local_z + hz),
        )
        covered = (
            (x_over <= 1e-6)
            & (y_over <= 1e-6)
            & (face_gap <= float(self.erase_patch_face_gap_thresh))
        )

        mark_tangent = self._arc_tangent_world_batch(mark_xy[:, :, 1].reshape(-1)).reshape(b, m, 3)
        mark_directional_speed = torch.abs(
            (self.eraser.linear_velocity[:, None, :] * mark_tangent).sum(dim=2)
        )
        return dict(
            patch_dist=patch_dist,
            face_gap=face_gap,
            covered=covered,
            mark_directional_speed=mark_directional_speed,
        )

    def _get_gripper_contact_metrics(self) -> dict[str, torch.Tensor]:
        finger1_dist = self._surface_signed_distance(self.agent.finger1pad_link.pose.p)
        finger2_dist = self._surface_signed_distance(self.agent.finger2pad_link.pose.p)
        finger_board_clearance = torch.minimum(finger1_dist, finger2_dist)

        f1_board = torch.linalg.norm(
            self.scene.get_pairwise_contact_forces(self.agent.finger1_link, self.curved_surface),
            dim=1,
        )
        f2_board = torch.linalg.norm(
            self.scene.get_pairwise_contact_forces(self.agent.finger2_link, self.curved_surface),
            dim=1,
        )
        f1_table = torch.linalg.norm(
            self.scene.get_pairwise_contact_forces(self.agent.finger1_link, self.table_top),
            dim=1,
        )
        f2_table = torch.linalg.norm(
            self.scene.get_pairwise_contact_forces(self.agent.finger2_link, self.table_top),
            dim=1,
        )
        finger_board_force = f1_board + f2_board
        finger_table_force = f1_table + f2_table
        finger_obstruction_force = finger_board_force + finger_table_force
        finger_obstructed = finger_obstruction_force > float(self.finger_contact_force_thresh)
        finger_clearance_ok = finger_board_clearance > float(self.min_finger_board_clearance)
        return dict(
            finger_board_clearance=finger_board_clearance,
            finger_board_force=finger_board_force,
            finger_table_force=finger_table_force,
            finger_obstruction_force=finger_obstruction_force,
            finger_obstructed=finger_obstructed,
            finger_clearance_ok=finger_clearance_ok,
        )

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        with torch.device(self.device):
            surface_builder = self.scene.create_actor_builder()
            surface_mat = sapien.render.RenderMaterial(
                base_color=[0.92, 0.95, 0.96, 1.0], roughness=0.52, specular=0.30
            )
            vertices, triangles, normals = self._make_curved_surface_mesh()
            self._append_render_mesh(surface_builder, vertices, triangles, normals, surface_mat)

            arc_step = 2.0 * float(self.surface_half_arc) / float(self.surface_segments)
            for i in range(self.surface_segments):
                arc = -float(self.surface_half_arc) + (i + 0.5) * arc_step
                phi = arc / float(self.surface_radius)
                local_y = float(self.surface_radius) * math.sin(phi)
                local_z = (
                    self._surface_edge_z()
                    + float(self.surface_radius) * (math.cos(phi) - math.cos(self._surface_max_phi()))
                    - 0.5 * float(self.surface_thickness)
                )
                pose = sapien.Pose(
                    [0.0, local_y, local_z],
                    q=euler2quat(phi, 0.0, 0.0),
                )
                half_size = [
                    float(self.surface_half_x),
                    arc_step * 0.52,
                    float(self.surface_thickness) * 0.5,
                ]
                surface_builder.add_box_collision(pose=pose, half_size=half_size)
            surface_builder.set_initial_pose(
                sapien.Pose(
                    p=[
                        self.table_xy[0],
                        self.table_xy[1],
                        self.table_height,
                    ],
                    q=self._surface_world_quat_batch(1, self.device)[0].detach().cpu().numpy().tolist(),
                )
            )
            self.curved_surface = surface_builder.build_kinematic("curved_surface")
            self.eraser = actors.build_box(
                self.scene,
                half_sizes=self.eraser_half_size.tolist(),
                color=[0.85, 0.70, 0.45, 1.0],
                name="eraser",
                body_type="dynamic",
                initial_pose=sapien.Pose(
                    p=[self.table_xy[0], self.table_xy[1], self.table_height + self.eraser_half_size[2].item() + 0.001],
                    q=self._eraser_world_quat_batch(1, self.device)[0].detach().cpu().numpy().tolist(),
                ),
            )

            self._stain_tiles_per_env = self.num_envs <= 64
            self.stain_tiles = []
            mark_mat = sapien.render.RenderMaterial(
                base_color=[0.05, 0.05, 0.05, 1.0], roughness=0.7, specular=0.05
            )
            tile_half_arc = 0.5 * float(self.stain_arc_length) / float(self.stain_tile_count)
            tile_vertices, tile_triangles, tile_normals = self._make_stain_tile_mesh(
                half_x=float(self.mark_half_size[0]),
                half_arc=tile_half_arc * 1.05,
            )
            if self._stain_tiles_per_env:
                for env_i in range(self.num_envs):
                    env_tiles = []
                    for i in range(self.stain_tile_count):
                        builder = self.scene.create_actor_builder()
                        builder.set_scene_idxs([env_i])
                        self._append_render_mesh(
                            builder,
                            tile_vertices,
                            tile_triangles,
                            tile_normals,
                            mark_mat,
                            pose=sapien.Pose([0.0, 0.0, float(self.mark_half_size[2])]),
                        )
                        builder.set_initial_pose(
                            sapien.Pose(
                                p=[
                                    self.table_xy[0],
                                    self.table_xy[1],
                                    self.table_height + 0.02,
                                ],
                            )
                        )
                        env_tiles.append(
                            builder.build_kinematic(f"curved_surface_stain_tile_env{env_i}_{i}")
                        )
                    self.stain_tiles.append(env_tiles)
            else:
                for i in range(self.stain_tile_count):
                    builder = self.scene.create_actor_builder()
                    self._append_render_mesh(
                        builder,
                        tile_vertices,
                        tile_triangles,
                        tile_normals,
                        mark_mat,
                        pose=sapien.Pose([0.0, 0.0, float(self.mark_half_size[2])]),
                    )
                    builder.set_initial_pose(
                        sapien.Pose(
                            p=[
                                self.table_xy[0],
                                self.table_xy[1],
                                self.table_height + 0.02,
                            ],
                        )
                    )
                    self.stain_tiles.append(builder.build_kinematic(f"curved_surface_stain_tile_{i}"))

    def _set_stain_tile_pose(self, tile, p: torch.Tensor, q: torch.Tensor, env_idx: torch.Tensor):
        prev_reset_mask = None
        if getattr(self.scene, "gpu_sim_enabled", False) and hasattr(self.scene, "_reset_mask"):
            prev_reset_mask = self.scene._reset_mask.clone()
            self.scene._reset_mask[:] = False
            self.scene._reset_mask[env_idx] = True
        try:
            tile.set_pose(Pose.create_from_pq(p=p, q=q))
        finally:
            if prev_reset_mask is not None:
                self.scene._reset_mask = prev_reset_mask

    def _sync_mark_poses_per_env(self, env_idx: torch.Tensor):
        for env_i in env_idx.detach().cpu().tolist():
            env_tensor = torch.tensor([env_i], device=self.device, dtype=torch.long)
            surface_pos = self.curved_surface.pose.p[env_tensor]
            strip_center_x = self.mark_local_xy[env_tensor, :, 0].mean(dim=1)
            strip_center_arc = self.mark_local_xy[env_tensor, :, 1].mean(dim=1)
            hidden_pos = torch.tensor([[100.0, 100.0, 100.0]], device=self.device, dtype=torch.float32)
            for i, tile in enumerate(self.stain_tiles[env_i]):
                t = (i + 0.5) / float(self.stain_tile_count)
                tile_arc = strip_center_arc + (t - 0.5) * float(self.stain_arc_length)
                seg_idx = min(int(t * self.num_marks), self.num_marks - 1)
                visible = bool((~self.mark_erased[env_i, seg_idx]).detach().cpu().item())
                if visible:
                    mark_pos = self._surface_to_world_batch(
                        surface_pos,
                        strip_center_x,
                        tile_arc,
                        radial_offset=float(self.mark_half_size[2]) + 2e-4,
                    )
                else:
                    mark_pos = hidden_pos.clone()
                    mark_pos[:, 0] += float(i) * 0.5
                mark_quat = torch.tensor(
                    np.asarray(
                        [self._surface_mark_quat(float(tile_arc[0].detach().cpu().item()))],
                        dtype=np.float32,
                    ),
                    device=self.device,
                    dtype=torch.float32,
                )
                self._set_stain_tile_pose(tile, mark_pos, mark_quat, env_tensor)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        with torch.device(self.device):
            b = len(env_idx)
            n = self.num_envs
            dev = self.device

            surface_lx = randomization.uniform(
                low=torch.tensor(self.surface_local_xy_center[0] - 0.030, device=dev),
                high=torch.tensor(self.surface_local_xy_center[0] + 0.030, device=dev),
                size=(b,),
            )
            surface_ly = randomization.uniform(
                low=torch.tensor(self.surface_local_xy_center[1] - 0.035, device=dev),
                high=torch.tensor(self.surface_local_xy_center[1] + 0.035, device=dev),
                size=(b,),
            )
            surface_x, surface_y = self._table_local_to_world_batch(surface_lx, surface_ly)
            surface_pos = torch.zeros((b, 3), device=dev)
            surface_pos[:, 0] = surface_x
            surface_pos[:, 1] = surface_y
            surface_pos[:, 2] = float(self.table_height)
            surface_quat = self._surface_world_quat_batch(b, dev)
            self.curved_surface.set_pose(Pose.create_from_pq(p=surface_pos, q=surface_quat))

            yaw = self._surface_world_yaw()
            c = float(np.cos(yaw))
            s = float(np.sin(yaw))
            surface_y_extent = float(self.surface_radius) * math.sin(self._surface_max_phi())
            eraser_local_x = randomization.uniform(low=-0.040, high=0.040, size=(b,))
            eraser_local_y = randomization.uniform(
                low=-(surface_y_extent + 0.105),
                high=-(surface_y_extent + 0.045),
                size=(b,),
            )
            eraser_pos = torch.zeros((b, 3), device=dev)
            eraser_pos[:, 0] = surface_pos[:, 0] + c * eraser_local_x - s * eraser_local_y
            eraser_pos[:, 1] = surface_pos[:, 1] + s * eraser_local_x + c * eraser_local_y
            eraser_pos[:, 2] = float(self.table_height) + self.eraser_half_size[2].to(dev) + 0.001

            eraser_boundary = options.get("eraser_boundary", None) if options is not None else None
            if eraser_boundary is not None:
                bi = int(eraser_boundary) % 4
                x_candidates = torch.tensor([-0.040, 0.040], device=dev, dtype=torch.float32)
                y_candidates = torch.tensor(
                    [-(surface_y_extent + 0.105), -(surface_y_extent + 0.045)],
                    device=dev,
                    dtype=torch.float32,
                )
                x_idx = bi % 2
                y_idx = bi // 2
                eraser_local_x = torch.full((b,), x_candidates[x_idx], device=dev, dtype=torch.float32)
                eraser_local_y = torch.full((b,), y_candidates[y_idx], device=dev, dtype=torch.float32)
                eraser_pos[:, 0] = surface_pos[:, 0] + c * eraser_local_x - s * eraser_local_y
                eraser_pos[:, 1] = surface_pos[:, 1] + s * eraser_local_x + c * eraser_local_y
            self.eraser.set_pose(
                Pose.create_from_pq(p=eraser_pos, q=self._eraser_world_quat_batch(b, dev))
            )
            zero_vel = torch.zeros((b, 3), device=dev, dtype=torch.float32)
            self.eraser.set_linear_velocity(zero_vel)
            self.eraser.set_angular_velocity(zero_vel)

            gx = torch.full((self.num_marks,), float(self.stain_x_center), device=dev)
            gy = torch.linspace(
                -0.5 * float(self.stain_arc_length),
                0.5 * float(self.stain_arc_length),
                self.num_marks,
                device=dev,
            ) + float(self.stain_arc_center)
            grid_xy = torch.stack([gx, gy], dim=-1)
            x_jitter = randomization.uniform(low=-self.stain_x_jitter, high=self.stain_x_jitter, size=(b, 1, 1))
            arc_jitter = randomization.uniform(low=-self.stain_arc_jitter, high=self.stain_arc_jitter, size=(b, 1, 1))
            jitter = torch.cat(
                [x_jitter.expand(-1, self.num_marks, -1), arc_jitter.expand(-1, self.num_marks, -1)],
                dim=2,
            )

            if (not hasattr(self, "mark_local_xy")) or (self.mark_local_xy.shape[0] != n):
                self.mark_local_xy = torch.zeros((n, self.num_marks, 2), dtype=torch.float32, device=dev)
            if (not hasattr(self, "mark_concentration")) or (self.mark_concentration.shape[0] != n):
                self.mark_concentration = torch.ones((n, self.num_marks), dtype=torch.float32, device=dev)
            if (not hasattr(self, "mark_erased")) or (self.mark_erased.shape[0] != n):
                self.mark_erased = torch.zeros((n, self.num_marks), dtype=torch.bool, device=dev)
            if (not hasattr(self, "mark_contact_hold")) or (self.mark_contact_hold.shape[0] != n):
                self.mark_contact_hold = torch.zeros((n, self.num_marks), dtype=torch.int32, device=dev)
            if (not hasattr(self, "_prev_erased_count")) or (self._prev_erased_count.shape[0] != n):
                self._prev_erased_count = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (self._last_erasing_update_step is None) or (self._last_erasing_update_step.shape[0] != n):
                self._last_erasing_update_step = torch.full((n,), -1, dtype=torch.int32, device=dev)
            if (not hasattr(self, "last_normal_force")) or (self.last_normal_force.shape[0] != n):
                self.last_normal_force = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_tangential_speed")) or (self.last_tangential_speed.shape[0] != n):
                self.last_tangential_speed = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_eraser_flatness")) or (self.last_eraser_flatness.shape[0] != n):
                self.last_eraser_flatness = torch.ones((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_eraser_tilt_angle")) or (self.last_eraser_tilt_angle.shape[0] != n):
                self.last_eraser_tilt_angle = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_bottom_z_spread")) or (self.last_bottom_z_spread.shape[0] != n):
                self.last_bottom_z_spread = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_bottom_z_error")) or (self.last_bottom_z_error.shape[0] != n):
                self.last_bottom_z_error = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_flat_contact_ok")) or (self.last_flat_contact_ok.shape[0] != n):
                self.last_flat_contact_ok = torch.ones((n,), dtype=torch.bool, device=dev)
            if (not hasattr(self, "last_finger_board_clearance")) or (self.last_finger_board_clearance.shape[0] != n):
                self.last_finger_board_clearance = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_finger_board_force")) or (self.last_finger_board_force.shape[0] != n):
                self.last_finger_board_force = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_finger_table_force")) or (self.last_finger_table_force.shape[0] != n):
                self.last_finger_table_force = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_finger_obstruction_force")) or (self.last_finger_obstruction_force.shape[0] != n):
                self.last_finger_obstruction_force = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_finger_obstructed")) or (self.last_finger_obstructed.shape[0] != n):
                self.last_finger_obstructed = torch.zeros((n,), dtype=torch.bool, device=dev)
            if (not hasattr(self, "last_finger_clearance_ok")) or (self.last_finger_clearance_ok.shape[0] != n):
                self.last_finger_clearance_ok = torch.ones((n,), dtype=torch.bool, device=dev)
            if (not hasattr(self, "last_mark_dist")) or (self.last_mark_dist.shape[:2] != (n, self.num_marks)):
                self.last_mark_dist = torch.full((n, self.num_marks), 1e3, dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_erase_candidate")) or (self.last_erase_candidate.shape[:2] != (n, self.num_marks)):
                self.last_erase_candidate = torch.zeros((n, self.num_marks), dtype=torch.bool, device=dev)
            if (not hasattr(self, "last_stable_contact")) or (self.last_stable_contact.shape[:2] != (n, self.num_marks)):
                self.last_stable_contact = torch.zeros((n, self.num_marks), dtype=torch.bool, device=dev)
            if (not hasattr(self, "last_active_erase_mask")) or (self.last_active_erase_mask.shape[:2] != (n, self.num_marks)):
                self.last_active_erase_mask = torch.zeros((n, self.num_marks), dtype=torch.bool, device=dev)
            if (not hasattr(self, "last_delta_concentration")) or (self.last_delta_concentration.shape[:2] != (n, self.num_marks)):
                self.last_delta_concentration = torch.zeros((n, self.num_marks), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_directional_speed")) or (self.last_directional_speed.shape[0] != n):
                self.last_directional_speed = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_flat_contact_quality")) or (self.last_flat_contact_quality.shape[0] != n):
                self.last_flat_contact_quality = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_eraser_surface_dist")) or (self.last_eraser_surface_dist.shape[0] != n):
                self.last_eraser_surface_dist = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_contact_height_quality")) or (self.last_contact_height_quality.shape[0] != n):
                self.last_contact_height_quality = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_total_delta_concentration")) or (self.last_total_delta_concentration.shape[0] != n):
                self.last_total_delta_concentration = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_num_marks_updated")) or (self.last_num_marks_updated.shape[0] != n):
                self.last_num_marks_updated = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "eraser_initial_pos")) or (self.eraser_initial_pos.shape[0] != n):
                self.eraser_initial_pos = torch.zeros((n, 3), dtype=torch.float32, device=dev)

            self.mark_local_xy[env_idx] = grid_xy.unsqueeze(0).expand(b, -1, -1) + jitter
            self.eraser_initial_pos[env_idx] = eraser_pos
            self.mark_concentration[env_idx] = 1.0
            self.mark_erased[env_idx] = False
            self.mark_contact_hold[env_idx] = 0
            self._prev_erased_count[env_idx] = 0.0
            self._last_erasing_update_step[env_idx] = -1
            self.last_normal_force[env_idx] = 0.0
            self.last_tangential_speed[env_idx] = 0.0
            self.last_eraser_flatness[env_idx] = 1.0
            self.last_eraser_tilt_angle[env_idx] = 0.0
            self.last_bottom_z_spread[env_idx] = 0.0
            self.last_bottom_z_error[env_idx] = 0.0
            self.last_flat_contact_ok[env_idx] = True
            self.last_finger_board_clearance[env_idx] = 0.0
            self.last_finger_board_force[env_idx] = 0.0
            self.last_finger_table_force[env_idx] = 0.0
            self.last_finger_obstruction_force[env_idx] = 0.0
            self.last_finger_obstructed[env_idx] = False
            self.last_finger_clearance_ok[env_idx] = True
            self.last_mark_dist[env_idx] = 1e3
            self.last_erase_candidate[env_idx] = False
            self.last_stable_contact[env_idx] = False
            self.last_active_erase_mask[env_idx] = False
            self.last_delta_concentration[env_idx] = 0.0
            self.last_directional_speed[env_idx] = 0.0
            self.last_flat_contact_quality[env_idx] = 0.0
            self.last_eraser_surface_dist[env_idx] = 0.0
            self.last_contact_height_quality[env_idx] = 0.0
            self.last_total_delta_concentration[env_idx] = 0.0
            self.last_num_marks_updated[env_idx] = 0.0

            self._sync_mark_poses(env_idx)

    def _sync_mark_poses(self, env_idx: torch.Tensor | None = None):
        if env_idx is None:
            env_idx = torch.arange(self.num_envs, device=self.device)
        env_idx = env_idx.to(device=self.device, dtype=torch.long)
        if getattr(self, "_stain_tiles_per_env", False):
            self._sync_mark_poses_per_env(env_idx)
            return
        surface_pos = self.curved_surface.pose.p[env_idx]
        hidden_x = torch.full((len(env_idx),), 100.0, device=self.device, dtype=torch.float32)
        hidden_y = torch.full((len(env_idx),), 100.0, device=self.device, dtype=torch.float32)
        hidden_z = torch.full((len(env_idx),), 100.0, device=self.device, dtype=torch.float32)
        strip_center_x = self.mark_local_xy[env_idx, :, 0].mean(dim=1)
        strip_center_arc = self.mark_local_xy[env_idx, :, 1].mean(dim=1)
        prev_reset_mask = None
        if getattr(self.scene, "gpu_sim_enabled", False) and hasattr(self.scene, "_reset_mask"):
            prev_reset_mask = self.scene._reset_mask.clone()
            self.scene._reset_mask[:] = False
            self.scene._reset_mask[env_idx] = True
        try:
            for i, tile in enumerate(self.stain_tiles):
                t = (i + 0.5) / float(self.stain_tile_count)
                tile_arc_offset = (t - 0.5) * float(self.stain_arc_length)
                tile_x = strip_center_x
                tile_arc = strip_center_arc + tile_arc_offset
                seg_idx = min(int(t * self.num_marks), self.num_marks - 1)
                visible_mask = ~self.mark_erased[env_idx, seg_idx]
                mark_pos = self._surface_to_world_batch(
                    surface_pos,
                    tile_x,
                    tile_arc,
                    radial_offset=float(self.mark_half_size[2]) + 2e-4,
                )
                mark_quat = []
                for arc in tile_arc.detach().cpu().tolist():
                    mark_quat.append(self._surface_mark_quat(float(arc)))
                mark_quat = torch.tensor(
                    np.asarray(mark_quat, dtype=np.float32),
                    device=self.device,
                    dtype=torch.float32,
                )
                mark_pos[:, 0] = torch.where(
                    visible_mask,
                    mark_pos[:, 0],
                    hidden_x + float(i) * 0.5,
                )
                mark_pos[:, 1] = torch.where(
                    visible_mask,
                    mark_pos[:, 1],
                    hidden_y,
                )
                mark_pos[:, 2] = torch.where(visible_mask, mark_pos[:, 2], hidden_z)
                tile.set_pose(Pose.create_from_pq(p=mark_pos, q=mark_quat))
        finally:
            if prev_reset_mask is not None:
                self.scene._reset_mask = prev_reset_mask

    def _update_erasing_state(self, is_grasped: torch.Tensor):
        step_idx = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        if hasattr(self, "_elapsed_steps"):
            if isinstance(self._elapsed_steps, torch.Tensor) and self._elapsed_steps.numel() > 0:
                step_idx = self._elapsed_steps.to(torch.int32)
            elif not isinstance(self._elapsed_steps, torch.Tensor):
                step_idx[:] = int(self._elapsed_steps)
        same_step_mask = step_idx == self._last_erasing_update_step
        if same_step_mask.all():
            return
        self._concentration_snapshot_before_update = self.mark_concentration.clone()
        self._last_erasing_update_step = step_idx.clone()

        eraser_pos = self.eraser.pose.p
        patch_metrics = self._get_eraser_stain_patch_metrics()
        mark_dist = patch_metrics["patch_dist"]
        mark_face_gap = patch_metrics["face_gap"]
        mark_patch_covered = patch_metrics["covered"]
        mark_directional_speed = patch_metrics["mark_directional_speed"]
        self.last_mark_dist = mark_dist
        self.last_delta_concentration = torch.zeros_like(self.mark_concentration)

        eraser_surface_dist = self._surface_signed_distance(eraser_pos) - self.eraser_half_size[2].to(self.device)
        self.last_eraser_surface_dist = eraser_surface_dist
        height_ok = torch.abs(eraser_surface_dist) < self.erase_height_thresh
        contact_height_quality = torch.exp(
            -((eraser_surface_dist / (float(self.contact_height_reward_sigma) + 1e-6)) ** 2)
        )
        self.last_contact_height_quality = contact_height_quality

        contact_force = self.scene.get_pairwise_contact_forces(self.eraser, self.curved_surface)
        board_normal = self._surface_radial_normal(eraser_pos)
        normal_force = torch.abs((contact_force * board_normal).sum(dim=1))

        eraser_vel = self.eraser.linear_velocity
        tangential_vel = eraser_vel - (eraser_vel * board_normal).sum(dim=1, keepdim=True) * board_normal
        tangential_speed = torch.linalg.norm(tangential_vel, dim=1)
        self.last_normal_force = normal_force
        self.last_tangential_speed = tangential_speed
        flat_metrics = self._get_eraser_flatness_metrics()
        self.last_eraser_flatness = flat_metrics["flatness"]
        self.last_eraser_tilt_angle = flat_metrics["tilt_angle"]
        self.last_bottom_z_spread = flat_metrics["bottom_z_spread"]
        self.last_bottom_z_error = flat_metrics["bottom_z_error"]
        self.last_flat_contact_ok = flat_metrics["flat_ok"]
        gripper_metrics = self._get_gripper_contact_metrics()
        self.last_finger_board_clearance = gripper_metrics["finger_board_clearance"]
        self.last_finger_board_force = gripper_metrics["finger_board_force"]
        self.last_finger_table_force = gripper_metrics["finger_table_force"]
        self.last_finger_obstruction_force = gripper_metrics["finger_obstruction_force"]
        self.last_finger_obstructed = gripper_metrics["finger_obstructed"]
        self.last_finger_clearance_ok = gripper_metrics["finger_clearance_ok"]

        unerased = ~self.mark_erased
        idx_int = (
            torch.arange(self.num_marks, device=self.device)
            .unsqueeze(0)
            .expand(self.num_envs, -1)
        )
        idx_float = idx_int.to(torch.float32)
        first_unerased_idx = torch.where(
            unerased,
            idx_float,
            torch.full_like(idx_float, float(self.num_marks)),
        ).min(dim=1).values.long().clamp(max=self.num_marks - 1)
        current_target_mask = idx_int == first_unerased_idx[:, None]
        active_local_arc = self.mark_local_xy[
            torch.arange(self.num_envs, device=self.device), first_unerased_idx, 1
        ]
        arc_tangent = self._arc_tangent_world_batch(active_local_arc)
        directional_speed = (eraser_vel * arc_tangent).sum(dim=1)
        sweep_speed = torch.abs(directional_speed)
        self.last_directional_speed = sweep_speed

        tilt_gain = torch.clamp(
            (
                float(self.erase_tilt_gate_thresh)
                - self.last_eraser_tilt_angle
            )
            / (float(self.erase_tilt_gate_thresh) + 1e-6),
            0.0,
            1.0,
        )
        spread_gain = torch.exp(
            -((self.last_bottom_z_spread / (float(self.flat_contact_z_spread_thresh) + 1e-6)) ** 2)
        )
        z_error_gain = torch.exp(
            -((self.last_bottom_z_error / (float(self.flat_contact_z_error_thresh) + 1e-6)) ** 2)
        )
        flat_contact_quality = tilt_gain * spread_gain * z_error_gain
        self.last_flat_contact_quality = flat_contact_quality

        near_mark = mark_patch_covered
        force_ok = (normal_force > self.force_min) & (normal_force < self.force_max)
        speed_ok = (
            (mark_directional_speed > float(self.directional_speed_min))
            & (mark_directional_speed < float(self.directional_speed_max))
        )
        erase_posture_ok = (
            (self.last_eraser_tilt_angle <= float(self.erase_tilt_gate_thresh))
            & (self.last_bottom_z_spread <= float(self.erase_z_spread_gate_thresh))
            & (self.last_bottom_z_error <= float(self.erase_z_error_gate_thresh))
            & (flat_contact_quality >= float(self.erase_flat_quality_min))
        )
        physical_erase_mask = (
            near_mark
            & unerased
            & height_ok[:, None]
            & is_grasped[:, None]
            & force_ok[:, None]
            & speed_ok
            & erase_posture_ok[:, None]
            & (~self.last_finger_obstructed)[:, None]
        )
        self.last_erase_candidate = physical_erase_mask
        self.mark_contact_hold = torch.where(
            physical_erase_mask,
            self.mark_contact_hold + 1,
            torch.zeros_like(self.mark_contact_hold),
        )
        stable_contact = self.mark_contact_hold >= self.hold_steps_required
        self.last_stable_contact = stable_contact
        active_mask = stable_contact & (~self.mark_erased)
        self.last_active_erase_mask = active_mask
        self.last_total_delta_concentration = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.last_num_marks_updated = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        if active_mask.any():
            sigma2 = self.mark_sigma * self.mark_sigma
            gap_sigma2 = float(self.erase_patch_face_gap_thresh) ** 2
            dist_weight = torch.exp(-0.5 * (mark_dist * mark_dist) / sigma2)
            face_weight = torch.exp(-0.5 * (mark_face_gap * mark_face_gap) / (gap_sigma2 + 1e-6))
            force_gain = torch.clamp((normal_force - self.force_min) / (self.force_ref - self.force_min + 1e-6), 0.0, 1.0)
            speed_gain = self._speed_window_quality(mark_directional_speed)
            delta_c = (
                self.erase_rate
                * dist_weight
                * face_weight
                * force_gain[:, None]
                * speed_gain
                * flat_contact_quality[:, None]
            )
            delta_c = torch.where(active_mask, delta_c, torch.zeros_like(delta_c))
            self.last_delta_concentration = delta_c
            self.last_total_delta_concentration = delta_c.sum(dim=1)
            self.last_num_marks_updated = (delta_c > 0.0).float().sum(dim=1)
            self.mark_concentration = torch.clamp(self.mark_concentration - delta_c, 0.0, 1.0)
            self.mark_erased = self.mark_concentration <= self.erased_concentration_thresh
        self._sync_mark_poses()

    def _get_erased_ratio(self):
        erased_count = self.mark_erased.float().sum(dim=1)
        return erased_count / float(self.num_marks), erased_count

    def _get_active_mark(self):
        unerased = ~self.mark_erased
        idx_rng = (
            torch.arange(self.num_marks, device=self.device, dtype=torch.float32)
            .unsqueeze(0)
            .expand(self.num_envs, -1)
        )
        filled = torch.where(
            unerased,
            idx_rng,
            torch.full_like(idx_rng, float(self.num_marks)),
        )
        active_idx = filled.min(dim=1).values.long().clamp(max=self.num_marks - 1)
        has_target = unerased.any(dim=1)
        b_idx = torch.arange(self.num_envs, device=self.device)
        active_local_xy = self.mark_local_xy[b_idx, active_idx]
        board_pos = self.curved_surface.pose.p
        active_pos = self._surface_to_world_batch(
            board_pos,
            active_local_xy[:, 0],
            active_local_xy[:, 1],
            radial_offset=float(self.eraser_half_size[2]) + float(self.contact_target_margin),
        )
        return active_pos, active_local_xy, active_idx, has_target

    def evaluate(self):
        is_grasped = self.agent.is_grasping(self.eraser, max_angle=35)
        self._update_erasing_state(is_grasped)
        erase_ratio, erased_count = self._get_erased_ratio()
        active_pos, active_local_xy, active_idx, has_target = self._get_active_mark()
        b_idx = torch.arange(self.num_envs, device=self.device)
        active_mark_concentration = self.mark_concentration[b_idx, active_idx]
        active_contact_hold = self.mark_contact_hold[b_idx, active_idx].to(torch.float32)
        active_mark_dist = self.last_mark_dist[b_idx, active_idx]
        active_erase_candidate = self.last_erase_candidate[b_idx, active_idx]
        active_stable_contact = self.last_stable_contact[b_idx, active_idx]
        active_delta_concentration = self.last_delta_concentration[b_idx, active_idx]
        qvel = self.agent.robot.get_qvel()
        robot_static = torch.linalg.norm(qvel, axis=1) < self.post_erase_static_thresh
        lift_height = self._surface_signed_distance(self.eraser.pose.p) - self.eraser_half_size[2].to(self.device)
        lift_ok = (
            (lift_height >= float(self.lift_height_min))
            & (lift_height <= float(self.lift_height_max))
        )
        erase_done = erase_ratio >= self.success_erase_ratio
        success = erase_done & is_grasped & lift_ok & robot_static
        out = dict(
            success=success,
            erase_done=erase_done,
            erase_ratio=erase_ratio,
            erased_count=erased_count,
            active_mark_idx=active_idx.to(torch.float32),
            active_mark_concentration=active_mark_concentration,
            active_contact_hold=active_contact_hold,
            active_mark_dist=active_mark_dist,
            active_erase_candidate=active_erase_candidate,
            active_stable_contact=active_stable_contact,
            active_delta_concentration=active_delta_concentration,
            total_delta_concentration=self.last_total_delta_concentration,
            num_marks_updated_this_step=self.last_num_marks_updated,
            mean_mark_concentration=self.mark_concentration.mean(dim=1),
            min_mark_concentration=self.mark_concentration.min(dim=1).values,
            max_mark_concentration=self.mark_concentration.max(dim=1).values,
            robot_static=robot_static,
            is_grasped=is_grasped,
            lift_height=lift_height,
            eraser_surface_dist=self.last_eraser_surface_dist,
            contact_height_quality=self.last_contact_height_quality,
            lift_ok=lift_ok,
            normal_force=self.last_normal_force,
            tangential_speed=self.last_tangential_speed,
            directional_speed=self.last_directional_speed,
            eraser_flatness=self.last_eraser_flatness,
            eraser_tilt_angle=self.last_eraser_tilt_angle,
            bottom_z_spread=self.last_bottom_z_spread,
            bottom_z_error=self.last_bottom_z_error,
            flat_contact_ok=self.last_flat_contact_ok,
            flat_contact_quality=self.last_flat_contact_quality,
            finger_board_clearance=self.last_finger_board_clearance,
            finger_board_force=self.last_finger_board_force,
            finger_table_force=self.last_finger_table_force,
            finger_obstruction_force=self.last_finger_obstruction_force,
            finger_obstructed=self.last_finger_obstructed,
            finger_clearance_ok=self.last_finger_clearance_ok,
        )
        return out

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            erase_ratio, _ = self._get_erased_ratio()
            qpos = self.agent.robot.get_qpos()
            gripper_width = (self.agent.robot.get_qlimits()[0, -1, 1] * 2).to(self.device)
            gripper_open_frac = torch.clamp(
                torch.sum(qpos[:, -2:], dim=1) / (gripper_width + 1e-6),
                0.0,
                1.0,
            )
            obs.update(
                eraser_pose=self.eraser.pose.raw_pose,
                surface_pose=self.curved_surface.pose.raw_pose,
                eraser_to_surface=self.curved_surface.pose.p - self.eraser.pose.p,
                tcp_to_eraser=self.eraser.pose.p - self.agent.tcp.pose.p,
                is_grasped=info["is_grasped"].float().unsqueeze(-1),
                gripper_open_frac=gripper_open_frac.unsqueeze(-1),
                erase_ratio=erase_ratio.unsqueeze(-1),
                erase_done=info["erase_done"].float().unsqueeze(-1),
                lift_height=info["lift_height"].unsqueeze(-1),
                lift_ok=info["lift_ok"].float().unsqueeze(-1),
                eraser_surface_dist=self.last_eraser_surface_dist.unsqueeze(-1),
                contact_height_quality=self.last_contact_height_quality.unsqueeze(-1),
                normal_force=self.last_normal_force.unsqueeze(-1),
                tangential_speed=self.last_tangential_speed.unsqueeze(-1),
                eraser_flatness=self.last_eraser_flatness.unsqueeze(-1),
                eraser_tilt_angle=self.last_eraser_tilt_angle.unsqueeze(-1),
                bottom_z_spread=self.last_bottom_z_spread.unsqueeze(-1),
                bottom_z_error=self.last_bottom_z_error.unsqueeze(-1),
                flat_contact_ok=self.last_flat_contact_ok.float().unsqueeze(-1),
                flat_contact_quality=self.last_flat_contact_quality.unsqueeze(-1),
                directional_speed=self.last_directional_speed.unsqueeze(-1),
                finger_board_clearance=self.last_finger_board_clearance.unsqueeze(-1),
                finger_board_force=self.last_finger_board_force.unsqueeze(-1),
                finger_table_force=self.last_finger_table_force.unsqueeze(-1),
                finger_obstruction_force=self.last_finger_obstruction_force.unsqueeze(-1),
                finger_obstructed=self.last_finger_obstructed.float().unsqueeze(-1),
                finger_clearance_ok=self.last_finger_clearance_ok.float().unsqueeze(-1),
            )
            active_pos, active_local_xy, _, has_target = self._get_active_mark()
            eraser_lx, eraser_ly = self._world_to_surface_batch(
                self.eraser.pose.p,
                self.curved_surface.pose.p,
            )
            eraser_local_xy = torch.stack([eraser_lx, eraser_ly], dim=-1)
            obs.update(
                active_mark_pos=active_pos,
                eraser_to_active_mark=active_pos - self.eraser.pose.p,
                eraser_local_to_active_mark=active_local_xy - eraser_local_xy,
                mark_concentration=self.mark_concentration,
                active_mark_concentration=info["active_mark_concentration"].unsqueeze(-1),
                active_contact_hold=info["active_contact_hold"].unsqueeze(-1),
                active_erase_candidate=info["active_erase_candidate"].float().unsqueeze(-1),
                active_stable_contact=info["active_stable_contact"].float().unsqueeze(-1),
                active_delta_concentration=info["active_delta_concentration"].unsqueeze(-1),
                total_delta_concentration=info["total_delta_concentration"].unsqueeze(-1),
                num_marks_updated_this_step=info["num_marks_updated_this_step"].unsqueeze(-1),
                has_active_mark=has_target.float().unsqueeze(-1),
            )
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        gripper_pos = self.agent.tcp.pose.p
        eraser_pos = self.eraser.pose.p
        is_grasped = self.agent.is_grasping(self.eraser, max_angle=35)

        to_eraser_dist = torch.linalg.norm(gripper_pos - eraser_pos, axis=1)
        reward = (1.0 - torch.tanh(5.0 * to_eraser_dist)).clone()
        grasped = is_grasped.float()
        if hasattr(self, "eraser_initial_pos"):
            eraser_initial_pos = self.eraser_initial_pos
        else:
            eraser_initial_pos = eraser_pos.detach()

        reward += 0.75 * grasped

        patch_metrics = self._get_eraser_stain_patch_metrics()
        mark_dist = patch_metrics["patch_dist"]
        mark_patch_covered = patch_metrics["covered"]
        unerased = ~self.mark_erased
        active_mark_pos, active_local_xy, first_unerased_idx, has_target = self._get_active_mark()
        b_idx = torch.arange(self.num_envs, device=self.device)
        dist_to_active = mark_dist[b_idx, first_unerased_idx]
        to_board_dist = torch.linalg.norm(eraser_pos - active_mark_pos, axis=1)
        active_xy_dist = dist_to_active
        contact_z_error = torch.linalg.norm(eraser_pos - active_mark_pos, dim=1)
        eraser_surface_dist = self._surface_signed_distance(eraser_pos) - self.eraser_half_size[2].to(self.device)
        contact_height_quality = torch.exp(
            -((eraser_surface_dist / (float(self.contact_height_reward_sigma) + 1e-6)) ** 2)
        )
        near_active = dist_to_active < self.erase_dist_thresh
        idx_int = (
            torch.arange(self.num_marks, device=self.device)
            .unsqueeze(0)
            .expand(self.num_envs, -1)
        )
        current_target_mask = idx_int == first_unerased_idx[:, None]
        local_order_window = (
            (idx_int >= first_unerased_idx[:, None])
            & (idx_int <= first_unerased_idx[:, None] + 1)
        )
        ordered_patch_near = (mark_patch_covered & unerased & current_target_mask).any(dim=1)
        next_patch_near = (mark_patch_covered & unerased & local_order_window & (~current_target_mask)).any(dim=1)
        flat_metrics = self._get_eraser_flatness_metrics()
        flatness = flat_metrics["flatness"]
        eraser_tilt_angle = flat_metrics["tilt_angle"]
        bottom_z_spread = flat_metrics["bottom_z_spread"]
        bottom_z_error = flat_metrics["bottom_z_error"]
        flat_contact_ok = flat_metrics["flat_ok"]
        tilt_quality = torch.exp(
            -((eraser_tilt_angle / (float(self.erase_tilt_gate_thresh) + 1e-6)) ** 2)
        )
        spread_quality = torch.exp(
            -((bottom_z_spread / (float(self.erase_z_spread_gate_thresh) + 1e-6)) ** 2)
        )
        z_error_quality = torch.exp(
            -((bottom_z_error / (float(self.erase_z_error_gate_thresh) + 1e-6)) ** 2)
        )
        flat_pose_quality = tilt_quality * spread_quality
        flat_contact_quality = flat_pose_quality * z_error_quality
        gripper_metrics = self._get_gripper_contact_metrics()
        finger_board_clearance = gripper_metrics["finger_board_clearance"]
        finger_board_force = gripper_metrics["finger_board_force"]
        finger_table_force = gripper_metrics["finger_table_force"]
        finger_obstruction_force = gripper_metrics["finger_obstruction_force"]
        finger_obstructed = gripper_metrics["finger_obstructed"]
        finger_clearance_ok = gripper_metrics["finger_clearance_ok"]
        clearance_quality = torch.clamp(
            finger_board_clearance / (float(self.min_finger_board_clearance) + 1e-6),
            0.0,
            1.0,
        )
        active = has_target.float()
        pre_erase = grasped * active
        grasp_lift_height = torch.clamp(eraser_pos[:, 2] - eraser_initial_pos[:, 2], 0.0, 0.12)
        grasp_lift_progress = torch.clamp(
            grasp_lift_height / (float(self.lift_height_target) + 1e-6),
            0.0,
            1.0,
        )
        carry_height_quality = torch.exp(
            -((grasp_lift_height - float(self.lift_height_target)) / 0.055) ** 2
        )
        active_xy_quality = torch.exp(-28.0 * active_xy_dist)
        surface_dist_quality = torch.exp(-12.0 * to_board_dist)
        height_band_quality = torch.exp(
            -((torch.abs(eraser_surface_dist) / 0.055) ** 2)
        )
        num_un = unerased.float().sum(dim=1).clamp(min=1.0)
        cover_sum = (torch.exp(-18.0 * mark_dist) * unerased.float()).sum(dim=1) / num_un
        active_cover = torch.exp(-22.0 * dist_to_active)
        ev = self.eraser.linear_velocity
        arc_tangent = self._arc_tangent_world_batch(active_local_xy[:, 1])
        ev_board_x = (ev * arc_tangent).sum(dim=1)
        sweep_speed = torch.abs(ev_board_x)
        signed_speed_quality = self._speed_window_quality(sweep_speed)
        near_board_pose = (
            (dist_to_active < 0.075)
            & (torch.abs(eraser_surface_dist) < 0.065)
            & has_target
        )

        reward += 1.4 * grasp_lift_progress * pre_erase
        reward += 0.6 * carry_height_quality * pre_erase
        reward += 0.9 * surface_dist_quality * pre_erase
        reward += 1.1 * active_xy_quality * pre_erase
        reward += 1.5 * contact_height_quality * active_xy_quality * pre_erase
        reward += 0.5 * height_band_quality * active_xy_quality * pre_erase
        reward += 0.8 * active_cover * pre_erase
        reward += 0.12 * cover_sum * grasped
        reward += 0.8 * signed_speed_quality * pre_erase * near_active.float()
        reward += 0.8 * flat_pose_quality * grasped * near_board_pose.float()
        reward += 0.6 * clearance_quality * grasped * near_board_pose.float()
        reward += 0.6 * ordered_patch_near.float() * pre_erase
        reward += 0.12 * next_patch_near.float() * pre_erase

        self._update_erasing_state(is_grasped)
        conc_drop_per_mark = (self._concentration_snapshot_before_update - self.mark_concentration).clamp(min=0.0)
        conc_drop = conc_drop_per_mark.sum(dim=1)
        ordered_conc_drop = (conc_drop_per_mark * current_target_mask.float()).sum(dim=1)
        local_order_conc_drop = (conc_drop_per_mark * local_order_window.float()).sum(dim=1)
        reward += 4.0 * conc_drop
        reward += 24.0 * ordered_conc_drop
        reward += 6.0 * local_order_conc_drop

        erase_ratio, erased_count = self._get_erased_ratio()
        erase_done = erase_ratio >= self.success_erase_ratio
        concentration_progress = 1.0 - self.mark_concentration.mean(dim=1)
        erased_delta = torch.clamp(erased_count - self._prev_erased_count, min=0.0)
        newly_erase_done = erase_done & (self._prev_erased_count < float(self.num_marks))
        reward += 14.0 * erased_delta
        reward += 18.0 * newly_erase_done.float()
        reward += 2.0 * erase_ratio + 1.5 * concentration_progress

        height_ok = torch.abs(eraser_surface_dist) < self.erase_height_thresh
        force_in_window = (self.last_normal_force > self.force_min) & (self.last_normal_force < self.force_max)
        has_contact_force = self.last_normal_force > float(self.contact_force_present_thresh)
        directional_speed = self.last_directional_speed
        speed_ok = (
            (directional_speed > float(self.directional_speed_min))
            & (directional_speed < float(self.directional_speed_max))
        )
        near_contact_target = near_active & height_ok & is_grasped & has_target
        near_surface_target = near_active & is_grasped & has_target
        erase_posture_ok = (
            (eraser_tilt_angle <= float(self.erase_tilt_gate_thresh))
            & (bottom_z_spread <= float(self.erase_z_spread_gate_thresh))
            & (bottom_z_error <= float(self.erase_z_error_gate_thresh))
            & (flat_contact_quality >= float(self.erase_flat_quality_min))
        )
        clean_contact_target = (
            near_contact_target
            & ordered_patch_near
            & has_contact_force
            & erase_posture_ok
            & (~finger_obstructed)
        )
        active_stable_contact = self.last_stable_contact[b_idx, first_unerased_idx]
        active_hold_fraction = (
            self.mark_contact_hold[b_idx, first_unerased_idx].float()
            / float(self.hold_steps_required)
        ).clamp(0.0, 1.0)
        force_quality = torch.exp(-0.20 * torch.abs(self.last_normal_force - self.force_ref))
        speed_quality = self._speed_window_quality(directional_speed)
        force_ramp_quality = torch.clamp(
            self.last_normal_force / (float(self.force_ref) + 1e-6),
            0.0,
            1.0,
        )
        valid_motion_contact = clean_contact_target & speed_ok & force_in_window
        reward += 0.9 * force_quality * flat_contact_quality * near_contact_target.float()
        reward += 1.2 * force_ramp_quality * flat_contact_quality * near_contact_target.float()
        reward += 1.1 * contact_height_quality * near_surface_target.float()
        reward += (
            2.5
            * force_in_window.float()
            * speed_quality
            * flat_contact_quality
            * clean_contact_target.float()
        )
        reward += 2.5 * active_hold_fraction * clean_contact_target.float() * (~erase_done).float()
        reward += 3.5 * active_stable_contact.float() * speed_quality * flat_contact_quality * (~erase_done).float()
        reward += 1.5 * valid_motion_contact.float() * active_hold_fraction * (~erase_done).float()
        hover_near_mark = near_active & height_ok & is_grasped & (self.last_normal_force < self.force_min)
        no_force_hover = near_contact_target & (~has_contact_force)

        qvel = self.agent.robot.get_qvel()
        robot_speed = torch.linalg.norm(qvel, axis=1)
        post_erase_static = robot_speed < self.post_erase_static_thresh
        lift_height = eraser_surface_dist
        lift_progress = torch.clamp(
            lift_height / (float(self.lift_height_target) + 1e-6),
            0.0,
            1.0,
        )
        lift_target_reward = torch.exp(
            -((lift_height - float(self.lift_height_target)) / float(self.lift_height_sigma)) ** 2
        )
        lift_ok = (
            (lift_height >= float(self.lift_height_min))
            & (lift_height <= float(self.lift_height_max))
        )
        post_erase_grasp = erase_done.float() * is_grasped.float()
        reward += 4.0 * post_erase_grasp
        reward += 8.0 * lift_progress * post_erase_grasp
        reward += 9.0 * lift_target_reward * post_erase_grasp
        reward += 14.0 * lift_ok.float() * post_erase_static.float() * post_erase_grasp
        self._prev_erased_count = erased_count.clone()

        success = info["success"]
        reward[success] = self._reward_normalize_scale
        reward = torch.where(torch.isfinite(reward), reward, torch.zeros_like(reward))
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs, action, info) / self._reward_normalize_scale


ENV_ID = "CurvedSurfaceErasing"


@register_env(ENV_ID, max_episode_steps=300, asset_download_ids=["ReplicaCAD"])
class CurvedSurfaceErasingEnv(CurvedSurfaceErasingBaseEnv):
    planning_tool_mount_enabled = True
    pad_thickness = .018
    cleaning_force_low = 4.0
    cleaning_force_target = 5.5
    damage_force = 7.5
    damage_budget = .025
    cleaning_distance = .010
    contact_pressure_sigma_m = .009
    erase_patch_face_gap_thresh = .030
    success_hold_steps = 8
    stain_x_jitter = .012
    stain_arc_jitter = .008
    erase_rate = 0.0

    def _load_scene(self, options):
        super()._load_scene(options)
        self._mount_local = Pose.create_from_pq(p=[0, 0, .025], q=[0, 0, 1, 0])
        self.tool_mount = self.scene.create_drive(
            self.agent.tcp, sapien.Pose([0, 0, .025], [0, 0, 1, 0]), self.eraser, sapien.Pose()
        )
        for axis in ('x', 'y', 'z'):
            getattr(self.tool_mount, 'set_limit_' + axis)(0., 0.)
        for drive in self.tool_mount._objs:
            drive.set_limit_twist(0., 0.)
            drive.set_drive_property_swing(1000., 10., force_limit=100., mode='force')
        original = self.agent.is_grasping
        def attached(obj, *args, **kwargs):
            if obj is self.eraser:
                return self._mount_integrity()[0]
            return original(obj, *args, **kwargs)
        self.agent.is_grasping = attached

    def _mount_integrity(self):
        expected = self.agent.tcp.pose * self._mount_local
        error = torch.linalg.norm(expected.p - self.eraser.pose.p, dim=1)
        dot = (expected.q * self.eraser.pose.q).sum(1).abs().clamp(0, 1)
        angle = 2 * torch.acos(dot)
        return (error < .003) & (angle < .12), error, angle

    def _sync_mark_poses(self, env_idx=None):
        cached = getattr(self, '_pad_rendered_marks', None)
        if env_idx is None and cached is not None and cached.shape == self.mark_erased.shape:
            if torch.equal(cached, self.mark_erased):
                return
        super()._sync_mark_poses(env_idx)
        if self.scene.gpu_sim_enabled:
            self.scene.px.gpu_apply_rigid_dynamic_data()
        if env_idx is None or cached is None or cached.shape != self.mark_erased.shape:
            self._pad_rendered_marks = self.mark_erased.clone()
        else:
            cached[env_idx] = self.mark_erased[env_idx]

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        n, dev = self.num_envs, self.device
        if not hasattr(self, 'pad_params') or self.pad_params.shape[0] != n:
            self.pad_params = torch.zeros((n, 6), device=dev)
            self.pad_stratum = torch.zeros(n, dtype=torch.long, device=dev)
            for name in ('pad_force_n', 'pad_damage', 'pad_peak_n', 'pad_hold',
                         'pad_force_sum', 'pad_samples', 'pad_last_step'):
                setattr(self, name, torch.zeros(n, device=dev))
        m = len(env_idx)
        stratum = options.get('pad_stratum')
        if stratum is None:
            s = torch.randint(0, 8, (m,), device=dev)
        else:
            s_arr = np.broadcast_to(np.asarray(stratum, dtype=np.int64).reshape(-1), (m,))
            if np.any((s_arr < 0) | (s_arr >= 8)):
                raise ValueError('pad_stratum must be in [0, 8)')
            s = torch.as_tensor(s_arr.copy(), dtype=torch.long, device=dev)
        self.pad_stratum[env_idx] = s
        u = torch.rand((m, 6), device=dev)
        self.pad_params[env_idx] = torch.stack([
            1100. * (1.4 ** (s % 4).float()) * (.94 + .12*u[:, 0]),
            3. + 2.*u[:, 1],
            .22 + .10*u[:, 2],
            .55 + .10*u[:, 3],
            (s // 4).float()*np.pi + (u[:, 4]-.5)*.5,
            (s//4).float()*.006-.003+(u[:, 5]-.5)*.001,
        ], dim=1)
        for name in ('pad_force_n', 'pad_damage', 'pad_peak_n', 'pad_hold', 'pad_force_sum', 'pad_samples'):
            getattr(self, name)[env_idx] = 0
        self.pad_last_step[env_idx] = -1
        if self.scene.gpu_sim_enabled:
            self.scene._gpu_apply_all()
            self.scene.px.gpu_update_articulation_kinematics()
            self.scene._gpu_fetch_all()
        pose = self.agent.tcp.pose * self._mount_local
        self.eraser.set_pose(Pose.create_from_pq(p=pose.p[env_idx], q=pose.q[env_idx]))
        self.eraser.set_linear_velocity(torch.zeros((len(env_idx), 3), device=self.device))
        self.eraser.set_angular_velocity(torch.zeros((len(env_idx), 3), device=self.device))
        u2 = torch.rand((len(env_idx), 3), device=self.device)
        self.pad_params[env_idx, 0] = 700. * 2. ** (s % 4).float() * (.96 + .08 * u2[:, 0])
        self.pad_params[env_idx, 3] = .30 + .08 * u2[:, 1]
        self.pad_params[env_idx, 5] = (s // 4).float() * .006 - .003 + (u2[:, 2] - .5) * .001

    def _before_control_step(self):
        super()._before_control_step()
        self.pad_force_sum.zero_()
        self.pad_samples.zero_()

    def _before_simulation_step(self):
        super()._before_simulation_step()
        if not hasattr(self, 'pad_params'):
            return
        if self.scene.gpu_sim_enabled:
            self.scene.px.gpu_fetch_rigid_dynamic_data()
        p = self.eraser.pose.p
        normal = self._surface_radial_normal(p)
        x, arc = self._world_to_surface_batch(p, self.curved_surface.pose.p)
        gap = self._surface_signed_distance(p) - self.eraser_half_size[2].to(self.device)
        k, damping, mu, ripple, phase, offset = self.pad_params.unbind(1)
        local_k = k * (1 + ripple*torch.sin(2*np.pi*arc/.075 + phase))
        rest = self.pad_thickness + offset + .0015*torch.sin(2*np.pi*arc/.075+phase+np.pi/2)
        compression = (rest - gap).clamp(min=0, max=.018)
        vn = (self.eraser.linear_velocity*normal).sum(1)
        fn = (local_k*compression - damping*vn).clamp(0, 30)
        yaw = float(self._surface_world_yaw())
        d = p-self.curved_surface.pose.p
        xx = np.cos(yaw)*d[:, 0]+np.sin(yaw)*d[:, 1]
        yy = -np.sin(yaw)*d[:, 0]+np.cos(yaw)*d[:, 1]
        inside = (xx.abs()<self.surface_half_x) & (yy.abs()<self.surface_radius*np.sin(self._surface_max_phi())) & (compression>0)
        fn = torch.where(inside, fn, torch.zeros_like(fn))
        tangent = self.eraser.linear_velocity-vn[:, None]*normal
        friction = -mu[:, None]*fn[:, None]*tangent/torch.sqrt((tangent*tangent).sum(1, keepdim=True)+.015**2)
        force = fn[:, None]*normal+friction
        lever = -normal*(float(self.eraser_half_size[2])+self.pad_thickness)
        torque = torch.cross(lever, friction, dim=1)
        if self.scene.gpu_sim_enabled:
            buf = self.eraser.px.cuda_rigid_body_force.torch()
            buf[self.eraser._body_data_index, :3] = force
            self.eraser.px.cuda_rigid_body_torque.torch()[self.eraser._body_data_index, :3] = torque
            self.eraser.px.gpu_apply_rigid_dynamic_force()
            self.eraser.px.gpu_apply_rigid_dynamic_torque()
        else:
            for b, f, r in zip(self.eraser._bodies, force.cpu().numpy(), lever.cpu().numpy()):
                b.add_force_at_point(force=f, point=b.pose.p+r)
        self.pad_force_sum += fn
        self.pad_samples += 1

    def _update_erasing_state(self, is_grasped):
        super()._update_erasing_state(is_grasped)
        if not hasattr(self, 'pad_last_step'):
            return
        step = self._elapsed_steps
        fresh = step != self.pad_last_step
        if not fresh.any():
            return
        self.pad_last_step = step.clone()
        pad_force = self.pad_force_sum/self.pad_samples.clamp_min(1)
        gap = self._surface_signed_distance(self.eraser.pose.p)-self.eraser_half_size[2].to(self.device)
        backing = torch.where((pad_force>0)&is_grasped&(gap<=.001), self.last_normal_force, torch.zeros_like(pad_force))
        fn = pad_force + backing
        self.pad_force_n = fn
        self.pad_peak_n = torch.maximum(self.pad_peak_n, fn)
        normal = self._surface_radial_normal(self.eraser.pose.p)
        vel = self.eraser.linear_velocity
        vt = torch.linalg.norm(vel-(vel*normal).sum(1, keepdim=True)*normal, dim=1)
        travel = vt.clamp(max=.15)/float(self.control_freq)
        patch = self._get_eraser_stain_patch_metrics()
        covered = patch['covered'] & (patch['patch_dist'] < .025)
        valid = fresh & is_grasped & (self.last_eraser_tilt_angle < .55) & (fn>0)
        gain = ((fn-self.cleaning_force_low)/(self.cleaning_force_target-self.cleaning_force_low)).clamp(0, 1)
        _, center_arc = self._world_to_surface_batch(self.eraser.pose.p,self.curved_surface.pose.p)
        pressure_shape = torch.exp(-.5*((self.mark_local_xy[:,:,1]-center_arc[:,None])/self.contact_pressure_sigma_m).square())
        delta = covered.float()*pressure_shape*valid[:, None]*gain[:, None]*travel[:, None]/self.cleaning_distance
        self.mark_concentration = (self.mark_concentration-delta).clamp(0, 1)
        self.mark_erased = self.mark_concentration <= self.erased_concentration_thresh
        self.last_delta_concentration = delta
        self.last_total_delta_concentration = delta.sum(1)
        self.pad_damage += fresh * (fn-self.damage_force).clamp_min(0).square()*travel
        self.pad_damage += fresh * (fn-14.).clamp_min(0).square()*.0001
        self.last_normal_force = fn
        self._sync_mark_poses()

    def _step_action(self, action):
        if action is not None:
            if isinstance(action, dict) and 'action' in action:
                action = dict(action)
                arr = torch.as_tensor(action['action'], device=self.device, dtype=torch.float32).clone()
                arr[..., :6] *= .1
                action['action'] = arr
            else:
                action = torch.as_tensor(action, device=self.device, dtype=torch.float32).clone()
                action[..., :6] *= .1
        return super()._step_action(action)

    def evaluate(self):
        info = super().evaluate()
        geometric = info['success']
        damaged = self.pad_damage >= self.damage_budget
        if not hasattr(self, '_pad_hold_step') or self._pad_hold_step.shape != self._elapsed_steps.shape:
            self._pad_hold_step = torch.full_like(self._elapsed_steps, -1)
        fresh = self._pad_hold_step != self._elapsed_steps
        self._pad_hold_step = self._elapsed_steps.clone()
        self.pad_hold = torch.where(fresh, torch.where(geometric & ~damaged, self.pad_hold+1, torch.zeros_like(self.pad_hold)), self.pad_hold)
        attached, error, angle = self._mount_integrity()
        info.update(success=(self.pad_hold>=self.success_hold_steps)&~damaged,
                    fail=damaged, geometric_success=geometric, damaged=damaged,
                    pad_damage=self.pad_damage, pad_force_n=self.pad_force_n,
                    pad_peak_n=self.pad_peak_n, hold_count=self.pad_hold,
                    tool_attached=attached, mount_translation_error=error, mount_rotation_error=angle)
        return info
