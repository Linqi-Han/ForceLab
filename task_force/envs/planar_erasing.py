# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Portions adapted from ManiSkill (https://github.com/haosulab/ManiSkill), Apache-2.0 License.

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat

import mani_skill.envs.utils.randomization as randomization
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.geometry import rotation_conversions
from mani_skill.utils.geometry.rotation_conversions import quaternion_to_matrix
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose

from .base_env import ForceLabTableBaseEnv

@dataclass(frozen=True)
class PlanarErasingSupportConfig:
    horizon: int = 360
    control_hz: int = 20
    sim_hz: int = 200
    mount_height_m: float = .028
    mount_travel_m: float = .020
    mount_mass_kg: float = .25
    stiffness_min_npm: float = 600.
    stiffness_max_npm: float = 18000.
    damping_ratio: float = .9
    support_sway_min_m: float = .0008
    support_sway_max_m: float = .0020
    support_sway_min_hz: float = .65
    support_sway_max_hz: float = 1.4
    desired_force_n: float = 8.
    progress_force_floor_n: float = 3.
    progress_force_full_n: float = 8.
    overload_force_n: float = 14.
    overload_budget_ns: float = .9
    impact_force_n: float = 35.
    impact_duration_s: float = .02
    clean_distance_m: float = .018
    clean_fraction: float = .95
    cell_clean_concentration: float = .10
    max_erase_tilt_rad: float = .35
    slip_deadzone_mps: float = .001
    slip_cap_mps: float = .15
    release_min_m: float = .025
    release_max_m: float = .12
    terminal_hold_steps: int = 3

    def __post_init__(self):
        assert 0 < self.stiffness_min_npm < self.stiffness_max_npm
        assert self.desired_force_n / self.stiffness_min_npm < self.mount_travel_m
        assert self.mount_height_m > self.mount_travel_m + .003
        assert self.progress_force_floor_n < self.progress_force_full_n < self.overload_force_n


class PlanarErasingBaseEnv(ForceLabTableBaseEnv):

    @property
    def _default_sim_config(self):
        config = super()._default_sim_config
        config.sim_freq = 200
        config.control_freq = 20
        config.scene_config.contact_offset = 0.002
        config.scene_config.rest_offset = 0.0
        config.scene_config.solver_position_iterations = 32
        config.scene_config.solver_velocity_iterations = 4
        config.scene_config.enable_ccd = True
        return config

    board_half_size = torch.tensor([0.17, 0.12, 0.003], dtype=torch.float32)
    eraser_half_size = torch.tensor([0.035, 0.018, 0.02], dtype=torch.float32)
    mark_half_size = torch.tensor([0.012, 0.0025, 0.0007], dtype=torch.float32)
    num_marks = 4
    erase_dist_thresh = 0.03
    erase_height_thresh = 0.006
    success_erase_ratio = 1.0
    lift_height_min = 0.045
    lift_height_target = 0.075
    lift_height_max = 0.13
    lift_height_sigma = 0.025
    post_erase_static_thresh = 0.22

    force_min = 5.0
    force_ref = 10.0
    force_max = 30.0
    tangential_speed_min = 0.02
    tangential_speed_ref = 0.08
    hold_steps_required = 2
    mark_sigma = 0.02
    erase_rate = 0.30
    erased_concentration_thresh = 0.10
    _reward_normalize_scale = 60.0
    contact_target_margin = -0.0015
    contact_height_sigma = 0.006
    flat_contact_tilt_thresh = float(np.deg2rad(12.0))
    erase_tilt_gate_thresh = float(np.deg2rad(35.0))
    flat_contact_reward_tilt = float(np.deg2rad(6.0))
    flat_contact_z_spread_thresh = 0.012
    flat_contact_z_error_thresh = 0.012
    erase_z_spread_gate_thresh = 0.025
    erase_z_error_gate_thresh = 0.025
    contact_force_present_thresh = 1.0
    target_grasp_top_clearance = 0.006
    min_grasp_z_above_eraser_center = 0.022
    min_finger_board_clearance = 0.014
    finger_contact_force_thresh = 1.0

    board_yaw_offset = float(np.pi / 2.0)
    eraser_yaw_offset = float(np.pi / 2.0)

    board_local_xy_center = (0.00, 0.12)

    def __init__(
        self,
        *args,
        robot_init_qpos_noise: float = 0.02,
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

    def _board_world_quat_batch(self, b: int, device: torch.device) -> torch.Tensor:
        q_world = np.asarray(
            euler2quat(0.0, 0.0, float(self.table_yaw) + self.board_yaw_offset),
            dtype=np.float32,
        )
        return torch.tensor(q_world, device=device, dtype=torch.float32).unsqueeze(0).repeat(b, 1)

    def _board_world_yaw(self) -> float:
        return float(self.table_yaw) + float(self.board_yaw_offset)

    def _eraser_world_quat_batch(self, b: int, device: torch.device) -> torch.Tensor:
        q_world = np.asarray(
            euler2quat(0.0, 0.0, self.eraser_yaw_offset),
            dtype=np.float32,
        )
        return torch.tensor(q_world, device=device, dtype=torch.float32).unsqueeze(0).repeat(b, 1)

    def _board_local_to_world_xy_batch(
        self,
        board_pos_xy: torch.Tensor,
        local_x: torch.Tensor,
        local_y: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        yaw = self._board_world_yaw()
        c = float(np.cos(yaw))
        s = float(np.sin(yaw))
        wx = board_pos_xy[:, 0] + c * local_x - s * local_y
        wy = board_pos_xy[:, 1] + s * local_x + c * local_y
        return wx, wy

    def _world_xy_to_board_local_batch(
        self, world_xy: torch.Tensor, board_pos_xy: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        yaw = self._board_world_yaw()
        c = float(np.cos(yaw))
        s = float(np.sin(yaw))
        dx = world_xy[:, 0] - board_pos_xy[:, 0]
        dy = world_xy[:, 1] - board_pos_xy[:, 1]
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        return lx, ly

    def _get_eraser_flatness_metrics(self) -> dict[str, torch.Tensor]:
        eraser_rot = rotation_conversions.quaternion_to_matrix(self.eraser.pose.q)
        board_rot = rotation_conversions.quaternion_to_matrix(self.board.pose.q)
        board_normal = board_rot[:, :, 2]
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
        corner_z = (
            self.eraser.pose.p[:, None, 2]
            + signs[None, :, 0] * hx * x_axis[:, None, 2]
            + signs[None, :, 1] * hy * y_axis[:, None, 2]
            - hz * z_axis[:, None, 2]
        )
        board_top = self.board.pose.p[:, 2] + self.board_half_size[2].to(self.device)
        bottom_z_spread = corner_z.max(dim=1).values - corner_z.min(dim=1).values
        bottom_z_error = torch.abs(corner_z - board_top[:, None]).mean(dim=1)
        flat_ok = (
            (tilt_angle <= float(self.flat_contact_tilt_thresh))
            & (bottom_z_spread <= float(self.flat_contact_z_spread_thresh))
            & (bottom_z_error <= float(self.flat_contact_z_error_thresh))
        )
        return dict(
            flatness=flatness,
            tilt_angle=tilt_angle,
            bottom_z_min=corner_z.min(dim=1).values,
            bottom_z_max=corner_z.max(dim=1).values,
            bottom_z_spread=bottom_z_spread,
            bottom_z_error=bottom_z_error,
            flat_ok=flat_ok,
        )

    def _get_gripper_contact_metrics(self) -> dict[str, torch.Tensor]:
        board_top = self.board.pose.p[:, 2] + self.board_half_size[2].to(self.device)
        finger1_z = self.agent.finger1pad_link.pose.p[:, 2]
        finger2_z = self.agent.finger2pad_link.pose.p[:, 2]
        min_finger_z = torch.minimum(finger1_z, finger2_z)
        finger_board_clearance = min_finger_z - board_top
        finger_table_clearance = min_finger_z - float(self.table_height)

        f1_board = torch.linalg.norm(
            self.scene.get_pairwise_contact_forces(self.agent.finger1_link, self.board),
            dim=1,
        )
        f2_board = torch.linalg.norm(
            self.scene.get_pairwise_contact_forces(self.agent.finger2_link, self.board),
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
            finger_table_clearance=finger_table_clearance,
            finger_board_force=finger_board_force,
            finger_table_force=finger_table_force,
            finger_obstruction_force=finger_obstruction_force,
            finger_obstructed=finger_obstructed,
            finger_clearance_ok=finger_clearance_ok,
        )

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        with torch.device(self.device):
            b = len(env_idx)
            n = self.num_envs
            dev = self.device

            board_lx = randomization.uniform(
                low=torch.tensor(self.board_local_xy_center[0] - 0.01, device=dev),
                high=torch.tensor(self.board_local_xy_center[0] + 0.01, device=dev),
                size=(b,),
            )
            board_ly = randomization.uniform(
                low=torch.tensor(self.board_local_xy_center[1] - 0.02, device=dev),
                high=torch.tensor(self.board_local_xy_center[1] + 0.03, device=dev),
                size=(b,),
            )
            board_x, board_y = self._table_local_to_world_batch(board_lx, board_ly)
            board_pos = torch.zeros((b, 3), device=dev)
            board_pos[:, 0] = board_x
            board_pos[:, 1] = board_y
            board_pos[:, 2] = float(self.table_height) + self.board_half_size[2].to(dev)
            board_quat = self._board_world_quat_batch(b, dev)
            self.board.set_pose(Pose.create_from_pq(p=board_pos, q=board_quat))
            self.board_frame.set_pose(Pose.create_from_pq(p=board_pos, q=board_quat))

            min_y_gap = (
                torch.max(self.board_half_size[:2]).to(dev)
                + torch.max(self.eraser_half_size[:2]).to(dev)
                + 0.03
            )
            y_off_low = min_y_gap + 0.02
            y_off_high = min_y_gap + 0.06
            x_off_low = -0.03
            x_off_high = 0.03
            eraser_off_x = randomization.uniform(low=x_off_low, high=x_off_high, size=(b,))
            eraser_off_y = randomization.uniform(low=-y_off_high, high=-y_off_low, size=(b,))

            eraser_boundary = options.get("eraser_boundary", None) if options is not None else None
            if eraser_boundary is not None:
                bi = int(eraser_boundary) % 4
                x_candidates = torch.tensor([x_off_low, x_off_high], device=dev, dtype=torch.float32)
                y_candidates = torch.tensor([-y_off_high, -y_off_low], device=dev, dtype=torch.float32)
                x_idx = bi % 2
                y_idx = bi // 2
                eraser_off_x = torch.full((b,), x_candidates[x_idx], device=dev, dtype=torch.float32)
                eraser_off_y = torch.full((b,), y_candidates[y_idx], device=dev, dtype=torch.float32)

            eraser_lx = board_lx + eraser_off_x
            eraser_ly = board_ly + eraser_off_y
            ex, ey = self._table_local_to_world_batch(eraser_lx, eraser_ly)
            eraser_pos = torch.zeros((b, 3), device=dev)
            eraser_pos[:, 0] = ex
            eraser_pos[:, 1] = ey
            eraser_pos[:, 2] = float(self.table_height) + self.eraser_half_size[2].to(dev) + 0.001
            self.eraser.set_pose(
                Pose.create_from_pq(p=eraser_pos, q=self._eraser_world_quat_batch(b, dev))
            )
            zero_vel = torch.zeros((b, 3), device=dev, dtype=torch.float32)
            self.eraser.set_linear_velocity(zero_vel)
            self.eraser.set_angular_velocity(zero_vel)

            gx = torch.linspace(-0.10, 0.10, self.num_marks, device=dev)
            gy = torch.zeros(self.num_marks, device=dev)
            grid_xy = torch.stack([gx, gy], dim=-1)
            jitter = randomization.uniform(low=-0.014, high=0.014, size=(b, self.num_marks, 2))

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
            if (not hasattr(self, "last_contact_force_norm")) or (self.last_contact_force_norm.shape[0] != n):
                self.last_contact_force_norm = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_eraser_table_force")) or (self.last_eraser_table_force.shape[0] != n):
                self.last_eraser_table_force = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_tangential_speed")) or (self.last_tangential_speed.shape[0] != n):
                self.last_tangential_speed = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_eraser_flatness")) or (self.last_eraser_flatness.shape[0] != n):
                self.last_eraser_flatness = torch.ones((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_eraser_tilt_angle")) or (self.last_eraser_tilt_angle.shape[0] != n):
                self.last_eraser_tilt_angle = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_bottom_z_spread")) or (self.last_bottom_z_spread.shape[0] != n):
                self.last_bottom_z_spread = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_bottom_z_min")) or (self.last_bottom_z_min.shape[0] != n):
                self.last_bottom_z_min = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_bottom_z_max")) or (self.last_bottom_z_max.shape[0] != n):
                self.last_bottom_z_max = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_bottom_z_error")) or (self.last_bottom_z_error.shape[0] != n):
                self.last_bottom_z_error = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_flat_contact_ok")) or (self.last_flat_contact_ok.shape[0] != n):
                self.last_flat_contact_ok = torch.ones((n,), dtype=torch.bool, device=dev)
            if (not hasattr(self, "last_finger_board_clearance")) or (self.last_finger_board_clearance.shape[0] != n):
                self.last_finger_board_clearance = torch.zeros((n,), dtype=torch.float32, device=dev)
            if (not hasattr(self, "last_finger_table_clearance")) or (self.last_finger_table_clearance.shape[0] != n):
                self.last_finger_table_clearance = torch.zeros((n,), dtype=torch.float32, device=dev)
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

            self.mark_local_xy[env_idx] = grid_xy.unsqueeze(0).expand(b, -1, -1) + jitter
            self.mark_concentration[env_idx] = 1.0
            self.mark_erased[env_idx] = False
            self.mark_contact_hold[env_idx] = 0
            self._prev_erased_count[env_idx] = 0.0
            self._last_erasing_update_step[env_idx] = -1
            self.last_normal_force[env_idx] = 0.0
            self.last_contact_force_norm[env_idx] = 0.0
            self.last_eraser_table_force[env_idx] = 0.0
            self.last_tangential_speed[env_idx] = 0.0
            self.last_eraser_flatness[env_idx] = 1.0
            self.last_eraser_tilt_angle[env_idx] = 0.0
            self.last_bottom_z_spread[env_idx] = 0.0
            self.last_bottom_z_min[env_idx] = 0.0
            self.last_bottom_z_max[env_idx] = 0.0
            self.last_bottom_z_error[env_idx] = 0.0
            self.last_flat_contact_ok[env_idx] = True
            self.last_finger_board_clearance[env_idx] = 0.0
            self.last_finger_table_clearance[env_idx] = 0.0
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

            self._sync_mark_poses(env_idx)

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
        board_pos = self.board.pose.p
        eraser_lx, eraser_ly = self._world_xy_to_board_local_batch(
            eraser_pos[:, :2], board_pos[:, :2]
        )
        eraser_local_xy = torch.stack([eraser_lx, eraser_ly], dim=-1).unsqueeze(1)
        mark_xy = self.mark_local_xy
        mark_dist = torch.linalg.norm(eraser_local_xy - mark_xy, dim=-1)
        self.last_mark_dist = mark_dist
        self.last_delta_concentration = torch.zeros_like(self.mark_concentration)

        board_top = board_pos[:, 2] + self.board_half_size[2].to(self.device)
        eraser_bottom = eraser_pos[:, 2] - self.eraser_half_size[2].to(self.device)
        height_ok = torch.abs(eraser_bottom - board_top) < self.erase_height_thresh

        contact_force = self.scene.get_pairwise_contact_forces(self.eraser, self.board)
        board_normal = torch.tensor([0.0, 0.0, 1.0], device=self.device, dtype=torch.float32).unsqueeze(0).repeat(self.num_envs, 1)
        normal_force = torch.abs((contact_force * board_normal).sum(dim=1))
        contact_force_norm = torch.linalg.norm(contact_force, dim=1)
        eraser_table_force = torch.linalg.norm(
            self.scene.get_pairwise_contact_forces(self.eraser, self.table_top),
            dim=1,
        )

        eraser_vel = self.eraser.linear_velocity
        tangential_vel = eraser_vel - (eraser_vel * board_normal).sum(dim=1, keepdim=True) * board_normal
        tangential_speed = torch.linalg.norm(tangential_vel, dim=1)
        self.last_normal_force = normal_force
        self.last_contact_force_norm = contact_force_norm
        self.last_eraser_table_force = eraser_table_force
        self.last_tangential_speed = tangential_speed
        flat_metrics = self._get_eraser_flatness_metrics()
        self.last_eraser_flatness = flat_metrics["flatness"]
        self.last_eraser_tilt_angle = flat_metrics["tilt_angle"]
        self.last_bottom_z_min = flat_metrics["bottom_z_min"]
        self.last_bottom_z_max = flat_metrics["bottom_z_max"]
        self.last_bottom_z_spread = flat_metrics["bottom_z_spread"]
        self.last_bottom_z_error = flat_metrics["bottom_z_error"]
        self.last_flat_contact_ok = flat_metrics["flat_ok"]
        gripper_metrics = self._get_gripper_contact_metrics()
        self.last_finger_board_clearance = gripper_metrics["finger_board_clearance"]
        self.last_finger_table_clearance = gripper_metrics["finger_table_clearance"]
        self.last_finger_board_force = gripper_metrics["finger_board_force"]
        self.last_finger_table_force = gripper_metrics["finger_table_force"]
        self.last_finger_obstruction_force = gripper_metrics["finger_obstruction_force"]
        self.last_finger_obstructed = gripper_metrics["finger_obstructed"]
        self.last_finger_clearance_ok = gripper_metrics["finger_clearance_ok"]

        near_mark = mark_dist < self.erase_dist_thresh
        force_ok = (normal_force > self.force_min) & (normal_force < self.force_max)
        speed_ok = tangential_speed > self.tangential_speed_min
        erase_posture_ok = (
            (self.last_eraser_tilt_angle <= float(self.erase_tilt_gate_thresh))
            & (self.last_bottom_z_spread <= float(self.erase_z_spread_gate_thresh))
            & (self.last_bottom_z_error <= float(self.erase_z_error_gate_thresh))
        )
        erase_candidate = (
            near_mark
            & height_ok[:, None]
            & is_grasped[:, None]
            & force_ok[:, None]
            & speed_ok[:, None]
            & erase_posture_ok[:, None]
            & (~self.last_finger_obstructed)[:, None]
        )
        self.last_erase_candidate = erase_candidate
        self.mark_contact_hold = torch.where(
            erase_candidate,
            self.mark_contact_hold + 1,
            torch.zeros_like(self.mark_contact_hold),
        )
        stable_contact = self.mark_contact_hold >= self.hold_steps_required
        self.last_stable_contact = stable_contact
        active_mask = stable_contact & (~self.mark_erased)
        self.last_active_erase_mask = active_mask
        if active_mask.any():
            sigma2 = self.mark_sigma * self.mark_sigma
            dist_weight = torch.exp(-0.5 * (mark_dist * mark_dist) / sigma2)
            force_gain = torch.clamp((normal_force - self.force_min) / (self.force_ref - self.force_min + 1e-6), 0.0, 1.0)
            speed_gain = torch.clamp(tangential_speed / self.tangential_speed_ref, 0.0, 1.0)
            posture_gain = torch.clamp(
                (
                    float(self.erase_tilt_gate_thresh)
                    - self.last_eraser_tilt_angle
                )
                / (float(self.erase_tilt_gate_thresh) + 1e-6),
                0.0,
                1.0,
            )
            delta_c = (
                self.erase_rate
                * dist_weight
                * force_gain[:, None]
                * speed_gain[:, None]
                * posture_gain[:, None]
            )
            delta_c = torch.where(active_mask, delta_c, torch.zeros_like(delta_c))
            self.last_delta_concentration = delta_c
            self.mark_concentration = torch.clamp(self.mark_concentration - delta_c, 0.0, 1.0)
            self.mark_erased = self.mark_concentration <= self.erased_concentration_thresh
        self._sync_mark_poses()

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
        board_pos = self.board.pose.p
        active_wx, active_wy = self._board_local_to_world_xy_batch(
            board_pos[:, :2],
            active_local_xy[:, 0],
            active_local_xy[:, 1],
        )
        active_pos = board_pos.clone()
        active_pos[:, 0] = active_wx
        active_pos[:, 1] = active_wy
        active_pos[:, 2] = (
            board_pos[:, 2]
            + self.board_half_size[2].to(self.device)
            + self.eraser_half_size[2].to(self.device)
            + self.contact_target_margin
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
        board_top = self.board.pose.p[:, 2] + self.board_half_size[2].to(self.device)
        eraser_bottom = self.eraser.pose.p[:, 2] - self.eraser_half_size[2].to(self.device)
        lift_height = eraser_bottom - board_top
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
            mean_mark_concentration=self.mark_concentration.mean(dim=1),
            min_mark_concentration=self.mark_concentration.min(dim=1).values,
            max_mark_concentration=self.mark_concentration.max(dim=1).values,
            robot_static=robot_static,
            is_grasped=is_grasped,
            lift_height=lift_height,
            lift_ok=lift_ok,
            normal_force=self.last_normal_force,
            contact_force_norm=self.last_contact_force_norm,
            eraser_table_force=self.last_eraser_table_force,
            tangential_speed=self.last_tangential_speed,
            eraser_flatness=self.last_eraser_flatness,
            eraser_tilt_angle=self.last_eraser_tilt_angle,
            bottom_z_min=self.last_bottom_z_min,
            bottom_z_max=self.last_bottom_z_max,
            bottom_z_spread=self.last_bottom_z_spread,
            bottom_z_error=self.last_bottom_z_error,
            flat_contact_ok=self.last_flat_contact_ok,
            finger_board_clearance=self.last_finger_board_clearance,
            finger_table_clearance=self.last_finger_table_clearance,
            finger_board_force=self.last_finger_board_force,
            finger_table_force=self.last_finger_table_force,
            finger_obstruction_force=self.last_finger_obstruction_force,
            finger_obstructed=self.last_finger_obstructed,
            finger_clearance_ok=self.last_finger_clearance_ok,
        )
        return out


class _ResetBoardPose:
    def __init__(self, env, env_idx): self.env=env; self.env_idx=env_idx; self._pose=Pose.create_from_pq(p=env.mount.pose.p.clone(),q=env.mount.pose.q.clone())
    @property
    def pose(self): return self._pose
    def set_pose(self, pose):
        p=pose.p.clone();p[:,2]+=self.env.support_cfg.mount_height_m
        full_p=self._pose.p.clone();full_q=self._pose.q.clone()
        full_p[self.env_idx]=p;full_q[self.env_idx]=pose.q
        self._pose=Pose.create_from_pq(p=full_p,q=full_q)
        self.env.mount.set_pose(Pose.create_from_pq(p=p,q=pose.q))

ENV_ID = "PlanarErasing"


@register_env(ENV_ID, max_episode_steps=300, asset_download_ids=["ReplicaCAD"])
class PlanarErasingEnv(PlanarErasingBaseEnv):
    support_cfg=replace(PlanarErasingSupportConfig(),horizon=300,progress_force_floor_n=4.,progress_force_full_n=7.,desired_force_n=7.,overload_force_n=11.,overload_budget_ns=.45,impact_force_n=22.,impact_duration_s=.02,clean_distance_m=.022,support_sway_min_m=.003,support_sway_max_m=.006,support_sway_min_hz=.7,support_sway_max_hz=1.3)
    erase_rate=0.0
    cells_per_mark=5
    success_erase_ratio=support_cfg.clean_fraction
    lift_height_min=support_cfg.release_min_m
    lift_height_max=support_cfg.release_max_m
    post_erase_static_thresh=.35
    planning_tool_mount_enabled=True

    def _load_scene(self, options):
        ForceLabTableBaseEnv._load_scene(self,options)
        b=self.scene.create_articulation_builder()
        b.set_initial_pose(sapien.Pose([self.table_xy[0],self.table_xy[1],self.table_height+.031]))
        root=b.create_link_builder();root.set_name('mount_root')
        root.add_box_visual(sapien.Pose([0,0,-.018]),[.17,.12,.012],material=sapien.render.RenderMaterial(base_color=[.20,.22,.24,1]))
        plate=b.create_link_builder(root);plate.set_name('compliant_board')
        density=self.support_cfg.mount_mass_kg/float(np.prod(2*self.board_half_size.numpy()))
        plate.add_box_collision(half_size=self.board_half_size.tolist(),density=density)
        plate.add_box_visual(half_size=self.board_half_size.tolist(),material=sapien.render.RenderMaterial(base_color=[.96,.96,.96,1]))
        q=euler2quat(0,-np.pi/2,0).tolist()
        plate.set_joint_name('board_normal_slide')
        plate.set_joint_properties(type='prismatic',limits=[[-self.support_cfg.mount_travel_m,.004]],
                                  pose_in_parent=sapien.Pose(q=q),pose_in_child=sapien.Pose(q=q),friction=0.,damping=0.)
        self.mount=b.build('planar_erasing_mount',fix_root_link=True)
        self.mount_joint=self.mount.active_joints_map['board_normal_slide']
        self.board=self.mount.links_map['compliant_board']
        self.mount_joint.set_drive_properties(stiffness=3000.,damping=45.,force_limit=200.)
        self.eraser=actors.build_box(self.scene,half_sizes=self.eraser_half_size.tolist(),color=[.85,.70,.45,1],name='eraser',body_type='dynamic',initial_pose=sapien.Pose([self.table_xy[0],self.table_xy[1],self.table_height+.021]))
        fb=self.scene.create_actor_builder()
        mat=sapien.render.RenderMaterial(base_color=[.55,.57,.59,1])
        for sign in [-1,1]:
            fb.add_box_visual(sapien.Pose([0,sign*.123,.004]),[.173,.003,.003],material=mat)
            fb.add_box_visual(sapien.Pose([sign*.173,0,.004]),[.003,.12,.003],material=mat)
        fb.set_initial_pose(sapien.Pose([self.table_xy[0],self.table_xy[1],self.table_height+.031]))
        self.board_frame=fb.build_kinematic('board_frame')
        self._patch_visuals=[];self.marks=[]
        for j in range(4):
            row=[]
            for i in range(self.cells_per_mark):
                ab=self.scene.create_actor_builder()
                ab.add_box_visual(half_size=[.00235,.0025,.0003],material=sapien.render.RenderMaterial(base_color=[.045,.045,.045,1]))
                ab.set_initial_pose(sapien.Pose([self.table_xy[0],self.table_xy[1],self.table_height+.035]))
                row.append(ab.build_kinematic(f'mark_{j}_cell_{i}'))
            self._patch_visuals.append(row);self.marks.append(row[0])
        self.cell_concentration=torch.ones((self.num_envs,4,self.cells_per_mark),device=self.device)
        self.overload_dose=torch.zeros(self.num_envs,device=self.device)
        self.impact_duration=torch.zeros_like(self.overload_dose)
        self.damage=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        self.finish_hold=torch.zeros(self.num_envs,dtype=torch.int32,device=self.device)
        self._finish_last_step=torch.full_like(self.finish_hold,-1)
        self.mount_stiffness=torch.full((self.num_envs,),3000.,device=self.device)
        self.support_sway_amplitude=torch.zeros_like(self.mount_stiffness)
        self.support_sway_frequency=torch.ones_like(self.mount_stiffness)
        self.support_sway_phase=torch.zeros_like(self.mount_stiffness)
        self.support_loaded_time=torch.zeros_like(self.mount_stiffness)
        self.support_contact_seen=torch.zeros_like(self.damage)
        self._substep_forces=[]
        self._mount_local=Pose.create_from_pq(p=[0,0,.025],q=[0,1,0,0])
        self.tool_mount=self.scene.create_drive(self.agent.tcp,sapien.Pose([0,0,.025],[0,1,0,0]),self.eraser,sapien.Pose())
        for axis in ('x','y','z'):getattr(self.tool_mount,'set_limit_'+axis)(0.,0.)
        for drive in self.tool_mount._objs:
            drive.set_limit_twist(0.,0.);drive.set_drive_property_swing(1000.,10.,force_limit=100.,mode='force')
        original=self.agent.is_grasping
        def attached(obj,*args,**kwargs):
            return self._mount_integrity()[0] if obj is self.eraser else original(obj,*args,**kwargs)
        self.agent.is_grasping=attached

    def _mount_integrity(self):
        expected=self.agent.tcp.pose*self._mount_local
        error=torch.linalg.norm(expected.p-self.eraser.pose.p,dim=1)
        dot=(expected.q*self.eraser.pose.q).sum(1).abs().clamp(0,1)
        angle=2*torch.acos(dot)
        return (error<.004)&(angle<.15),error,angle

    def _initialize_episode(self,env_idx,options):
        self.cell_concentration[env_idx]=1;self.overload_dose[env_idx]=0;self.impact_duration[env_idx]=0;self.damage[env_idx]=False
        self.finish_hold[env_idx]=0;self._finish_last_step[env_idx]=-1
        self.mount.set_qpos(torch.zeros((len(env_idx),1),device=self.device));self.mount.set_qvel(torch.zeros((len(env_idx),1),device=self.device))
        link=self.board;self.board=_ResetBoardPose(self,env_idx)
        try: super()._initialize_episode(env_idx,options)
        finally: self.board=link
        k=torch.exp(torch.empty(len(env_idx),device=self.device).uniform_(np.log(self.support_cfg.stiffness_min_npm),np.log(self.support_cfg.stiffness_max_npm)))
        if 'mount_stiffness_npm' in options:
            k=torch.as_tensor(options['mount_stiffness_npm'],device=self.device,dtype=torch.float32).expand(len(env_idx))
            if not bool(((k>=self.support_cfg.stiffness_min_npm)&(k<=self.support_cfg.stiffness_max_npm)).all()): raise ValueError('stiffness out of configured range')
        self.mount_stiffness[env_idx]=k
        self.support_sway_amplitude[env_idx]=torch.empty(len(env_idx),device=self.device).uniform_(self.support_cfg.support_sway_min_m,self.support_cfg.support_sway_max_m)
        self.support_sway_frequency[env_idx]=torch.empty(len(env_idx),device=self.device).uniform_(self.support_cfg.support_sway_min_hz,self.support_cfg.support_sway_max_hz)
        self.support_sway_phase[env_idx]=torch.empty(len(env_idx),device=self.device).uniform_(0,2*np.pi)
        self.support_loaded_time[env_idx]=0;self.support_contact_seen[env_idx]=False
        if options.get("disable_support_sway",False):self.support_sway_amplitude[env_idx]=0
        for idx,kv in zip(env_idx.cpu().tolist(),k.cpu().tolist()):
            self.mount_joint._objs[idx].set_drive_properties(kv,2*self.support_cfg.damping_ratio*np.sqrt(kv*self.support_cfg.mount_mass_kg),200.)
        self.mount_joint.set_drive_target(self.support_cfg.mount_mass_kg*9.81/k)
        self._substep_forces=[]
        if hasattr(self,"_support_delta"):self._support_delta[env_idx]=0
        if self.gpu_sim_enabled:
            self.scene._gpu_apply_all();self.scene.px.gpu_update_articulation_kinematics();self.scene._gpu_fetch_all()
        self._sync_mark_poses(env_idx)
        q=torch.tensor([.06738154,.28052935,-.01245782,-2.40275526,-.03787427,2.69508958,.88916957,.018,.018],device=self.device).expand(len(env_idx),-1)
        self.agent.robot.set_qpos(q);self.agent.robot.set_qvel(torch.zeros_like(q))
        if self.gpu_sim_enabled:
            self.scene._gpu_apply_all();self.scene.px.gpu_update_articulation_kinematics();self.scene._gpu_fetch_all()
        self.agent.controller.reset()
        pose=self.agent.tcp.pose*self._mount_local
        self.eraser.set_pose(Pose.create_from_pq(p=pose.p[env_idx],q=pose.q[env_idx]))
        self.eraser.set_linear_velocity(torch.zeros((len(env_idx),3),device=self.device));self.eraser.set_angular_velocity(torch.zeros((len(env_idx),3),device=self.device))
        self.mark_local_xy[env_idx,:,1]*=.5
        for name in ['support_sway_amplitude','support_sway_frequency','support_sway_phase']:
            if name in options:getattr(self,name)[env_idx]=torch.as_tensor(options[name],device=self.device).expand(len(env_idx))
        self._sync_mark_poses(env_idx)

    def _sync_mark_poses(self,env_idx=None):
        if env_idx is None: env_idx=torch.arange(self.num_envs,device=self.device)
        pose=self.board.pose
        offsets=torch.linspace(-.010,.010,self.cells_per_mark,device=self.device)
        for j,row in enumerate(self._patch_visuals):
            for i,mark in enumerate(row):
                xy=self.mark_local_xy[env_idx,j].clone();xy[:,0]+=offsets[i]
                wx,wy=self._board_local_to_world_xy_batch(pose.p[env_idx,:2],xy[:,0],xy[:,1])
                p=pose.p[env_idx].clone();p[:,0]=wx;p[:,1]=wy;p[:,2]+=.0035
                hidden=self.cell_concentration[env_idx,j,i]<=self.support_cfg.cell_clean_concentration
                p[hidden,2]-=.02
                mark.set_pose(Pose.create_from_pq(p=p,q=pose.q[env_idx]))
        self.board_frame.set_pose(Pose.create_from_pq(p=pose.p[env_idx],q=pose.q[env_idx]))
        if self.gpu_sim_enabled and getattr(self.scene,"_gpu_sim_initialized",False):
            self.scene.px.gpu_apply_rigid_dynamic_data()

    def _before_control_step(self):
        super()._before_control_step()
        self._substep_forces=[]
        self._support_delta=torch.zeros_like(self.cell_concentration)

    def _before_simulation_step(self):
        super()._before_simulation_step()
        t=self.support_loaded_time
        ramp=torch.clamp(t/.4,0,1)
        sway=.5*self.support_sway_amplitude*ramp*(torch.sin(2*np.pi*self.support_sway_frequency*t+self.support_sway_phase)-torch.sin(self.support_sway_phase))
        self.mount_joint.set_drive_target(self.support_cfg.mount_mass_kg*9.81/self.mount_stiffness+sway)
        if self.gpu_sim_enabled:self.scene.px.gpu_apply_articulation_target_position()

    def _after_simulation_step(self):
        super()._after_simulation_step()
        if self.gpu_sim_enabled:self.scene._gpu_fetch_all()
        force=self.scene.get_pairwise_contact_forces(self.eraser,self.board)
        fn=force[:,2].abs();self._substep_forces.append(fn.clone())
        dt=1/self.support_cfg.sim_hz
        self.support_contact_seen |= fn>1
        self.support_loaded_time += self.support_contact_seen*dt
        self.overload_dose+=torch.clamp(fn-self.support_cfg.overload_force_n,min=0)*dt
        self.impact_duration=torch.where(fn>self.support_cfg.impact_force_n,self.impact_duration+dt,torch.zeros_like(fn))
        self.damage|=(self.overload_dose>self.support_cfg.overload_budget_ns)|(self.impact_duration>=self.support_cfg.impact_duration_s)
        offsets=torch.linspace(-.010,.010,self.cells_per_mark,device=self.device)
        local=self.mark_local_xy[:,:,None,:].expand(-1,-1,self.cells_per_mark,-1).clone();local[...,0]+=offsets
        angle=self._board_world_yaw();c,s=np.cos(angle),np.sin(angle)
        delta=torch.zeros((*local.shape[:-1],3),device=self.device)
        delta[...,0]=self.board.pose.p[:,None,None,0]+c*local[...,0]-s*local[...,1]-self.eraser.pose.p[:,None,None,0]
        delta[...,1]=self.board.pose.p[:,None,None,1]+s*local[...,0]+c*local[...,1]-self.eraser.pose.p[:,None,None,1]
        delta[...,2]=self.board.pose.p[:,None,None,2]+float(self.board_half_size[2])-self.eraser.pose.p[:,None,None,2]
        rot=quaternion_to_matrix(self.eraser.pose.q)
        ex=(delta*rot[:,None,None,:,0]).sum(-1);ey=(delta*rot[:,None,None,:,1]).sum(-1)
        coverage=torch.clamp((float(self.eraser_half_size[0])-ex.abs())/.003,0,1)*torch.clamp((float(self.eraser_half_size[1])-ey.abs())/.003,0,1)
        face_gap=(delta*rot[:,None,None,:,2]).sum(-1)+float(self.eraser_half_size[2])
        coverage=coverage*(face_gap.abs()<.004)
        tilt=torch.acos(rot[:,2,2].abs().clamp(0,1))
        speed=torch.linalg.norm(self.eraser.linear_velocity[:,:2],dim=-1)
        slip=torch.clamp(speed-self.support_cfg.slip_deadzone_mps,0,self.support_cfg.slip_cap_mps)*dt
        load=torch.clamp((fn-self.support_cfg.progress_force_floor_n)/(self.support_cfg.progress_force_full_n-self.support_cfg.progress_force_floor_n),0,1)
        grasp=self.agent.is_grasping(self.eraser,max_angle=35)
        valid=grasp & (tilt<self.support_cfg.max_erase_tilt_rad) & ~self.damage
        delta_c=coverage*(slip*load*valid/self.support_cfg.clean_distance_m)[:,None,None]
        self.cell_concentration=torch.clamp(self.cell_concentration-delta_c,0,1)
        self._support_delta+=delta_c

    def _update_erasing_state(self,is_grasped):
        super()._update_erasing_state(is_grasped)
        self.mark_concentration=self.cell_concentration.mean(-1)
        self.mark_erased=(self.cell_concentration<=self.support_cfg.cell_clean_concentration).float().mean(-1)>=self.support_cfg.clean_fraction
        if self._substep_forces:self.last_normal_force=torch.stack(self._substep_forces).mean(0)
        if hasattr(self,'_support_delta'):self.last_delta_concentration=self._support_delta.mean(-1)
        self._sync_mark_poses()

    def _get_erased_ratio(self):
        cleaned=(self.cell_concentration<=self.support_cfg.cell_clean_concentration).float()
        return cleaned.mean((1,2)),self.mark_erased.float().sum(1)

    def _step_action(self,action):
        if action is not None:
            if isinstance(action,dict) and 'action' in action:
                action=dict(action)
                arr=torch.as_tensor(action['action'],device=self.device,dtype=torch.float32).clone()
                arr[...,:3]*=.1;arr[...,3:6]*=.1
                action['action']=arr
            else:
                action=torch.as_tensor(action,device=self.device,dtype=torch.float32).clone()
                action[...,:3]*=.1;action[...,3:6]*=.1
        return super()._step_action(action)

    def evaluate(self):
        info=super().evaluate()
        step=self._elapsed_steps.to(torch.int32)
        new=step!=self._finish_last_step
        ready=info['erase_done'] & info['is_grasped'] & info['lift_ok'] & info['robot_static'] & ~self.damage
        self.finish_hold=torch.where(new,torch.where(ready,self.finish_hold+1,torch.zeros_like(self.finish_hold)),self.finish_hold)
        self._finish_last_step=step.clone()
        attached,error,angle=self._mount_integrity()
        info.update(success=(self.finish_hold>=self.support_cfg.terminal_hold_steps)&~self.damage,fail=self.damage.clone(),
                    damaged=self.damage.clone(),overload_dose_ns=self.overload_dose.clone(),
                    clean_cell_fraction=(self.cell_concentration<=self.support_cfg.cell_clean_concentration).float().mean((1,2)),
                    finish_hold=self.finish_hold.clone(),
                    tool_attached=attached,mount_translation_error=error,mount_rotation_error=angle)
        return info

    def _get_obs_extra(self,info):
        return {'tcp_pose':self.agent.tcp.pose.raw_pose}

    def compute_dense_reward(self,obs,action,info):
        return info['clean_cell_fraction']-info['damaged'].float()+info['success'].float()

    def compute_normalized_dense_reward(self,obs,action,info):
        return self.compute_dense_reward(obs,action,info)/2
