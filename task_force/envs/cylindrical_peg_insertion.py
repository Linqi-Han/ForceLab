# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Portions adapted from ManiSkill (https://github.com/haosulab/ManiSkill), Apache-2.0 License.

from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import sapien
import torch

import mani_skill.envs.utils.randomization as randomization
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.geometry import rotation_conversions
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import GPUMemoryConfig, SimConfig

from .base_env import ForceLabTableBaseEnv


def socket_mesh(
    inner_radius: float = 0.0154,
    outer_radius: float = 0.04,
    height: float = 0.03,
    chamfer_width: float = 0.0008,
    chamfer_depth: float = 0.001,
    segments: int = 256,
):
    if not (0 < inner_radius < inner_radius + chamfer_width < outer_radius):
        raise ValueError("require 0 < inner radius < mouth radius < outer radius")
    if not (0 < chamfer_depth < height) or segments < 64:
        raise ValueError("require 0 < chamfer depth < height and segments >= 64")
    contour = (
        (outer_radius, -height / 2),
        (outer_radius, height / 2),
        (inner_radius + chamfer_width, height / 2),
        (inner_radius, height / 2 - chamfer_depth),
        (inner_radius, -height / 2),
    )
    vertices = [
        (
            radius * math.cos(2 * math.pi * i / segments),
            radius * math.sin(2 * math.pi * i / segments),
            z,
        )
        for radius, z in contour
        for i in range(segments)
    ]
    faces = []
    for ring in range(len(contour)):
        nxt = (ring + 1) % len(contour)
        for i in range(segments):
            j = (i + 1) % segments
            a, b = ring * segments + i, ring * segments + j
            c, d = nxt * segments + j, nxt * segments + i
            faces.extend(((a, b, c), (a, c, d)))
    return vertices, faces


def write_socket_obj(path: str | Path, **kwargs) -> Path:
    path = Path(path)
    vertices, faces = socket_mesh(**kwargs)
    lines = ["v {:.10f} {:.10f} {:.10f}".format(*v) for v in vertices]
    lines.extend("f {} {} {}".format(*(i + 1 for i in f)) for f in faces)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def _extrude_x(polygon, half_length):
    n = len(polygon)
    vertices = [(x, y, z) for x in (-half_length, half_length) for y, z in polygon]
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.extend(((i, j, n + j), (i, n + j, n + i)))
    for i in range(1, n - 1):
        faces.extend(((0, i + 1, i), (n, n + i, n + i + 1)))
    return vertices, faces


def peg_mesh(radius: float = 0.015, half_length: float = 0.04, segments: int = 120):
    if radius <= 0 or half_length <= 0 or not (64 <= segments <= 126):
        raise ValueError("require positive dimensions and 64 <= segments <= 126")
    polygon = [
        (radius * math.cos(2 * math.pi * i / segments), radius * math.sin(2 * math.pi * i / segments))
        for i in range(segments)
    ]
    return _extrude_x(polygon, half_length)


def peg_collision_meshes(radius: float = 0.015, half_length: float = 0.04, segments: int = 120, parts: int = 8):
    if parts < 3 or segments % parts or segments // parts > 30:
        raise ValueError("require >=3 equal sectors with at most 30 arc edges")
    peg_mesh(radius, half_length, segments)
    count = segments // parts
    result = []
    for part in range(parts):
        polygon = [(0.0, 0.0)] + [
            (radius * math.cos(2 * math.pi * i / segments), radius * math.sin(2 * math.pi * i / segments))
            for i in range(part * count, (part + 1) * count + 1)
        ]
        result.append(_extrude_x(polygon, half_length))
    return result


def write_mesh_obj(path: str | Path, mesh) -> Path:
    vertices, faces = mesh
    path = Path(path)
    lines = ["v {:.10f} {:.10f} {:.10f}".format(*v) for v in vertices]
    lines.extend("f {} {} {}".format(*(i + 1 for i in f)) for f in faces)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


ENV_ID = "CylindricalPegInsertion"


@register_env(ENV_ID, max_episode_steps=240, asset_download_ids=["ReplicaCAD"])
class CylindricalPegInsertionEnv(ForceLabTableBaseEnv):

    PHYSICS_PROFILES = ("planning",)
    peg_color_hex = "#00D8FF"
    peg_radius = 0.015
    peg_height = 0.08
    receptacle_inner_radius = 0.0155
    receptacle_outer_radius = 0.04
    receptacle_height = 0.050
    clearance = 0.0005
    goal_thresh = 0.0012
    orientation_thresh = np.deg2rad(3)
    insertion_depth = 0.037
    nominal_socket_local_xy = (0.0, 0.125)
    gate_depths_m = (0.012, 0.022, 0.032)
    gate_hole_radius_m = 0.0155
    gate_thickness_m = 0.0015
    head_thickness_m = 0.0025

    @property
    def _default_sim_config(self):
        config = SimConfig(
            spacing=50,
            gpu_memory_config=GPUMemoryConfig(
                found_lost_pairs_capacity=2**25,
                max_rigid_patch_count=2**21,
                max_rigid_contact_count=2**23,
                collision_stack_size=2**26,
            ),
        )
        config.sim_freq = 200
        config.control_freq = 20
        config.scene_config.contact_offset = 0.0001
        config.scene_config.rest_offset = 0.0
        config.scene_config.solver_position_iterations = 64
        config.scene_config.solver_velocity_iterations = 8
        config.scene_config.enable_ccd = True
        return config

    def __init__(
        self,
        *args,
        start_mode: str = "pregrasped",
        radial_clearance_m: float = 0.0005,
        chamfer_width_m: float = 0.0008,
        chamfer_depth_m: float = 0.001,
        fixture_offset_min_m: float = 0.0,
        fixture_offset_max_m: float = 0.0,
        easy_fraction: float = 0.0,
        initial_gap_m: float = 0.004,
        ee_position_action_scale_m: float = 0.005,
        ee_rotation_action_scale_rad: float = 0.02,
        robust_hold_steps_required: int = 5,
        success_linear_speed_mps: float = 0.01,
        success_angular_speed_radps: float = 0.50,
        success_xy_numerical_tolerance_m: float = 0.00001,
        gate_offset_min_m: float = 0.0016,
        gate_offset_max_m: float = 0.0024,
        initial_inserted_depth_m: float = 0.006,
        gate_tilt_rad: float = 0.0,
        gate_layout: str = "lateral",
        gate_angle_max_deg: float = 20.0,
        encoder_position_resolution_rad: float = 0.0001,
        encoder_velocity_resolution_radps: float = 0.002,
        encoder_zero_error_rad: float = 0.0001,
        **kwargs,
    ):
        del radial_clearance_m, fixture_offset_min_m, fixture_offset_max_m, easy_fraction
        self.gate_angle_max_deg = float(gate_angle_max_deg)
        if not 0 <= self.gate_angle_max_deg <= 30:
            raise ValueError("angle outside 0..30 degrees")
        self.encoder_position_resolution_rad = float(encoder_position_resolution_rad)
        self.encoder_velocity_resolution_radps = float(encoder_velocity_resolution_radps)
        self.encoder_zero_error_rad = float(encoder_zero_error_rad)
        self.gate_layout = gate_layout
        self.gate_tilt_rad = float(gate_tilt_rad)
        self.gate_offset_min_m = float(gate_offset_min_m)
        self.gate_offset_max_m = float(gate_offset_max_m)
        self.initial_inserted_depth_m = float(initial_inserted_depth_m)
        if not 0 < self.gate_offset_min_m <= self.gate_offset_max_m <= 0.003:
            raise ValueError("gate offsets must be in (0,3] mm")
        if start_mode not in ("pregrasped", "tabletop"):
            raise ValueError("start_mode must be 'pregrasped' or 'tabletop'")
        if initial_gap_m < 0.002:
            raise ValueError("require initial gap >= 2 mm")
        if robust_hold_steps_required < 1:
            raise ValueError("robust_hold_steps_required must be >= 1")
        if not (0 <= success_xy_numerical_tolerance_m <= 0.00002):
            raise ValueError("success XY numerical tolerance must be in [0,20] micrometres")
        if not (0 < ee_position_action_scale_m <= 0.02 and 0 < ee_rotation_action_scale_rad <= 0.1):
            raise ValueError("precision action scales must be in (0,20mm] and (0,0.1rad]")
        profile = str(kwargs.pop("physics_profile", "planning")).strip().lower().replace("-", "_")
        if profile not in self.PHYSICS_PROFILES:
            raise ValueError(
                f"unknown CylindricalPegInsertion physics_profile={profile!r}; expected one of {self.PHYSICS_PROFILES}"
            )
        self.physics_profile = profile
        self.start_mode = start_mode
        self.clearance = 0.0005
        self.success_xy_numerical_tolerance_m = float(success_xy_numerical_tolerance_m)
        self.goal_thresh = 0.0012
        self.receptacle_inner_radius = self.peg_radius + self.clearance
        self.chamfer_width_m, self.chamfer_depth_m = float(chamfer_width_m), float(chamfer_depth_m)
        self.fixture_offset_min_m, self.fixture_offset_max_m = 0.0, 0.0
        self.easy_fraction, self.initial_gap_m = 0.0, float(initial_gap_m)
        self.ee_position_action_scale_m = float(ee_position_action_scale_m)
        self.ee_rotation_action_scale_rad = float(ee_rotation_action_scale_rad)
        self.robust_hold_steps_required = int(robust_hold_steps_required)
        self.success_linear_speed_mps = float(success_linear_speed_mps)
        self.success_angular_speed_radps = float(success_angular_speed_radps)
        robot_init_qpos_noise = float(
            kwargs.pop("robot_init_qpos_noise", 0.0 if start_mode == "pregrasped" else 0.02)
        )
        self.robot_init_qpos_noise_episode = robot_init_qpos_noise
        super().__init__(*args, robot_init_qpos_noise=robot_init_qpos_noise, **kwargs)

    @property
    def _default_sensor_configs(self):
        tx, ty = self._offset_world(0.0, 0.125)
        target = [tx, ty, self.table_height + 0.02]
        eye = [
            target[0] + (0.95 - target[0]) * 0.85,
            target[1] + (-0.58 - target[1]) * 0.85,
            target[2] + (1.06 - target[2]) * 0.85,
        ]
        pose = sapien_utils.look_at(eye=eye, target=target)
        return [CameraConfig("base_camera", pose, 224, 224, 0.9, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        tx, ty = self._offset_world(0.0, 0.125)
        target = [tx, ty, self.table_height + 0.02]
        eye = [
            target[0] + (0.95 - target[0]) * 0.85,
            target[1] + (-0.58 - target[1]) * 0.85,
            target[2] + (1.06 - target[2]) * 0.85,
        ]
        pose = sapien_utils.look_at(eye=eye, target=target)
        return CameraConfig("render_camera", pose, 1024, 768, 0.9, 0.01, 100)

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

    def _load_agent(self, options):
        super()._load_agent(options)
        for combined in self.agent.controllers.values():
            arm = getattr(combined, "controllers", {}).get("arm")
            if arm is None or not hasattr(arm.config, "pos_lower"):
                continue
            if not arm.config.use_delta:
                continue
            arm.config = deepcopy(arm.config)
            arm.config.pos_lower = -self.ee_position_action_scale_m
            arm.config.pos_upper = self.ee_position_action_scale_m
            if hasattr(arm.config, "rot_lower"):
                arm.config.rot_lower = -self.ee_rotation_action_scale_rad
                arm.config.rot_upper = self.ee_rotation_action_scale_rad
            arm._initialize_action_space()
            if arm._normalize_action:
                arm._clip_and_scale_action_space()

    def _load_scene(self, options):
        super()._load_scene(options)
        self._peg_mesh_dir = tempfile.TemporaryDirectory(prefix="peg_retaining_rings_")
        directory = Path(self._peg_mesh_dir.name)
        metal = sapien.render.RenderMaterial(base_color=[0.50, 0.53, 0.56, 1.0], roughness=0.65, metallic=0.35)
        orange = sapien.render.RenderMaterial(base_color=[0.925, 0.45, 0.34, 1.0], roughness=0.5)
        sliding = sapien.physx.PhysxMaterial(0.08, 0.06, 0.0)
        pin = self.scene.create_actor_builder()
        for part, (lo, hi, radius) in enumerate([(-0.04, 0.0, 0.015), (0.0, 0.0375, 0.010), (0.0375, 0.04, 0.015)]):
            scale = [(hi - lo) / 0.2, radius, radius]
            pose = sapien.Pose([(lo + hi) / 2, 0, 0])
            for j, mesh in enumerate(peg_collision_meshes(radius=1.0, half_length=0.1, segments=120, parts=8)):
                path = write_mesh_obj(directory / f"pin_{part}_{j}.obj", mesh)
                pin.add_convex_collision_from_file(
                    str(path), scale=scale, pose=pose, material=sliding if part > 0 else None
                )
            visual = write_mesh_obj(directory / f"pin_{part}_visual.obj", peg_mesh(radius=1.0, half_length=0.1, segments=120))
            pin.add_visual_from_file(str(visual), scale=scale, pose=pose, material=orange)
        pin.set_initial_pose(sapien.Pose([0, 0, 1.0], [2**-0.5, 0, 2**-0.5, 0]))
        self.peg = pin.build("peg")

        def add_ring(builder, name, inner, height, z=0.0, chamfer=0.0001, outer=0.040):
            path = write_socket_obj(
                directory / f"{name}.obj",
                inner_radius=inner,
                outer_radius=outer,
                height=height,
                chamfer_width=chamfer,
                chamfer_depth=min(0.00015, height / 3),
            )
            pose = sapien.Pose([0, 0, z])
            builder.add_nonconvex_collision_from_file(str(path), pose=pose, material=sliding)
            builder.add_visual_from_file(str(path), pose=pose, material=metal)

        housing = self.scene.create_actor_builder()
        add_ring(housing, "housing", 0.022, self.receptacle_height)
        add_ring(housing, "entry_sleeve", 0.0156, 0.004, self.receptacle_height / 2 - 0.002)
        housing.set_initial_pose(sapien.Pose([0, 0, 1.0]))
        self.receptacle = housing.build_kinematic("receptacle")
        self.internal_gates = []
        for i in range(3):
            ring = self.scene.create_actor_builder()
            add_ring(ring, f"gate_{i}", self.gate_hole_radius_m, self.gate_thickness_m, outer=0.024)
            ring.set_initial_pose(sapien.Pose([0, 0, 1.0]))
            self.internal_gates.append(ring.build_kinematic(f"internal_gate_{i}"))

    def _sync_kinematics(self):
        if self.gpu_sim_enabled:
            self.scene._gpu_apply_all()
            self.scene.px.gpu_update_articulation_kinematics()
            self.scene._gpu_fetch_all()

    def _initialize_pregrasped(self, env_idx):
        self._sync_kinematics()
        b = len(env_idx)
        arm = self.agent.controller.controllers.get("arm")
        if not hasattr(arm, "kinematics"):
            from mani_skill.agents.controllers.utils.kinematics import Kinematics

            kinematics = Kinematics(
                self.agent.urdf_path,
                self.agent.ee_link_name,
                self.agent.robot,
                torch.arange(7, device=self.device),
            )
        else:
            kinematics = arm.kinematics
        qpos = self.agent.robot.get_qpos()[env_idx].clone()
        desired_p = self.nominal_socket_position_world[env_idx].clone()
        desired_p[:, 2] = (
            self.table_height
            + self.receptacle_height
            - self.initial_inserted_depth_m
            + self.peg_height
            - 0.026
        )
        desired_q = self.agent.tcp.pose.q[env_idx].clone()
        root = self.agent.robot.pose
        target = Pose.create_from_pq(root.p[env_idx], root.q[env_idx]).inv() * Pose.create_from_pq(
            desired_p, desired_q
        )
        for _ in range(45 if self.gpu_sim_enabled else 1):
            qarm = kinematics.compute_ik(target, q0=qpos)
            if qarm is None:
                raise RuntimeError("Pregrasped reset IK failed")
            qpos[:, :7] = qarm
        qpos[:, -2:] = 0.015
        self.agent.reset(qpos)
        self._sync_kinematics()
        actual_tcp = self.agent.tcp.pose.p[env_idx]
        if bool((torch.linalg.norm(actual_tcp - desired_p, dim=1) > 0.0002).any()):
            raise RuntimeError("Pregrasped reset IK error exceeds 0.2 mm")
        peg_p = actual_tcp.clone()
        peg_p[:, 2] -= self.peg_height / 2 - 0.026
        peg_q = torch.tensor([2**-0.5, 0, 2**-0.5, 0], device=self.device).expand(b, -1)
        self.peg.set_pose(Pose.create_from_pq(peg_p, peg_q))
        self.peg.set_linear_velocity(torch.zeros((b, 3), device=self.device))
        self.peg.set_angular_velocity(torch.zeros((b, 3), device=self.device))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        options = dict(options or {})
        if "gate_offsets_xy_m" not in options:
            samples = []
            for idx in env_idx.cpu().tolist():
                rng = self._batched_episode_rng[int(idx)]
                radius = np.sqrt(rng.uniform(self.gate_offset_min_m**2, self.gate_offset_max_m**2, 3))
                angle = rng.uniform(-np.deg2rad(self.gate_angle_max_deg), np.deg2rad(self.gate_angle_max_deg), 3)
                sign = rng.choice([-1.0, 1.0], 3)
                samples.append(np.stack([radius * np.sin(angle), sign * radius * np.cos(angle)], axis=-1))
            options["gate_offsets_xy_m"] = np.asarray(samples)
        options["socket_offset_xy_m"] = [0.0, 0.0]

        super()._initialize_episode(env_idx, options)
        with torch.device(self.device):
            b = len(env_idx)
            dev = self.device
            peg_lxy = randomization.uniform(
                low=torch.tensor([-0.1, -0.1], device=dev),
                high=torch.tensor([0.1, 0.1], device=dev),
                size=(b, 2),
            )
            rec_lxy = randomization.uniform(
                low=torch.tensor([-0.05, 0.05], device=dev),
                high=torch.tensor([0.05, 0.2], device=dev),
                size=(b, 2),
            )
            min_safe_dist = self.receptacle_outer_radius + self.peg_radius + 0.01
            for _ in range(10):
                dist = torch.linalg.norm(peg_lxy - rec_lxy, dim=1)
                too_close = dist < min_safe_dist
                if not too_close.any():
                    break
                rec_lxy[too_close] = randomization.uniform(
                    low=torch.tensor([-0.05, 0.05], device=dev),
                    high=torch.tensor([0.05, 0.2], device=dev),
                    size=(too_close.sum(), 2),
                )

            peg_x, peg_y = self._table_local_to_world_batch(peg_lxy[:, 0], peg_lxy[:, 1])
            peg_pos = torch.zeros((b, 3), device=dev)
            peg_pos[:, 0] = peg_x
            peg_pos[:, 1] = peg_y
            peg_pos[:, 2] = self.table_height + self.peg_height / 2
            peg_quat = (
                torch.tensor([0.7071068, 0.0, 0.7071068, 0.0], device=dev, dtype=torch.float32)
                .unsqueeze(0)
                .repeat(b, 1)
            )
            self.peg.set_pose(Pose.create_from_pq(peg_pos, peg_quat))

            rec_x, rec_y = self._table_local_to_world_batch(rec_lxy[:, 0], rec_lxy[:, 1])
            rec_pos = torch.zeros((b, 3), device=dev)
            rec_pos[:, 0] = rec_x
            rec_pos[:, 1] = rec_y
            rec_pos[:, 2] = self.table_height + self.receptacle_height / 2
            rec_quat = randomization.random_quaternions(
                b, dev, lock_x=True, lock_y=True, bounds=(0, 2 * np.pi)
            )
            self.receptacle.set_pose(Pose.create_from_pq(rec_pos, rec_quat))

        b, n = len(env_idx), self.num_envs
        if not hasattr(self, "socket_offset_xy_m") or self.socket_offset_xy_m.shape[0] != n:
            self.socket_offset_xy_m = torch.zeros((n, 2), device=self.device)
            self.nominal_socket_position_world = torch.zeros((n, 3), device=self.device)
            self._hold_steps = torch.zeros(n, dtype=torch.int32, device=self.device)
            self._success_once_latched = torch.zeros(n, dtype=torch.bool, device=self.device)
            self._last_hold_step = torch.full((n,), -1, dtype=torch.int32, device=self.device)
            self._previous_peg_pose = torch.zeros((n, 7), device=self.device)
            self._control_delta_linear_speed = torch.zeros(n, device=self.device)
            self._control_delta_angular_speed = torch.zeros(n, device=self.device)
        samples = []
        for idx in env_idx.cpu().tolist():
            rng = self._batched_episode_rng[int(idx)]
            easy = rng.uniform() < self.easy_fraction
            rlo, rhi = (0.0, 0.00025) if easy else (self.fixture_offset_min_m, self.fixture_offset_max_m)
            radius = np.sqrt(rng.uniform(rlo**2, rhi**2))
            angle = rng.uniform(-np.pi, np.pi)
            samples.append([radius * np.cos(angle), radius * np.sin(angle)])
        requested = options.get("socket_offset_xy_m", samples)
        offsets = torch.as_tensor(requested, dtype=torch.float32, device=self.device).reshape(-1, 2)
        if offsets.shape[0] == 1:
            offsets = offsets.expand(b, -1)
        if offsets.shape != (b, 2) or not bool(torch.isfinite(offsets).all()):
            raise ValueError("socket_offset_xy_m must be finite XY or [reset_envs,2]")
        if bool((torch.linalg.norm(offsets, dim=1) > 0.005).any()):
            raise ValueError("socket_offset_xy_m norm must be <= 5 mm")
        self.socket_offset_xy_m[env_idx] = offsets
        px, py = self._offset_world(*self.nominal_socket_local_xy)
        nominal = (
            torch.tensor([px, py, self.table_height + self.receptacle_height / 2], device=self.device)
            .expand(b, -1)
            .clone()
        )
        self.nominal_socket_position_world[env_idx] = nominal
        rec_p = nominal.clone()
        rec_p[:, :2] += offsets
        self.receptacle.set_pose(Pose.create_from_pq(rec_p, [1, 0, 0, 0]))
        if self.start_mode == "pregrasped":
            self._initialize_pregrasped(env_idx)
        self._hold_steps[env_idx] = 0
        self._success_once_latched[env_idx] = False
        self._last_hold_step[env_idx] = -1
        self._previous_peg_pose[env_idx] = self.peg.pose.raw_pose[env_idx].clone()
        self._control_delta_linear_speed[env_idx] = 0
        self._control_delta_angular_speed[env_idx] = 0

        if not hasattr(self, "gate_offsets_xy_m"):
            self.gate_offsets_xy_m = torch.zeros((self.num_envs, 3, 2), device=self.device)
        gate_samples = []
        for idx in env_idx.cpu().tolist():
            rng = self._batched_episode_rng[int(idx)]
            angle = rng.uniform(-np.pi, np.pi, 3)
            radius = np.sqrt(rng.uniform(self.gate_offset_min_m**2, self.gate_offset_max_m**2, 3))
            if self.gate_layout == "lateral":
                gate_samples.append(np.stack([rng.uniform(-0.0001, 0.0001, 3), radius * rng.choice([-1.0, 1.0], 3)], axis=-1))
            else:
                gate_samples.append(np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=-1))
        requested_gates = options.get("gate_offsets_xy_m", np.asarray(gate_samples))
        gate_offsets = torch.as_tensor(requested_gates, dtype=torch.float32, device=self.device).reshape(-1, 3, 2)
        if gate_offsets.shape[0] == 1:
            gate_offsets = gate_offsets.expand(len(env_idx), -1, -1)
        if gate_offsets.shape != (len(env_idx), 3, 2) or not bool(torch.isfinite(gate_offsets).all()):
            raise ValueError("gate offsets must be finite [3,2] or [N,3,2]")
        if bool((torch.linalg.norm(gate_offsets, dim=-1) > 0.00301).any()):
            raise ValueError("gate offset exceeds physical neck clearance")
        self.gate_offsets_xy_m[env_idx] = gate_offsets
        for i, gate in enumerate(self.internal_gates):
            p = self.receptacle.pose.p[env_idx].clone()
            p[:, :2] += gate_offsets[:, i]
            p[:, 2] += self.receptacle_height / 2 - self.gate_depths_m[i] - self.gate_thickness_m / 2
            direction = gate_offsets[:, i] / torch.linalg.norm(gate_offsets[:, i], dim=1, keepdim=True).clamp_min(1e-8)
            q = torch.zeros((len(env_idx), 4), device=self.device)
            q[:, 0] = np.cos(self.gate_tilt_rad / 2)
            q[:, 1] = -direction[:, 1] * np.sin(self.gate_tilt_rad / 2)
            q[:, 2] = direction[:, 0] * np.sin(self.gate_tilt_rad / 2)
            gate.set_pose(Pose.create_from_pq(p, q))
        if not hasattr(self, "_encoder_zero_bias"):
            self._encoder_zero_bias = torch.zeros((self.num_envs, 9), device=self.device)
        bias = []
        for idx in env_idx.cpu().tolist():
            rng = self._batched_episode_rng[int(idx)]
            bias.append(
                np.r_[
                    rng.uniform(-self.encoder_zero_error_rad, self.encoder_zero_error_rad, 7),
                    rng.uniform(-0.000005, 0.000005, 2),
                ]
            )
        self._encoder_zero_bias[env_idx] = torch.as_tensor(np.asarray(bias), dtype=torch.float32, device=self.device)

    def _peg_endpoints_world(self):
        b = self.num_envs
        offsets = torch.zeros((b, 2, 3), device=self.device)
        offsets[:, 0, 0] = -self.peg_height / 2
        offsets[:, 1, 0] = +self.peg_height / 2
        peg_rot_mat = rotation_conversions.quaternion_to_matrix(self.peg.pose.q)
        rotated_offsets = (peg_rot_mat.unsqueeze(1) @ offsets.unsqueeze(-1)).squeeze(-1)
        return rotated_offsets + self.peg.pose.p.unsqueeze(1)

    @property
    def peg_bottom_pos(self):
        endpoints = self._peg_endpoints_world()
        bottom_idx = torch.argmin(endpoints[:, :, 2], dim=1)
        batch_idx = torch.arange(self.num_envs, device=self.device)
        return endpoints[batch_idx, bottom_idx]

    @property
    def peg_top_pos(self):
        endpoints = self._peg_endpoints_world()
        top_idx = torch.argmax(endpoints[:, :, 2], dim=1)
        batch_idx = torch.arange(self.num_envs, device=self.device)
        return endpoints[batch_idx, top_idx]

    def has_peg_inserted(self):
        peg_bottom_wrt_receptacle = (
            self.receptacle.pose.inv() * Pose.create_from_pq(p=self.peg_bottom_pos)
        ).p
        hole_top_z_local = self.receptacle_height / 2.0
        xy_dist = torch.linalg.norm(peg_bottom_wrt_receptacle[:, :2], axis=1)
        xy_in_hole = xy_dist < self.clearance
        insertion_depth = hole_top_z_local - peg_bottom_wrt_receptacle[:, 2]
        z_inserted = insertion_depth >= self.insertion_depth

        peg_axis_world = self.peg_top_pos - self.peg_bottom_pos
        peg_axis_world = peg_axis_world / (torch.linalg.norm(peg_axis_world, dim=1, keepdim=True) + 1e-8)
        receptacle_rot_mat = rotation_conversions.quaternion_to_matrix(self.receptacle.pose.q)
        peg_axis_wrt_receptacle = (receptacle_rot_mat.transpose(-2, -1) @ peg_axis_world.unsqueeze(-1)).squeeze(-1)
        goal_z = torch.tensor([0.0, 0.0, 1.0], device=self.device, dtype=torch.float32)
        cos_angle = (peg_axis_wrt_receptacle @ goal_z).clamp(-1.0, 1.0).abs()
        orientation_aligned = cos_angle > np.cos(self.orientation_thresh)
        return xy_in_hole & z_inserted & orientation_aligned, peg_bottom_wrt_receptacle

    def _peg_insertion_geometry(self) -> dict[str, torch.Tensor]:
        peg_bottom_local = (
            self.receptacle.pose.inv() * Pose.create_from_pq(p=self.peg_bottom_pos)
        ).p
        hole_top_z = float(self.receptacle_height) / 2.0
        depth = hole_top_z - peg_bottom_local[:, 2]
        xy_dist = torch.linalg.norm(peg_bottom_local[:, :2], dim=1)
        peg_axis = self.peg_top_pos - self.peg_bottom_pos
        peg_axis = peg_axis / torch.linalg.norm(peg_axis, dim=1, keepdim=True).clamp(min=1e-8)
        receptacle_rot = rotation_conversions.quaternion_to_matrix(self.receptacle.pose.q)
        socket_axis = receptacle_rot[:, :, 2]
        cos_align = (peg_axis * socket_axis).sum(dim=1).abs().clamp(-1.0, 1.0)
        return {
            "peg_bottom_in_receptacle": peg_bottom_local,
            "insertion_depth": depth,
            "xy_distance": xy_dist,
            "cos_align": cos_align,
            "socket_axis_world": socket_axis,
        }

    def _get_obs_agent(self):
        obs = dict(super()._get_obs_agent())
        if not hasattr(self, "_encoder_zero_bias"):
            return obs
        qstep = torch.tensor([self.encoder_position_resolution_rad] * 7 + [0.00001] * 2, device=self.device)
        vstep = torch.tensor([self.encoder_velocity_resolution_radps] * 7 + [0.0002] * 2, device=self.device)
        obs["qpos"] = torch.round((obs["qpos"] + self._encoder_zero_bias) / qstep) * qstep
        obs["qvel"] = torch.round(obs["qvel"] / vstep) * vstep
        return obs

    def _get_obs_extra(self, info: dict):
        return dict(tcp_pose=self.agent.tcp.pose.raw_pose)

    def evaluate(self):
        geom = self._peg_insertion_geometry()
        instantaneous_linear = torch.linalg.norm(self.peg.linear_velocity, dim=1)
        instantaneous_angular = torch.linalg.norm(self.peg.angular_velocity, dim=1)
        step = self.elapsed_steps.to(dtype=torch.int32)
        update = step != self._last_hold_step
        current_pose = self.peg.pose.raw_pose
        translation = current_pose[:, :3] - self._previous_peg_pose[:, :3]
        old_q = torch.nn.functional.normalize(self._previous_peg_pose[:, 3:], dim=1)
        new_q = torch.nn.functional.normalize(current_pose[:, 3:], dim=1)
        sign = torch.where((old_q * new_q).sum(dim=1, keepdim=True) < 0, -1.0, 1.0)
        half_chord = (torch.linalg.norm(new_q * sign - old_q, dim=1) / 2).clamp(0, 1)
        delta_linear = torch.linalg.norm(translation, dim=1) * self.control_freq
        delta_angular = 4 * torch.asin(half_chord) * self.control_freq
        initialized = self._last_hold_step >= 0
        delta_linear = torch.where(initialized, delta_linear, torch.zeros_like(delta_linear))
        delta_angular = torch.where(initialized, delta_angular, torch.zeros_like(delta_angular))
        linear = torch.where(update, delta_linear, self._control_delta_linear_speed)
        angular = torch.where(update, delta_angular, self._control_delta_angular_speed)
        grasped = self.agent.is_grasping(self.peg, max_angle=30)
        inserted = (
            (geom["insertion_depth"] >= self.insertion_depth)
            & (geom["insertion_depth"] <= self.receptacle_height + 0.0005)
            & (geom["xy_distance"] <= self.goal_thresh)
            & (geom["cos_align"] >= np.cos(self.orientation_thresh))
        )
        stable = (linear <= self.success_linear_speed_mps) & (angular <= self.success_angular_speed_radps)
        hold_now = inserted & stable & grasped
        self._hold_steps = torch.where(
            update,
            torch.where(hold_now, self._hold_steps + 1, torch.zeros_like(self._hold_steps)),
            self._hold_steps,
        )
        self._last_hold_step = torch.where(update, step, self._last_hold_step)
        self._previous_peg_pose = torch.where(update[:, None], current_pose.detach(), self._previous_peg_pose)
        self._control_delta_linear_speed = linear.detach()
        self._control_delta_angular_speed = angular.detach()
        success = hold_now & (self._hold_steps >= self.robust_hold_steps_required)
        self._success_once_latched |= success
        info = dict(
            success=success,
            success_once_latched=self._success_once_latched.clone(),
            inserted=inserted,
            robot_static=self.agent.is_static(0.2),
            is_grasped=grasped,
            robust_hold_now=hold_now,
            robust_hold_steps=self._hold_steps.clone(),
            robust_success_at_current_step=success,
            insertion_depth=geom["insertion_depth"],
            insertion_xy_distance=geom["xy_distance"],
            insertion_cos_align=geom["cos_align"],
            peg_bottom_wrt_receptacle=geom["peg_bottom_in_receptacle"],
            peg_linear_speed=linear,
            peg_angular_speed=angular,
            peg_linear_speed_instantaneous=instantaneous_linear,
            peg_angular_speed_instantaneous=instantaneous_angular,
            instantaneous_motion_extreme=(instantaneous_linear > 0.5) | (instantaneous_angular > 20.0),
            socket_offset_xy_m=self.socket_offset_xy_m.clone(),
            nominal_socket_position_world=self.nominal_socket_position_world.clone(),
            insertion_spring_force_n=torch.zeros_like(linear),
        )
        if hasattr(self, "gate_offsets_xy_m"):
            info["gate_offsets_xy_m"] = self.gate_offsets_xy_m.clone()
        return info

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        eval_info = self.evaluate()
        info = {**info, **eval_info}

        reward = torch.zeros(self.num_envs, device=self.device)
        gripper_pos = self.agent.tcp.pose.p
        peg_pos = self.peg.pose.p
        to_peg_dist = torch.linalg.norm(gripper_pos - peg_pos, axis=1)
        reaching_reward = 1.3 * torch.exp(-6.0 * to_peg_dist)
        reward += reaching_reward

        is_grasped = self.agent.is_grasping(self.peg, max_angle=30)
        grasp_reward = 2.8 * is_grasped.float()
        reward += grasp_reward

        if is_grasped.any():
            hole_top_pos = self.receptacle.pose.p.clone()
            hole_top_pos[:, 2] += self.receptacle_height / 2.0
            peg_bottom = self.peg_bottom_pos
            peg_top = self.peg_top_pos
            peg_axis_world = peg_top - peg_bottom
            peg_axis_world = peg_axis_world / (torch.linalg.norm(peg_axis_world, dim=1, keepdim=True) + 1e-8)
            receptacle_rot_mat = rotation_conversions.quaternion_to_matrix(self.receptacle.pose.q)
            receptacle_z_axis_world = receptacle_rot_mat[:, :, 2]
            cos_angle = (peg_axis_world * receptacle_z_axis_world).sum(dim=1).clamp(-1.0, 1.0).abs()
            xy_error = torch.linalg.norm((peg_bottom - hole_top_pos)[:, :2], axis=1)
            inserted, peg_bottom_wrt_receptacle = self.has_peg_inserted()
            hole_top_z_local = self.receptacle_height / 2.0
            insertion_depth = hole_top_z_local - peg_bottom_wrt_receptacle[:, 2]

            xy_alignment_reward = torch.zeros_like(xy_error)
            fine_alignment = xy_error < 0.0015
            xy_alignment_reward_fine = 6.0 * torch.exp(-200.0 * xy_error)
            xy_alignment_reward = torch.where(fine_alignment, xy_alignment_reward_fine, xy_alignment_reward)
            medium_alignment = (xy_error >= 0.0015) & (xy_error < 0.0045)
            xy_alignment_reward_medium = 3.0 * torch.exp(-45.0 * (xy_error - 0.0015))
            xy_alignment_reward = torch.where(medium_alignment, xy_alignment_reward_medium, xy_alignment_reward)
            coarse_alignment = xy_error >= 0.0045
            xy_alignment_reward_coarse = 1.8 * torch.exp(-20.0 * (xy_error - 0.0045))
            xy_alignment_reward = torch.where(coarse_alignment, xy_alignment_reward_coarse, xy_alignment_reward)
            reward += xy_alignment_reward * is_grasped.float()

            orientation_reward = torch.zeros_like(cos_angle)
            fine_angle = cos_angle > 0.97
            orientation_reward_fine = 3.0 * cos_angle
            orientation_reward = torch.where(fine_angle, orientation_reward_fine, orientation_reward)
            medium_angle = cos_angle <= 0.97
            orientation_reward_medium = 1.9 * cos_angle
            orientation_reward = torch.where(medium_angle, orientation_reward_medium, orientation_reward)
            reward += orientation_reward * is_grasped.float()

            fine_alignment_xy = xy_error < 0.001
            fine_alignment_angle = cos_angle > 0.97
            fine_alignment_both = fine_alignment_xy & fine_alignment_angle
            fine_alignment_reward = 2.8 * (1.0 - xy_error / 0.001) * fine_alignment_both.float()
            reward += fine_alignment_reward * is_grasped.float()

            near_threshold_xy = (xy_error >= 0.001) & (xy_error < 0.0045)
            near_threshold_angle = cos_angle > 0.90
            near_threshold = near_threshold_xy & near_threshold_angle
            near_threshold_reward = 1.0 * (1.0 - (xy_error - 0.001) / 0.0035) * near_threshold.float()
            reward += near_threshold_reward * is_grasped.float()

            basic_aligned = (xy_error < 0.004) & (cos_angle > 0.80)
            well_aligned = (xy_error < 0.0008) & (cos_angle > 0.96)
            excellent_aligned = (xy_error < 0.0005) & (cos_angle > 0.985)
            above_hole = insertion_depth < 0
            distance_to_hole = -insertion_depth
            press_down_reward = torch.zeros_like(distance_to_hole)

            mask0 = (distance_to_hole >= 0.0) & (distance_to_hole < 0.0005)
            reward_segment0 = 18.0 - (distance_to_hole / 0.0005) * 3.0
            press_down_reward = torch.where(mask0, reward_segment0, press_down_reward)
            mask1 = (distance_to_hole >= 0.0005) & (distance_to_hole < 0.001)
            reward_segment1 = 15.0 - ((distance_to_hole - 0.0005) / 0.0005) * 2.5
            press_down_reward = torch.where(mask1, reward_segment1, press_down_reward)
            mask2 = (distance_to_hole >= 0.001) & (distance_to_hole < 0.002)
            reward_segment2 = 12.5 - ((distance_to_hole - 0.001) / 0.001) * 2.5
            press_down_reward = torch.where(mask2, reward_segment2, press_down_reward)
            mask3 = (distance_to_hole >= 0.002) & (distance_to_hole < 0.005)
            reward_segment3 = 10.0 - ((distance_to_hole - 0.002) / 0.003) * 3.5
            press_down_reward = torch.where(mask3, reward_segment3, press_down_reward)
            mask4 = (distance_to_hole >= 0.005) & (distance_to_hole < 0.01)
            reward_segment4 = 6.5 - ((distance_to_hole - 0.005) / 0.005) * 3.5
            press_down_reward = torch.where(mask4, reward_segment4, press_down_reward)
            mask5 = (distance_to_hole >= 0.01) & (distance_to_hole < 0.02)
            reward_segment5 = 3.0 - ((distance_to_hole - 0.01) / 0.01) * 2.0
            press_down_reward = torch.where(mask5, reward_segment5, press_down_reward)
            mask6 = (distance_to_hole >= 0.02) & (distance_to_hole < 0.05)
            reward_segment6 = 1.0 - ((distance_to_hole - 0.02) / 0.03) * 1.0
            press_down_reward = torch.where(mask6, reward_segment6, press_down_reward)

            insertion_depth_clamped = torch.clamp(insertion_depth, 0.0, self.insertion_depth)
            shallow_insertion = insertion_depth_clamped < 0.005
            insertion_reward_shallow = 12.0 + (insertion_depth_clamped / 0.005) * 2.0
            insertion_reward_deep = 14.0 + ((insertion_depth_clamped - 0.005) / (self.insertion_depth - 0.005)) * 6.0
            insertion_reward = torch.where(shallow_insertion, insertion_reward_shallow, insertion_reward_deep)

            depth_reward = torch.where(above_hole, press_down_reward, insertion_reward)
            reward += depth_reward * basic_aligned.float() * is_grasped.float()
            excellent_reward = 6.0 * excellent_aligned.float() * above_hole.float() * (distance_to_hole < 0.001).float()
            reward += excellent_reward * is_grasped.float()

            if above_hole.any():
                if not hasattr(self, "_last_distance_to_hole"):
                    self._last_distance_to_hole = torch.zeros(self.num_envs, device=self.device) + 0.1
                distance_improvement = torch.zeros_like(distance_to_hole)
                distance_improvement[above_hole] = self._last_distance_to_hole[above_hole] - distance_to_hole[
                    above_hole
                ]
                self._last_distance_to_hole[above_hole] = distance_to_hole[above_hole].clone()
                distance_improvement_clamped = torch.clamp(distance_improvement, 0.0, 0.01)
                distance_improvement_reward = 7.0 * torch.exp(55.0 * distance_improvement_clamped) - 7.0
                distance_improvement_reward = distance_improvement_reward * (distance_improvement > 0).float()
                reward += distance_improvement_reward * basic_aligned.float() * above_hole.float() * is_grasped.float()

            shallow_hover_penalty = well_aligned.float() * above_hole.float() * (distance_to_hole > 0.002).float() * 3.0
            reward -= shallow_hover_penalty * is_grasped.float()

        success = info["success"]
        reward[success] = 50.0

        if hasattr(self, "_elapsed_steps"):
            max_steps = getattr(self, "max_episode_steps", 200)
            if isinstance(self._elapsed_steps, torch.Tensor) and self._elapsed_steps.numel() > 0:
                reset_mask = (self._elapsed_steps >= max_steps - 1) | success
                if reset_mask.any() and hasattr(self, "_last_distance_to_hole"):
                    self._last_distance_to_hole[reset_mask] = 0.1
            elif not isinstance(self._elapsed_steps, torch.Tensor):
                if self._elapsed_steps >= max_steps - 1 and hasattr(self, "_last_distance_to_hole"):
                    self._last_distance_to_hole[:] = 0.1

        reward = torch.where(torch.isfinite(reward), reward, torch.zeros_like(reward))
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs, action, info) / 50.0

    def close(self):
        super().close()
        directory = getattr(self, "_peg_mesh_dir", None)
        if directory is not None:
            directory.cleanup()
