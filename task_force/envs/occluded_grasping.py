# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Portions adapted from ManiSkill (https://github.com/haosulab/ManiSkill), Apache-2.0 License.

from __future__ import annotations

import math
from typing import Any, Union

import numpy as np
import sapien
import torch

import mani_skill.envs.utils.randomization as randomization
from mani_skill.envs.tasks.tabletop.pick_cube_cfgs import PICK_CUBE_CONFIGS
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose

from .base_env import ForceLabTableBaseEnv


_CFG = PICK_CUBE_CONFIGS["panda"]


class OccludedGraspingBaseEnv(ForceLabTableBaseEnv):

    agent: Any

    cube_half_size = float(_CFG["cube_half_size"])
    goal_thresh = 0.025
    cube_spawn_half_size = 0.10
    cube_spawn_center_lx = 0.0
    cube_spawn_center_ly = 0.0
    cube_spawn_lx_back_extra_inset = 0.02
    wall_thickness = 0.01
    wall_height = 0.08
    wall_clearance = 0.04

    enclosure_back_wall_local_x = 0.06
    enclosure_front_wall_local_x = (
        enclosure_back_wall_local_x + wall_clearance + cube_spawn_half_size * 2 + wall_clearance
    )
    enclosure_half_width_local_y = 0.20

    wall_collision_penalty = 3.0
    cube_mass = 0.1
    clear_wall_margin = 0.015

    def __init__(
        self,
        *args,
        robot_init_qpos_noise: float = 0.02,
        wall_collision_penalty: float = 3.0,
        cube_mass: float = 0.1,
        goal_thresh: float | None = None,
        **kwargs,
    ):
        self.robot_init_qpos_noise_episode = robot_init_qpos_noise
        self.wall_collision_penalty = float(wall_collision_penalty)
        self.cube_mass = float(cube_mass)
        super().__init__(
            *args,
            robot_init_qpos_noise=self.robot_init_qpos_noise_episode,
            **kwargs,
        )
        if goal_thresh is not None:
            self.goal_thresh = float(goal_thresh)

    def _batch_lxy_to_world(
        self, lx: torch.Tensor, ly: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = float(math.cos(float(self.table_yaw)))
        s = float(math.sin(float(self.table_yaw)))
        cx = float(self.table_xy[0])
        cy = float(self.table_xy[1])
        wx = cx + c * lx - s * ly
        wy = cy + s * lx + c * ly
        return wx, wy

    def _batch_world_to_lxy(self, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c = float(math.cos(float(self.table_yaw)))
        s = float(math.sin(float(self.table_yaw)))
        dx = xy[..., 0] - float(self.table_xy[0])
        dy = xy[..., 1] - float(self.table_xy[1])
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        return lx, ly

    @property
    def _cube_top_z(self) -> float:
        return float(self.table_height + self.cube_half_size)

    @property
    def _wall_center_z(self) -> float:
        return float(self.table_height + self.wall_height / 2)

    @property
    def _cube_clear_wall_center_z(self) -> float:
        return float(
            self.table_height
            + self.wall_height
            + self.cube_half_size
            + self.clear_wall_margin
        )

    @property
    def _default_sensor_configs(self):
        mx, mz = float(self.table_xy[0]), float(self.table_height + 0.55)
        target = [mx, float(self.table_xy[1]), float(self.table_height + 0.05)]
        eye = [
            target[0] + (mx + 0.65 - target[0]) * 0.85,
            target[1] + (float(self.table_xy[1]) + 0.62 - target[1]) * 0.85,
            target[2] + (mz - target[2]) * 0.85,
        ]
        pose = sapien_utils.look_at(
            eye=eye,
            target=target,
        )
        return [CameraConfig("base_camera", pose, 224, 224, 0.9, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        mx, mz = float(self.table_xy[0]), float(self.table_height + 0.55)
        target = [mx, float(self.table_xy[1]), float(self.table_height + 0.05)]
        eye = [
            target[0] + (mx + 0.65 - target[0]) * 0.85,
            target[1] + (float(self.table_xy[1]) + 0.62 - target[1]) * 0.85,
            target[2] + (mz - target[2]) * 0.85,
        ]
        pose = sapien_utils.look_at(
            eye=eye,
            target=target,
        )
        return CameraConfig("render_camera", pose, 1024, 768, 0.9, 0.01, 100)

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        cq = self._table_yaw_quat()

        bx, by = self._offset_world(float(self.enclosure_back_wall_local_x), 0.0)
        fx, fy = self._offset_world(float(self.enclosure_front_wall_local_x), 0.0)

        enclosure_interior_length_lx = float(
            self.enclosure_front_wall_local_x - self.enclosure_back_wall_local_x
        )

        self.wall_back = self._build_box(
            "wall_back",
            half_sizes=[
                self.wall_thickness / 2,
                self.enclosure_half_width_local_y,
                self.wall_height / 2,
            ],
            position=[bx, by, self._wall_center_z],
            color=[0.52, 0.52, 0.53, 1.0],
            quat=cq,
        )

        self.wall_front = self._build_box(
            "wall_front",
            half_sizes=[
                self.wall_thickness / 2,
                self.enclosure_half_width_local_y,
                self.wall_height / 2,
            ],
            position=[fx, fy, self._wall_center_z],
            color=[0.52, 0.52, 0.53, 1.0],
            quat=cq,
        )

        enclosure_mid_local_x = 0.5 * (
            float(self.enclosure_back_wall_local_x) + float(self.enclosure_front_wall_local_x)
        )

        lx_l, ly_l = self._batch_lxy_to_world(
            torch.tensor([enclosure_mid_local_x], device=self.device, dtype=torch.float32),
            torch.tensor(
                [-self.enclosure_half_width_local_y],
                device=self.device,
                dtype=torch.float32,
            ),
        )
        self.wall_left = self._build_box(
            "wall_left",
            half_sizes=[
                enclosure_interior_length_lx / 2,
                self.wall_thickness / 2,
                self.wall_height / 2,
            ],
            position=[float(lx_l.item()), float(ly_l.item()), self._wall_center_z],
            color=[0.48, 0.48, 0.49, 1.0],
            quat=cq,
        )
        lx_r, ly_r = self._batch_lxy_to_world(
            torch.tensor([enclosure_mid_local_x], device=self.device, dtype=torch.float32),
            torch.tensor(
                [self.enclosure_half_width_local_y], device=self.device, dtype=torch.float32
            ),
        )
        self.wall_right = self._build_box(
            "wall_right",
            half_sizes=[
                enclosure_interior_length_lx / 2,
                self.wall_thickness / 2,
                self.wall_height / 2,
            ],
            position=[float(lx_r.item()), float(ly_r.item()), self._wall_center_z],
            color=[0.48, 0.48, 0.49, 1.0],
            quat=cq,
        )

        bx0, by0 = self._offset_world(0.0, 0.0)
        self.cube = actors.build_cube(
            self.scene,
            half_size=self.cube_half_size,
            color=[1, 0, 0, 1],
            name="target_cube",
            initial_pose=sapien.Pose(
                p=[bx0, by0, self._cube_top_z],
            ),
        )
        try:
            self.cube.set_mass(self.cube_mass)
        except Exception:
            pass

        self.goal_site = actors.build_sphere(
            self.scene,
            radius=getattr(self, "goal_marker_radius", self.goal_thresh),
            color=[0, 1, 0, 1],
            name="goal_site",
            body_type="kinematic",
            add_collision=False,
            initial_pose=sapien.Pose(),
        )

    def cube_spawn_local_xy_bounds(self) -> tuple[float, float, float, float]:
        lx_mn = (
            float(self.enclosure_back_wall_local_x)
            + float(self.wall_clearance)
            + float(self.cube_spawn_center_lx)
            + float(self.cube_spawn_lx_back_extra_inset)
        )
        lx_mx = (
            float(self.enclosure_front_wall_local_x)
            - float(self.wall_clearance)
            - float(self.cube_spawn_half_size)
        )
        ly_bound_lo = float(-self.enclosure_half_width_local_y) + float(self.wall_clearance)
        ly_bound_hi = float(self.enclosure_half_width_local_y) - float(self.wall_clearance)
        samp_lo_y = float(self.cube_spawn_center_ly) - float(self.cube_spawn_half_size)
        samp_hi_y = float(self.cube_spawn_center_ly) + float(self.cube_spawn_half_size)
        ly_lo = max(ly_bound_lo, samp_lo_y)
        ly_hi = min(ly_bound_hi, samp_hi_y)
        lx_eps_lo = float(self.enclosure_back_wall_local_x) + 1e-3
        lx_eps_hi = float(self.enclosure_front_wall_local_x) - 1e-3
        lx_mn = max(lx_mn, lx_eps_lo)
        lx_mx = min(lx_mx, lx_eps_hi)
        return (lx_mn, lx_mx, ly_lo, ly_hi)

    def _sample_lx_inside_enclosure(self, u: torch.Tensor) -> torch.Tensor:
        mn = (
            float(self.enclosure_back_wall_local_x)
            + float(self.wall_clearance)
            + float(self.cube_spawn_center_lx)
            + float(self.cube_spawn_lx_back_extra_inset)
        )
        mx = (
            float(self.enclosure_front_wall_local_x)
            - float(self.wall_clearance)
            - float(self.cube_spawn_half_size)
        )
        return mn + u.squeeze(-1).clamp(0.0, 1.0) * (mx - mn)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        with torch.device(self.device):
            b = len(env_idx)
            idx_np = env_idx.detach().cpu().numpy() if isinstance(env_idx, torch.Tensor) else np.asarray(env_idx)
            sub = self._batched_episode_rng[idx_np]
            opt = options or {}

            cube_corner = opt.get("cube_corner", None)
            if cube_corner is not None:
                lx_a, lx_b, ly_a, ly_b = self.cube_spawn_local_xy_bounds()
                ck = int(cube_corner) % 4
                pairs = ((lx_a, ly_a), (lx_b, ly_a), (lx_a, ly_b), (lx_b, ly_b))
                lx0, ly0 = pairs[ck]
                lx_c = torch.full((b,), lx0, device=self.device, dtype=torch.float32)
                ly_c = torch.full((b,), ly0, device=self.device, dtype=torch.float32)
                if opt.get("cube_identity_yaw", False):
                    qi_fix = torch.tensor(
                        [1.0, 0.0, 0.0, 0.0], device=self.device, dtype=torch.float32
                    ).expand(b, -1)
                    qs_c = qi_fix
                else:
                    qs_c = randomization.random_quaternions(
                        b, lock_x=True, lock_y=True, device=self.device
                    )
            else:
                rnd = torch.as_tensor(
                    sub.uniform(0.0, 1.0, size=(2,)), device=self.device, dtype=torch.float32
                )
                lx_c = self._sample_lx_inside_enclosure(rnd[:, :1])

                ys = rnd[:, 1] * float(self.cube_spawn_half_size) * 2.0 - float(self.cube_spawn_half_size)
                ly_c = ys + float(self.cube_spawn_center_ly)
                lx_c = lx_c.clamp(float(self.enclosure_back_wall_local_x) + 1e-3, float(self.enclosure_front_wall_local_x) - 1e-3)
                ly_c = ly_c.clamp(
                    float(-self.enclosure_half_width_local_y) + float(self.wall_clearance),
                    float(self.enclosure_half_width_local_y) - float(self.wall_clearance),
                )
                qs_c = randomization.random_quaternions(
                    b, lock_x=True, lock_y=True, device=self.device
                )

            wx_c, wy_c = self._batch_lxy_to_world(lx_c, ly_c)
            zs = torch.full((b,), self._cube_top_z, device=self.device, dtype=torch.float32)
            xyz_c = torch.stack([wx_c, wy_c, zs], dim=-1)

            self.cube.set_pose(Pose.create_from_pq(xyz_c, qs_c))

            if opt.get("goal_center_only", False):
                gmx = (
                    float(self.enclosure_back_wall_local_x)
                    - float(self.wall_clearance)
                    - 0.5 * float(self.cube_spawn_half_size)
                    + float(self.cube_spawn_center_lx)
                )
                gm_y = float(self.cube_spawn_center_ly)
                goal_lx_t = torch.full((b,), gmx, device=self.device, dtype=torch.float32)
                ly_g_t = torch.full((b,), gm_y, device=self.device, dtype=torch.float32)
            else:
                g_rnd = torch.as_tensor(
                    sub.uniform(0.0, 1.0, size=(2,)), device=self.device, dtype=torch.float32
                )
                goal_lx_t = (
                    torch.full((b,), float(self.enclosure_back_wall_local_x), device=self.device, dtype=torch.float32)
                    - float(self.wall_clearance)
                    - g_rnd[:, 0] * float(self.cube_spawn_half_size)
                    + float(self.cube_spawn_center_lx)
                )
                ly_g_t = (
                    g_rnd[:, 1] * float(self.cube_spawn_half_size) * 2.0
                    - float(self.cube_spawn_half_size)
                    + float(self.cube_spawn_center_ly)
                )

            wg_x, wg_y = self._batch_lxy_to_world(goal_lx_t, ly_g_t)

            wg_z = torch.full((b,), self._cube_top_z, device=self.device, dtype=torch.float32)

            goal_xyz = torch.stack([wg_x, wg_y, wg_z], dim=-1)
            qi = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device, dtype=torch.float32).expand(b, -1)
            self.goal_site.set_pose(Pose.create_from_pq(goal_xyz, qi))

    def evaluate(self):
        is_obj_placed = (
            torch.linalg.norm(self.goal_site.pose.p - self.cube.pose.p, axis=1)
            <= self.goal_thresh
        )
        is_robot_static = self.agent.is_static(0.2)
        grasped = self.agent.is_grasping(self.cube)
        success = is_obj_placed & is_robot_static

        return {
            "success": success,
            "is_obj_placed": is_obj_placed,
            "is_robot_static": is_robot_static,
            "is_grasped": grasped,
            "cube_at_goal_xy": torch.linalg.norm(
                (self.goal_site.pose.p - self.cube.pose.p)[..., :2], axis=1
            )
            <= self.goal_thresh,
        }

    def _check_wall_collision(self) -> torch.Tensor:
        robot_collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        eps = 1e-6
        wall_actors = [self.wall_back, self.wall_front, self.wall_left, self.wall_right]
        robot_links = self.agent.robot.get_links()
        try:
            for wall in wall_actors:
                for link in robot_links:
                    pairwise_force = self.scene.get_pairwise_contact_forces(link, wall)
                    fm = torch.linalg.norm(pairwise_force, dim=1)
                    robot_collision = robot_collision | (fm > eps)
        except Exception:
            pass
        return robot_collision

    def step(self, action: Union[None, np.ndarray, torch.Tensor, dict]):
        obs, reward, terminated, truncated, info = super().step(action)

        max_episode_steps = getattr(self, "max_episode_steps", None)
        if max_episode_steps is not None:
            force_truncated = (
                self.elapsed_steps >= max_episode_steps
            ).to(dtype=truncated.dtype, device=truncated.device)
            force_truncated = force_truncated & ~terminated
            truncated = torch.logical_or(truncated, force_truncated)

        eval_info = self.evaluate()
        success_flag = eval_info["success"].to(dtype=torch.bool, device=terminated.device)
        terminated = torch.logical_or(terminated, success_flag)
        merged = dict(info)
        merged["success"] = success_flag.to(dtype=torch.bool, device=self.device)

        eo = merged.get("episode", None)
        if isinstance(eo, dict) and isinstance(eo.get("success_at_end"), torch.Tensor):
            eo["success_at_end"] = success_flag.to(dtype=eo["success_at_end"].dtype)
        if eo is not None:
            merged["episode"] = eo

        merged["is_wall_collision"] = self._check_wall_collision()
        return obs, reward, terminated, truncated, merged

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        eval_info = self.evaluate()
        info = {**info, **eval_info}

        tcp_to_obj_dist = torch.linalg.norm(self.cube.pose.p - self.agent.tcp_pose.p, axis=1)
        reaching_reward = 1 - torch.tanh(5 * tcp_to_obj_dist)
        reward = reaching_reward.clone()

        is_grasped = info["is_grasped"].float()
        reward += 0.75 * is_grasped

        obj_to_goal = self.goal_site.pose.p - self.cube.pose.p
        obj_to_goal_dist = torch.linalg.norm(obj_to_goal, axis=1)
        obj_to_goal_xy_dist = torch.linalg.norm(obj_to_goal[..., :2], axis=1)
        obj_to_goal_z_abs = torch.abs(obj_to_goal[..., 2])

        clear_z = torch.full_like(self.cube.pose.p[..., 2], self._cube_clear_wall_center_z)
        lift_deficit = torch.clamp(clear_z - self.cube.pose.p[..., 2], min=0.0)
        lift_reward = 1 - torch.tanh(18 * lift_deficit)
        clear_gate = (lift_deficit <= 0.005).float()

        cube_lx, _cube_ly = self._batch_world_to_lxy(self.cube.pose.p[..., :2])
        goal_lx, _goal_ly = self._batch_world_to_lxy(self.goal_site.pose.p[..., :2])
        crossed_wall = (
            cube_lx
            <= float(self.enclosure_back_wall_local_x)
            - float(self.wall_thickness)
            - float(self.cube_half_size) * 0.5
        ).float()
        toward_goal_lx = torch.clamp(
            (float(self.enclosure_front_wall_local_x) - cube_lx)
            / (float(self.enclosure_front_wall_local_x) - goal_lx + 1e-3),
            0.0,
            1.0,
        )

        place_xy_reward = 1 - torch.tanh(10 * obj_to_goal_xy_dist)
        place_z_reward = 1 - torch.tanh(8 * obj_to_goal_z_abs)
        place_reward = 1 - torch.tanh(6 * obj_to_goal_dist)
        crossed_wall_f = crossed_wall.float()
        before_cross_wall_f = 1.0 - crossed_wall_f

        near_goal_xy = obj_to_goal_xy_dist <= (self.goal_thresh * 1.5)
        near_goal_xy_f = near_goal_xy.float()
        close_goal_xy_f = (
            obj_to_goal_xy_dist <= (self.goal_thresh * 2.5)
        ).float()
        xy_descent_gate = 1 - torch.tanh(20 * obj_to_goal_xy_dist)
        hover_height_excess = torch.clamp(
            self.cube.pose.p[..., 2] - (self.goal_site.pose.p[..., 2] + self.goal_thresh),
            min=0.0,
        )
        at_goal_height = (obj_to_goal_z_abs <= self.goal_thresh).float()
        placed_ready = near_goal_xy_f * at_goal_height

        clearance_reward = before_cross_wall_f * (1.25 * lift_reward) + crossed_wall_f * 1.25
        transport_reward = before_cross_wall_f * clear_gate * (
            0.75 * toward_goal_lx + 1.25 * place_xy_reward
        )
        crossed_transport_reward = crossed_wall_f * (
            0.5 * toward_goal_lx + 2.75 * place_xy_reward
        )
        descent_reward = close_goal_xy_f * (
            5.0 * place_z_reward
            + 2.0 * place_reward
            + 2.0 * at_goal_height
        )
        smooth_descent_reward = crossed_wall_f * xy_descent_gate * (
            2.0 * place_z_reward + 1.0 * place_reward
        )
        reward += is_grasped * clearance_reward
        reward += is_grasped * transport_reward
        reward += is_grasped * crossed_transport_reward
        reward += is_grasped * crossed_wall_f * descent_reward
        reward += is_grasped * smooth_descent_reward

        reward -= is_grasped * crossed_wall_f * close_goal_xy_f * 25.0 * hover_height_excess
        reward -= is_grasped * crossed_wall_f * close_goal_xy_f * 2.0 * obj_to_goal_z_abs
        reward -= is_grasped * crossed_wall_f * near_goal_xy_f * (1.0 - at_goal_height) * 1.0

        qvel = self.agent.robot.get_qvel()[..., :-2]
        static_reward = 1 - torch.tanh(5 * torch.linalg.norm(qvel, axis=1))
        reward += (1.5 * static_reward) * info["is_obj_placed"].float()
        reward += is_grasped * placed_ready * 1.5

        wall_hit = self._check_wall_collision()
        reward -= self.wall_collision_penalty * wall_hit.float()
        reward = torch.minimum(reward, torch.full_like(reward, 11.5))
        reward[info["success"]] = 12.0
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs, action, info) / 12.0


ENV_ID = "OccludedGrasping"


@register_env(ENV_ID, max_episode_steps=400, asset_download_ids=["ReplicaCAD"])
class OccludedGraspingEnv(OccludedGraspingBaseEnv):
    goal_thresh = 0.10
    goal_marker_radius = 0.025
    demonstration_goal_thresh = 0.025
    wall_height = 0.14
    grasp_and_lift_height = 0.16
    enclosure_half_width_local_y = 0.24
    cube_mass = 0.10

    def __init__(self, *args, **kwargs):
        if float(kwargs.get("cube_mass", 0.10)) != 0.10:
            raise ValueError("Occluded Grasping fixes cube mass at 0.10 kg")
        super().__init__(*args, **kwargs)

    @property
    def _default_sim_config(self):
        cfg = super()._default_sim_config
        cfg.sim_freq = 200
        cfg.control_freq = 20
        cfg.scene_config.contact_offset = 0.001
        cfg.scene_config.rest_offset = 0.0
        cfg.scene_config.solver_position_iterations = 32
        cfg.scene_config.solver_velocity_iterations = 4
        cfg.scene_config.enable_ccd = True
        return cfg

    def cube_spawn_local_xy_bounds(self):
        return (0.155, 0.175, -0.12, 0.12)

    def _build_box(self, name, half_sizes, position, **kwargs):
        if name in ("wall_front", "wall_left", "wall_right"):
            half_sizes = list(half_sizes)
            position = list(position)
            half_sizes[2] = 0.01
            position[2] = self.table_height + 0.01
        return super()._build_box(name, half_sizes, position, **kwargs)

    def _load_scene(self, options):
        super()._load_scene(options)
        self.search_stratum = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.ever_grasped = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.ever_cleared = torch.zeros_like(self.ever_grasped)
        self.ever_grasp_and_lifted = torch.zeros_like(self.ever_grasped)
        self.success_hold = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._last_count = torch.full_like(self.success_hold, -1)

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        gx, gy = self._batch_world_to_lxy(self.goal_site.pose.p[env_idx, :2])
        wx, wy = self._batch_lxy_to_world(0.5 * gx - 0.11, gy)
        gp = torch.stack([wx, wy, torch.full_like(wx, self.table_height + self.cube_half_size)], -1)
        self.goal_site.set_pose(Pose.create_from_pq(gp))
        n = len(env_idx)
        opt = options or {}
        override = opt.get("search_stratum")
        cells = None if override is None else np.broadcast_to(np.asarray(override).reshape(-1), (n,))
        if cells is not None and np.any((cells < 0) | (cells >= 8)):
            raise ValueError("search_stratum must be in 0..7")
        xy, ids = [], []
        for j, i in enumerate(env_idx.cpu().tolist()):
            rng = np.random.default_rng(np.random.SeedSequence([int(self._episode_seed[i]), 44019]))
            u = rng.uniform(size=2)
            cell = int(rng.integers(8)) if cells is None else int(cells[j])
            xy.append([0.155 + 0.020 * u[0], -0.12 + 0.030 * (cell + u[1])])
            ids.append(cell)
        x = torch.tensor([p[0] for p in xy], device=self.device, dtype=torch.float32)
        y = torch.tensor([p[1] for p in xy], device=self.device, dtype=torch.float32)
        wx, wy = self._batch_lxy_to_world(x, y)
        p = torch.stack([wx, wy, torch.full_like(wx, self.table_height + self.cube_half_size + 0.0002)], -1)
        q = torch.tensor(self._table_yaw_quat(), device=self.device, dtype=torch.float32).repeat(n, 1)
        self.cube.set_pose(Pose.create_from_pq(p, q))
        self.cube.set_linear_velocity(torch.zeros((n, 3), device=self.device))
        self.cube.set_angular_velocity(torch.zeros((n, 3), device=self.device))
        self.search_stratum[env_idx] = torch.tensor(ids, device=self.device)
        for v in (self.ever_grasped, self.ever_cleared, self.ever_grasp_and_lifted, self.success_hold):
            v[env_idx] = 0
        self._last_count[env_idx] = -1

    def evaluate(self):
        info = super().evaluate()
        grasped = info["is_grasped"]
        self.ever_grasped |= grasped
        cube_height_above_table = self.cube.pose.p[:, 2] - self.table_height
        clears = cube_height_above_table >= self.grasp_and_lift_height
        grasp_and_lift = grasped & clears
        self.ever_cleared |= clears
        self.ever_grasp_and_lifted |= grasp_and_lift
        speed = torch.linalg.vector_norm(self.cube.linear_velocity, dim=-1)
        upright = self.cube.pose.to_transformation_matrix()[:, 2, 2] > 0.97
        valid = info["is_obj_placed"] & ~grasped & info["is_robot_static"] & (speed < 0.02) & upright
        changed = self._elapsed_steps != self._last_count
        self.success_hold = torch.where(
            changed,
            torch.where(valid, self.success_hold + 1, torch.zeros_like(self.success_hold)),
            self.success_hold,
        )
        self._last_count = self._elapsed_steps.clone()
        info.update(
            success=valid & (self.success_hold >= 8),
            ever_grasped=self.ever_grasped.clone(),
            cube_height_above_table=cube_height_above_table,
            clears_physical_wall=clears,
            grasp_and_lift_16cm=grasp_and_lift,
            ever_cleared=self.ever_cleared.clone(),
            ever_grasp_and_lifted=self.ever_grasp_and_lifted.clone(),
            success_hold_steps=self.success_hold.clone(),
            search_stratum=self.search_stratum.clone(),
        )
        return info

    def _get_obs_extra(self, info):
        return dict(tcp_pose=self.agent.tcp.pose.raw_pose, goal_pos=self.goal_site.pose.p)
