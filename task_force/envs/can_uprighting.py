# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Portions adapted from ManiSkill (https://github.com/haosulab/ManiSkill), Apache-2.0 License.

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat

from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.geometry import rotation_conversions
from mani_skill.utils.geometry.rotation_conversions import quaternion_to_matrix
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import Array

from .base_env import ForceLabTableBaseEnv


_CAN_STAND_QUAT_WXYZ = np.asarray(euler2quat(0.0, -np.pi / 2, 0.0), dtype=np.float32)

_CAN_LIE_QUAT_WXYZ = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

_CAN_RADIUS_M = 0.0225
_CAN_HALF_LENGTH_M = 0.075

_CAN_GLB = Path(__file__).resolve().parents[1] / "assets" / "can.glb"

_CAN_VISUAL_MESH_Y_TO_ACTOR_X_QUAT_WXYZ = np.asarray(
    euler2quat(0.0, 0.0, -np.pi / 2.0), dtype=np.float32
)


class CanUprightingBaseEnv(ForceLabTableBaseEnv):

    PHYSICS_PROFILES = ("planning",)

    @staticmethod
    def _normalize_physics_profile(value: str) -> str:
        profile = str(value).strip().lower().replace("-", "_")
        if profile not in CanUprightingBaseEnv.PHYSICS_PROFILES:
            raise ValueError(
                f"unknown CanUprighting physics_profile={value!r}; expected one of "
                f"{CanUprightingBaseEnv.PHYSICS_PROFILES}"
            )
        return profile

    @property
    def _default_sim_config(self):
        config = super()._default_sim_config
        config.control_freq = 20
        config.scene_config.rest_offset = 0.0
        config.sim_freq = 200
        config.scene_config.contact_offset = 0.002
        config.scene_config.solver_position_iterations = 32
        config.scene_config.solver_velocity_iterations = 4
        config.scene_config.enable_ccd = True
        return config

    can_radius = _CAN_RADIUS_M
    can_half_length = _CAN_HALF_LENGTH_M

    can_spawn_half_extent = 0.1

    can_bottom_clearance_min = 0.03
    can_bottom_clearance_max = 0.07
    can_bottom_clearance_target = 0.05
    can_yaw_jitter_half_range_rad = float(np.pi / 4.0)

    _roll_guard_axis_pad_m = 0.015
    _roll_guard_half_y_m = 0.006
    _roll_guard_half_z_m = 0.002
    _roll_guard_gap_m = 0.002

    def __init__(
        self,
        *args,
        physics_profile: str = "planning",
        robot_init_qpos_noise: float = 0.02,
        **kwargs,
    ):
        self.physics_profile = self._normalize_physics_profile(physics_profile)
        self.robot_init_qpos_noise_episode = float(robot_init_qpos_noise)
        super().__init__(*args, robot_init_qpos_noise=self.robot_init_qpos_noise_episode, **kwargs)

    @property
    def _default_sensor_configs(self):
        mx, my = float(self.table_xy[0]), float(self.table_xy[1])
        tz = float(self.table_height)
        target_z = tz - 0.05
        ex, ey, ez = 1.75, -1.80, 1.35
        zoom = 0.52
        eye = [
            mx + zoom * (ex - mx),
            my + zoom * (ey - my),
            target_z + zoom * (ez - target_z),
        ]
        target = [mx, my, target_z]
        pose = sapien_utils.look_at(eye=eye, target=target)
        return [CameraConfig("base_camera", pose, 224, 224, 0.9, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        mx, my = float(self.table_xy[0]), float(self.table_xy[1])
        tz = float(self.table_height)
        target_z = tz - 0.05
        ex, ey, ez = 1.75, -1.80, 1.35
        zoom = 0.52
        eye = [
            mx + zoom * (ex - mx),
            my + zoom * (ey - my),
            target_z + zoom * (ez - target_z),
        ]
        target = [mx, my, target_z]
        pose = sapien_utils.look_at(eye=eye, target=target)
        return CameraConfig("render_camera", pose, 1024, 768, 0.9, 0.01, 100)

    @property
    def _table_surface_z(self) -> float:
        return float(self.table_height)

    def _can_centroid_z_lying_on_table(self) -> float:
        return float(self._table_surface_z + float(self.can_radius))

    def _can_bottom_clearance(self) -> torch.Tensor:
        return self.can.pose.p[:, 2] - float(self.can_half_length) - float(self._table_surface_z)

    def _can_random_lie_quaternion_wxyz_batch(self, xyz_world: torch.Tensor) -> torch.Tensor:
        b = xyz_world.shape[0]
        device = xyz_world.device
        rx, ry = self._offset_world(-0.47, 0.0)
        dx = float(rx) - xyz_world[:, 0]
        dy = float(ry) - xyz_world[:, 1]
        yaw_base = torch.atan2(dy, dx)
        yaw_delta = (
            torch.rand((b,), device=device, dtype=torch.float32) * 2.0 - 1.0
        ) * float(self.can_yaw_jitter_half_range_rad)
        yaw = yaw_base + yaw_delta
        half = yaw * 0.5
        qi = torch.stack(
            [torch.cos(half), torch.zeros_like(half), torch.zeros_like(half), torch.sin(half)],
            dim=-1,
        )
        return qi.to(dtype=torch.float32)

    def _load_scene(self, options: dict):
        super()._load_scene(options)

        can_path = str(_CAN_GLB.resolve())
        if not _CAN_GLB.is_file():
            raise FileNotFoundError(f"Missing can visual mesh: {can_path}")

        bx0, by0 = self._offset_world(0.0, 0.0)
        builder = self.scene.create_actor_builder()
        builder.add_cylinder_collision(
            radius=float(self.can_radius),
            half_length=float(self.can_half_length),
            density=1000,
        )
        builder.add_visual_from_file(
            filename=can_path,
            pose=sapien.Pose(
                p=[0.0, 0.0, -0.025],
                q=_CAN_VISUAL_MESH_Y_TO_ACTOR_X_QUAT_WXYZ.tolist(),
            ),
            scale=[1.0, 1.0, 1.0],
        )
        builder.set_initial_pose(
            sapien.Pose(
                p=[bx0, by0, self._can_centroid_z_lying_on_table()],
                q=_CAN_LIE_QUAT_WXYZ.tolist(),
            )
        )
        self.can = builder.build(name="can_cylinder")

        hx = float(self.can_half_length + self._roll_guard_axis_pad_m)
        hy = float(self._roll_guard_half_y_m)
        hz = float(self._roll_guard_half_z_m)
        z_guard = float(self._table_surface_z) + hz
        guard_color = [142 / 255.0, 112 / 255.0, 88 / 255.0, 1.0]
        self.roll_guard_l = self._build_box(
            "roll_guard_l",
            half_sizes=[hx, hy, hz],
            position=[bx0, by0, z_guard],
            color=guard_color,
            body_type="kinematic",
        )
        self.roll_guard_r = self._build_box(
            "roll_guard_r",
            half_sizes=[hx, hy, hz],
            position=[bx0, by0, z_guard],
            color=guard_color,
            body_type="kinematic",
        )

    def _roll_guard_pose_batch(self, p: torch.Tensor, q: torch.Tensor, side_sign: float) -> Pose:
        b = p.shape[0]
        qmats = rotation_conversions.quaternion_to_matrix(q)
        axis_local = self._can_axis_local().view(1, 3, 1).expand(b, -1, -1)
        axis_w = (qmats @ axis_local).squeeze(-1)
        axis_xy = axis_w[:, :2]
        n = torch.linalg.norm(axis_xy, dim=1, keepdim=True).clamp(min=1e-5)
        axis_xy_n = axis_xy / n
        perp = torch.stack([-axis_xy_n[:, 1], axis_xy_n[:, 0]], dim=1)
        dist = float(self.can_radius + self._roll_guard_half_y_m + self._roll_guard_gap_m)
        offset_xy = float(side_sign) * dist * perp
        hz = float(self._roll_guard_half_z_m)
        zc = float(self._table_surface_z) + hz
        pl = torch.empty_like(p)
        pl[:, :2] = p[:, :2] + offset_xy
        pl[:, 2] = zc

        z0 = torch.zeros((b, 1), device=p.device, dtype=p.dtype)
        axis3 = torch.cat([axis_xy_n, z0], dim=1)
        perp3 = torch.cat([perp, z0], dim=1)
        world_up = torch.tensor([0.0, 0.0, 1.0], device=p.device, dtype=p.dtype).expand(b, 3)
        R = torch.stack((axis3, perp3, world_up), dim=-1)
        gq = rotation_conversions.matrix_to_quaternion(R)
        return Pose.create_from_pq(p=pl, q=gq)

    def _sync_roll_guards_to_can(self, p: torch.Tensor, q: torch.Tensor) -> None:
        self.roll_guard_l.set_pose(self._roll_guard_pose_batch(p, q, side_sign=1.0))
        self.roll_guard_r.set_pose(self._roll_guard_pose_batch(p, q, side_sign=-1.0))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        with torch.device(self.device):
            b = len(env_idx)
            xyz = torch.zeros((b, 3), device=self.device, dtype=torch.float32)
            rnd = torch.rand((b, 2), device=self.device, dtype=torch.float32)
            xyz[:, 0] = rnd[:, 0] * (2 * self.can_spawn_half_extent) - self.can_spawn_half_extent
            xyz[:, 1] = rnd[:, 1] * (2 * self.can_spawn_half_extent) - self.can_spawn_half_extent
            lx, ly = xyz[:, 0], xyz[:, 1]
            c = float(np.cos(float(self.table_yaw)))
            s = float(np.sin(float(self.table_yaw)))
            cx, cy = float(self.table_xy[0]), float(self.table_xy[1])
            xyz[:, 0] = cx + c * lx - s * ly
            xyz[:, 1] = cy + s * lx + c * ly
            xyz[:, 2] = float(self._can_centroid_z_lying_on_table())
            qi = self._can_random_lie_quaternion_wxyz_batch(xyz)
            self.can.set_pose(Pose.create_from_pq(xyz, qi))
            self._sync_roll_guards_to_can(xyz, qi)
            self._set_episode_near_end_sign(env_idx, xyz, qi)

    def _can_axis_local(self) -> torch.Tensor:
        return torch.tensor([1.0, 0.0, 0.0], device=self.device, dtype=torch.float32)

    def _can_axis_world(self) -> torch.Tensor:
        qmats = rotation_conversions.quaternion_to_matrix(self.can.pose.q)
        axis_local = self._can_axis_local().view(1, 3, 1).expand(qmats.shape[0], -1, -1)
        return (qmats @ axis_local).squeeze(-1)

    def _robot_base_reference_p(self, batch_size: int) -> torch.Tensor:
        rx, ry = self._offset_world(-0.47, 0.0)
        return torch.tensor(
            [float(rx), float(ry), float(self._table_surface_z)],
            device=self.device,
            dtype=torch.float32,
        ).view(1, 3).expand(batch_size, -1)

    def _set_episode_near_end_sign(
        self, env_idx: torch.Tensor, can_p: torch.Tensor, can_q: torch.Tensor
    ) -> None:
        num_envs = self.can.pose.p.shape[0]
        if (
            not hasattr(self, "_episode_near_end_is_plus_x")
            or self._episode_near_end_is_plus_x.shape[0] != num_envs
        ):
            self._episode_near_end_is_plus_x = torch.ones(
                (num_envs,), device=self.device, dtype=torch.bool
            )

        qmats = rotation_conversions.quaternion_to_matrix(can_q)
        axis_local = self._can_axis_local().view(1, 3, 1).expand(can_q.shape[0], -1, -1)
        axis_w = (qmats @ axis_local).squeeze(-1)
        half_axis = float(self.can_half_length) * axis_w
        plus_end = can_p + half_axis
        minus_end = can_p - half_axis
        robot_ref = self._robot_base_reference_p(can_p.shape[0])
        plus_dist = torch.linalg.norm(plus_end - robot_ref, axis=1)
        minus_dist = torch.linalg.norm(minus_end - robot_ref, axis=1)
        self._episode_near_end_is_plus_x[env_idx.to(device=self.device)] = plus_dist <= minus_dist

    def _can_end_points(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        axis_w = self._can_axis_world()
        half_axis = float(self.can_half_length) * axis_w
        plus_end = self.can.pose.p + half_axis
        minus_end = self.can.pose.p - half_axis
        return plus_end, minus_end, axis_w

    def _can_near_far_end_points(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        plus_end, minus_end, _ = self._can_end_points()
        if (
            hasattr(self, "_episode_near_end_is_plus_x")
            and self._episode_near_end_is_plus_x.shape[0] == plus_end.shape[0]
        ):
            plus_is_near = self._episode_near_end_is_plus_x
        else:
            robot_ref = self._robot_base_reference_p(plus_end.shape[0])
            plus_dist = torch.linalg.norm(plus_end - robot_ref, axis=1)
            minus_dist = torch.linalg.norm(minus_end - robot_ref, axis=1)
            plus_is_near = plus_dist <= minus_dist
        near_end = torch.where(plus_is_near[:, None], plus_end, minus_end)
        far_end = torch.where(plus_is_near[:, None], minus_end, plus_end)
        tcp_to_near_end_dist = torch.linalg.norm(near_end - self.agent.tcp.pose.p, axis=1)
        return near_end, far_end, tcp_to_near_end_dist, plus_is_near

    def evaluate(self):
        axis_w = self._can_axis_world()
        near_end, far_end, tcp_to_near_end_dist, near_end_is_plus = self._can_near_far_end_points()
        near_end_up_score = torch.where(near_end_is_plus, axis_w[:, 2], -axis_w[:, 2])
        is_can_upright = axis_w[:, 2].abs() > float(np.cos(0.08))
        is_can_near_end_up = near_end_up_score > float(np.cos(0.08))
        bottom_clearance = self._can_bottom_clearance()
        is_can_lifted = (
            (bottom_clearance >= float(self.can_bottom_clearance_min))
            & (bottom_clearance <= float(self.can_bottom_clearance_max))
        )
        tcp_to_center_dist = torch.linalg.norm(self.can.pose.p - self.agent.tcp.pose.p, axis=1)
        is_tcp_near_fixed_end = tcp_to_near_end_dist < 0.06
        is_tcp_closer_to_end_than_center = tcp_to_near_end_dist < tcp_to_center_dist
        is_can_on_table = torch.abs(bottom_clearance) < 0.005
        is_can_grasped = self.agent.is_grasping(self.can)
        is_robot_static = self.agent.is_static(0.2)
        success = is_can_near_end_up & is_can_lifted & is_can_grasped & is_robot_static
        return {
            "is_can_upright": is_can_upright,
            "is_can_near_end_up": is_can_near_end_up,
            "is_can_on_table": is_can_on_table,
            "is_can_lifted": is_can_lifted,
            "is_can_grasped": is_can_grasped,
            "is_robot_static": is_robot_static,
            "can_bottom_clearance": bottom_clearance,
            "can_axis_z_abs": axis_w[:, 2].abs(),
            "can_near_end_up_score": near_end_up_score,
            "can_near_end_pos": near_end,
            "can_far_end_pos": far_end,
            "can_near_end_height": near_end[:, 2] - float(self._table_surface_z),
            "can_far_end_height": far_end[:, 2] - float(self._table_surface_z),
            "tcp_to_near_end_dist": tcp_to_near_end_dist,
            "tcp_to_center_dist": tcp_to_center_dist,
            "near_end_is_plus_x": near_end_is_plus,
            "is_tcp_near_fixed_end": is_tcp_near_fixed_end,
            "is_tcp_closer_to_end_than_center": is_tcp_closer_to_end_than_center,
            "success": success.bool(),
        }

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp_pose.raw_pose)
        if self.obs_mode_struct.use_state:
            obs["obj_pose"] = self.can.pose.raw_pose
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        eval_info = self.evaluate()
        info = {**info, **eval_info}

        near_end = info["can_near_end_pos"]
        far_end = info["can_far_end_pos"]
        upright_abs_rew = info["can_axis_z_abs"]
        near_end_up_rew = torch.clamp(info["can_near_end_up_score"], min=0.0, max=1.0)

        tcp_to_near_end_dist = info["tcp_to_near_end_dist"]
        tcp_to_center_dist = info["tcp_to_center_dist"]
        reaching_rew = 1 - torch.tanh(8 * tcp_to_near_end_dist)
        is_can_grasped = info["is_can_grasped"]
        near_contact_rew = 1 - torch.tanh(12 * tcp_to_near_end_dist)
        near_grasp_rew = is_can_grasped.float() * near_contact_rew

        near_end_height = near_end[:, 2] - float(self._table_surface_z)
        far_end_height = far_end[:, 2] - float(self._table_surface_z)
        initial_end_height = float(self.can_radius)
        near_end_lift_gain = torch.clamp(near_end_height - initial_end_height, min=0.0)
        near_end_lift_rew = torch.clamp(
            near_end_lift_gain / float(self.can_half_length + self.can_radius), min=0.0, max=1.0
        )
        near_above_far_rew = torch.clamp(
            (near_end_height - far_end_height) / float(2.0 * self.can_half_length),
            min=0.0,
            max=1.0,
        )

        reward = 0.8 * reaching_rew
        reward = reward + 0.8 * near_grasp_rew
        reward = reward + 0.9 * near_end_lift_rew * is_can_grasped.float()
        reward = reward + 0.5 * near_above_far_rew * is_can_grasped.float()

        end_lift_gate = near_grasp_rew * (0.25 + 0.75 * near_end_lift_rew)
        reward = reward + 0.05 * upright_abs_rew
        reward = reward + 0.35 * near_end_up_rew * near_above_far_rew
        reward = reward + 1.4 * near_end_up_rew * end_lift_gate

        bottom_clearance = info["can_bottom_clearance"]
        clearance_error = torch.abs(bottom_clearance - float(self.can_bottom_clearance_target))
        lift_reward = 1 - torch.tanh(25 * clearance_error)
        lift_gate = end_lift_gate * near_end_up_rew
        reward = reward + lift_reward * lift_gate

        ready_to_hold = info["is_can_near_end_up"] & info["is_can_lifted"] & is_can_grasped
        reward = reward + 0.5 * ready_to_hold.float()

        qvel = self.agent.robot.get_qvel()[..., :-2]
        static_reward = 1 - torch.tanh(5 * torch.linalg.norm(qvel, axis=1))
        reward = reward + 0.5 * static_reward * ready_to_hold.float()

        reward[info["success"]] = 6.5
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: dict):
        max_reward = 6.5
        return self.compute_dense_reward(obs=obs, action=action, info=info) / max_reward


ENV_ID = "CanUprighting"


@register_env(ENV_ID, max_episode_steps=420, asset_download_ids=["ReplicaCAD"])
class CanUprightingEnv(CanUprightingBaseEnv):
    hold_steps = 50
    guide_force_limit_n = 12.0
    guide_exposure_limit_s = .12
    impact_force_limit_n = 18.0
    impact_exposure_limit_s = .025

    def __init__(self, *args, reconfiguration_freq=1, **kwargs):
        super().__init__(*args, reconfiguration_freq=reconfiguration_freq, **kwargs)

    def _load_scene(self, options):
        super()._load_scene(options)
        rng=self._batched_episode_rng
        requested=options.get('guide_stratum')
        strata=np.asarray(rng.randint(0,16) if requested is None else requested,dtype=int).reshape(-1)
        if len(strata)==1:strata=np.repeat(strata,self.num_envs)
        if len(strata)!=self.num_envs or np.any((strata<0)|(strata>15)):
            raise ValueError('guide_stratum must be scalar or num_envs values in 0..15')
        u=np.asarray(rng.uniform(0.,1.,size=(6,))).reshape(self.num_envs,6)
        params=[]
        for i,(body,s) in enumerate(zip(self.can._bodies,strata)):
            mass=.14+.12*u[i,0];mu=.85+.30*u[i,1]
            body.set_mass(float(mass))
            r,L=self.can_radius,2*self.can_half_length
            body.set_cmass_local_pose(sapien.Pose())
            body.set_inertia([mass*r*r/2,mass*(3*r*r+L*L)/12,mass*(3*r*r+L*L)/12])
            mat=sapien.physx.PhysxMaterial(float(mu),float(mu*.9),0.)
            for shape in body.collision_shapes:shape.set_physical_material(mat)
            theta=(s%8)*np.pi/4+(u[i,2]-.5)*np.deg2rad(20)
            stiffness=(430. if s<8 else 650.)+80*u[i,3]
            slope=.70+.20*u[i,4]
            depth=.032+.008*u[i,5]
            params.append([mass,mu,theta,stiffness,slope,depth])
        self._guide_params=np.array(params,dtype=np.float32);self._guide_strata=strata
        bx,by=self._offset_world(0.,0.)
        self.cradle_housing=self._build_box('cradle_housing',half_sizes=[.038,.040,.006],
            position=[bx,by,self.table_height-.006],color=[.18,.20,.23,1.],body_type='kinematic')

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx,options)
        n=self.num_envs;dev=self.device
        self.guide_params=torch.tensor(self._guide_params,device=dev)
        self.guide_stratum=torch.tensor(self._guide_strata,device=dev)
        self.guide_origin=self.can.pose.p.clone()
        self.guide_initial_q=self.can.pose.q.clone()
        R=quaternion_to_matrix(self.guide_initial_q)
        theta=self.guide_params[:,2]
        self.guide_direction=R[:,:2,0]*torch.cos(theta)[:,None]+R[:,:2,1]*torch.sin(theta)[:,None]
        self.guide_slope=self.guide_direction*self.guide_params[:,4,None]
        for name,dtype in [('released',torch.bool),('damaged',torch.bool),('ever_airborne',torch.bool),
                           ('guide_exposure',torch.float32),('impact_exposure',torch.float32),
                           ('hold_count',torch.int64),('guide_load',torch.float32),
                           ('guide_peak',torch.float32),('impact_load',torch.float32),
                           ('damage_reason',torch.int64)]:
            setattr(self,name,torch.zeros(n,dtype=dtype,device=dev))
        self.guide_force=torch.zeros((n,3),device=dev)
        self._metric_step=torch.full((n,),-1,dtype=torch.int64,device=dev)
        for rail,sign in [(self.roll_guard_l,1.),(self.roll_guard_r,-1.)]:
            p=self.guide_origin.clone();p[:,:2]+=sign*.075*R[:,:2,1];p[:,2]=self.table_height+.002
            rail.set_pose(Pose.create_from_pq(p,self.guide_initial_q))
        p=self.guide_origin.clone();p[:,:2]-=.026*R[:,:2,0];p[:,2]=self.table_height-.005
        self.cradle_housing.set_pose(Pose.create_from_pq(p,self.guide_initial_q))

    def _before_simulation_step(self):
        super()._before_simulation_step()
        if not hasattr(self,'released'):return
        if self.scene.gpu_sim_enabled:
            self.scene.px.gpu_fetch_rigid_dynamic_data()
        p=self.can.pose.p;v=self.can.linear_velocity
        delta=p-self.guide_origin;h=delta[:,2].clamp(min=0)
        err=delta[:,:2]-self.guide_slope*h[:,None]
        q=self.can.pose.q
        angle=2*torch.acos((q*self.guide_initial_q).sum(-1).abs().clamp(max=1.))
        leave=(h>=self.guide_params[:,5]) & (torch.linalg.vector_norm(err,dim=-1)<.009) & (angle<.32)
        self.released |= leave
        active=~self.released
        edot=v[:,:2]-self.guide_slope*v[:,2,None]*(delta[:,2]>0)[:,None]
        reaction=self.guide_params[:,3,None]*err+3.0*edot
        force=torch.cat([-reaction,(reaction*self.guide_slope).sum(-1,keepdim=True)*(delta[:,2]>0)[:,None]],-1)
        force*=active[:,None]
        R=quaternion_to_matrix(q);R0=quaternion_to_matrix(self.guide_initial_q)
        rot_error=.5*sum(torch.cross(R0[:,:,j],R[:,:,j],dim=-1) for j in range(3))
        torque=(-.65*rot_error-.025*self.can.angular_velocity)*active[:,None]
        load=torch.linalg.vector_norm(force,dim=-1)
        self.guide_load=load;self.guide_peak=torch.maximum(self.guide_peak,load)
        self.guide_force=force.clone()
        dt=1./self.sim_freq
        overstress=(load>self.guide_force_limit_n)|(active & (angle>.45))
        self.guide_exposure=torch.where(overstress,self.guide_exposure+dt,torch.zeros_like(load))
        guide_damage=self.guide_exposure>=self.guide_exposure_limit_s
        impact=torch.linalg.vector_norm(self.scene.get_pairwise_contact_forces(self.can,self.table_top),dim=-1)
        self.impact_load=impact
        hit=self.ever_airborne & (impact>self.impact_force_limit_n)
        self.impact_exposure=torch.where(hit,self.impact_exposure+dt,torch.zeros_like(load))
        impact_damage=self.impact_exposure>=self.impact_exposure_limit_s
        self.damage_reason |= guide_damage.long() | (impact_damage.long()*2)
        self.damaged |= guide_damage | impact_damage
        axis=R[:,2,0].abs()
        bottom=p[:,2]-self.can_half_length*axis-self.can_radius*torch.sqrt((1-axis**2).clamp(min=0))
        self.ever_airborne |= bottom>self.table_height+.018
        force=force*(60./load.clamp(min=60.))[:,None]
        if self.scene.gpu_sim_enabled:
            self.can.px.cuda_rigid_body_force.torch()[self.can._body_data_index,:3]=force
            self.can.px.cuda_rigid_body_torque.torch()[self.can._body_data_index,:3]=torque
            self.can.px.gpu_apply_rigid_dynamic_force()
            self.can.px.gpu_apply_rigid_dynamic_torque()
        else:
            for body,f,t in zip(self.can._bodies,force.cpu().numpy(),torque.cpu().numpy()):
                body.add_force_torque(f,t)

    def evaluate(self):
        info=super().evaluate()
        if not hasattr(self,'released'):return info
        fresh=(self._elapsed_steps!=self._metric_step)&(self._elapsed_steps>0)
        linear=torch.linalg.vector_norm(self.can.linear_velocity,dim=-1)
        angular=torch.linalg.vector_norm(self.can.angular_velocity,dim=-1)
        stable=info['success'] & self.released & ~self.damaged & (linear<.025) & (angular<.20)
        count=torch.where(stable,self.hold_count+1,torch.zeros_like(self.hold_count))
        self.hold_count=torch.where(fresh,count,self.hold_count)
        self._metric_step=self._elapsed_steps.clone()
        info.update(geometric_success=info['success'],success=(self.hold_count>=self.hold_steps)&~self.damaged,
            fail=self.damaged.clone(),damaged=self.damaged.clone(),released=self.released.clone(),
            hold_count=self.hold_count.clone(),guide_load_n=self.guide_load.clone(),guide_peak_n=self.guide_peak.clone(),
            guide_force=self.guide_force.clone(),guide_exposure_s=self.guide_exposure.clone(),
            impact_load_n=self.impact_load.clone(),damage_reason=self.damage_reason.clone(),
            guide_stratum=self.guide_stratum.clone(),guide_params=self.guide_params.clone(),
            can_linear_speed=linear,can_angular_speed=angular)
        return info
