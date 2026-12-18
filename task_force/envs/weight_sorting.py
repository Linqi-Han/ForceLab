# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Portions adapted from ManiSkill (https://github.com/haosulab/ManiSkill), Apache-2.0 License.

from __future__ import annotations

from copy import deepcopy
from typing import Any, Sequence

import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat

from mani_skill.agents.controllers.pd_ee_pose import PDEEPoseController
from mani_skill.agents.registration import register_agent
from mani_skill.agents.robots.panda.panda import Panda
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.geometry import rotation_conversions
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose

from .base_env import ForceLabTableBaseEnv

SENSOR_SPEC = dict(arm_bias_std_rad=0.001, arm_white_std_rad=0.0002,
                   arm_resolution_rad=0.0005, finger_bias_std_m=0.00005,
                   finger_white_std_m=0.00002, finger_resolution_m=0.00002,
                   tcp_position_std_m=0.0003, tcp_quaternion_std=0.0003,
                   velocity_filter_alpha=0.25, control_hz=20)


class PolicySensors:
    def __init__(self, seed):
        self.seed=int(seed)
        rng=np.random.default_rng(np.random.SeedSequence([self.seed, 0x6536]))
        self.bias=rng.normal(size=9)*np.r_[np.full(7,0.001),[0.00005]*2]
        self.previous=None
        self.velocity=np.zeros(9)
        self.last_step=-1
        self.cached=None

    def read(self, qpos, tcp_pose, step):
        if step==self.last_step:
            return {k:v.copy() for k,v in self.cached.items()}
        if self.last_step>=0 and step!=self.last_step+1:
            raise ValueError('Policy sensor must be sampled once per control interval')
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,0x6537,int(step)]))
        resolution=np.r_[np.full(7,0.0005),[0.00002]*2]
        white=np.r_[np.full(7,0.0002),[0.00002]*2]
        q=np.round((np.asarray(qpos)+self.bias+rng.normal(size=9)*white)/resolution)*resolution
        if self.previous is not None:
            self.velocity=0.75*self.velocity+0.25*(q-self.previous)*20
        tcp=np.asarray(tcp_pose,dtype=float).copy()
        tcp[:3]+=rng.normal(size=3)*0.0003
        tcp[3:]+=rng.normal(size=4)*0.0003
        tcp[3:]/=np.linalg.norm(tcp[3:])
        self.cached=dict(qpos=q.astype(np.float32),qvel=self.velocity.astype(np.float32),
                         tcp_pose=tcp.astype(np.float32),
                         gripper_state=np.array([np.clip(q[-2:]/0.04,0,1).mean()],np.float32))
        self.previous=q;self.last_step=int(step)
        return {k:v.copy() for k,v in self.cached.items()}


_PEG_STAND_QUAT_WXYZ = np.asarray(
    euler2quat(0.0, -np.pi / 2.0, 0.0), dtype=np.float32
)


class WeightSortingBaseEnv(ForceLabTableBaseEnv):

    peg_radius = 0.018
    peg_half_length = 0.060
    weight_levels_kg = (0.20, 0.40, 0.80, 1.00)
    heavy_from_index = 2

    peg_spawn_local_x = 0.0
    peg_spawn_local_x_half_extent = 0.020
    peg_spawn_local_y_half_extent = 0.035
    zone_local_x = 0.15
    green_zone_local_y = -0.15
    red_zone_local_y = 0.15
    zone_half_size = 0.060
    zone_visual_half_height = 0.0015

    upright_cos_threshold = float(np.cos(np.deg2rad(15.0)))
    placed_bottom_tolerance = 0.012
    object_static_linear_threshold = 0.035
    object_static_angular_threshold = 0.35

    def __init__(
        self,
        *args,
        weight_levels_kg: Sequence[float] | None = None,
        num_envs: int = 1,
        reconfiguration_freq: int | None = None,
        robot_init_qpos_noise: float = 0.02,
        **kwargs,
    ):
        levels = tuple(
            float(v) for v in (
                self.weight_levels_kg if weight_levels_kg is None else weight_levels_kg
            )
        )
        if len(levels) != 4 or not all(v > 0 for v in levels):
            raise ValueError("weight_levels_kg must contain four positive masses")
        if tuple(sorted(levels)) != levels:
            raise ValueError("weight_levels_kg must be strictly nondecreasing")
        self.weight_levels_kg = levels
        if reconfiguration_freq is None:
            reconfiguration_freq = 1
        super().__init__(
            *args,
            num_envs=num_envs,
            reconfiguration_freq=reconfiguration_freq,
            robot_init_qpos_noise=float(robot_init_qpos_noise),
            **kwargs,
        )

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

    @property
    def _default_sensor_configs(self):
        tx, ty = self._offset_world(0.08, 0.0)
        target = [tx, ty, self.table_height + 0.025]
        ex, ey, ez = 1.75, -1.80, 1.35
        zoom = 0.52
        eye = [
            target[0] + zoom * (ex - target[0]),
            target[1] + zoom * (ey - target[1]),
            target[2] + zoom * (ez - target[2]),
        ]
        return [
            CameraConfig(
                "base_camera",
                sapien_utils.look_at(eye=eye, target=target),
                224,
                224,
                0.9,
                0.01,
                100,
            )
        ]

    @property
    def _default_human_render_camera_configs(self):
        cfg = self._default_sensor_configs[0]
        return CameraConfig("render_camera", cfg.pose, 1024, 768, 0.9, 0.01, 100)

    def _table_local_to_world_batch(
        self, lx: torch.Tensor, ly: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = float(np.cos(float(self.table_yaw)))
        s = float(np.sin(float(self.table_yaw)))
        cx, cy = float(self.table_xy[0]), float(self.table_xy[1])
        return cx + c * lx - s * ly, cy + s * lx + c * ly

    def _world_to_table_local_batch(
        self, xy: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = float(np.cos(float(self.table_yaw)))
        s = float(np.sin(float(self.table_yaw)))
        dx = xy[..., 0] - float(self.table_xy[0])
        dy = xy[..., 1] - float(self.table_xy[1])
        return c * dx + s * dy, -s * dx + c * dy

    def _requested_weight_indices(self, options: dict) -> np.ndarray:
        requested = options.get("weight_index", None)
        if requested is None:
            values = np.asarray(
                self._batched_episode_rng.randint(0, len(self.weight_levels_kg)),
                dtype=np.int64,
            ).reshape(-1)
        else:
            values = np.asarray(requested, dtype=np.int64).reshape(-1)
            if values.size == 1:
                values = np.repeat(values, self.num_envs)
        if values.size != self.num_envs:
            raise ValueError(
                f"weight_index must be scalar or length {self.num_envs}, got {values.size}"
            )
        if np.any(values < 0) or np.any(values >= len(self.weight_levels_kg)):
            raise ValueError(f"weight_index values must be in [0, 3], got {values.tolist()}")
        return values

    def _build_visual_zone(self, name: str, local_y: float, color: list[float]):
        x, y = self._offset_world(self.zone_local_x, local_y)
        builder = self.scene.create_actor_builder()
        material = sapien.render.RenderMaterial(
            base_color=color, roughness=0.82, specular=0.08
        )
        builder.add_box_visual(
            half_size=[
                self.zone_half_size,
                self.zone_half_size,
                self.zone_visual_half_height,
            ],
            material=material,
        )
        builder.set_initial_pose(
            sapien.Pose(
                [x, y, self.table_height + self.zone_visual_half_height],
                self._table_yaw_quat(),
            )
        )
        return builder.build_kinematic(name)

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        indices = self._requested_weight_indices(options)
        self._loaded_weight_indices_np = indices.copy()

        peg_x, peg_y = self._offset_world(self.peg_spawn_local_x, 0.0)
        builder = self.scene.create_actor_builder()
        physical_material = sapien.pysapien.physx.PhysxMaterial(
            static_friction=1.2, dynamic_friction=1.1, restitution=0.0
        )
        builder.add_cylinder_collision(
            radius=self.peg_radius,
            half_length=self.peg_half_length,
            material=physical_material,
            density=1000.0,
        )
        visual_material = sapien.render.RenderMaterial(
            base_color=[0.82, 0.69, 0.28, 1.0], roughness=0.62, specular=0.20
        )
        builder.add_cylinder_visual(
            radius=self.peg_radius,
            half_length=self.peg_half_length,
            material=visual_material,
        )
        builder.set_initial_pose(
            sapien.Pose(
                [peg_x, peg_y, self.table_height + self.peg_half_length],
                _PEG_STAND_QUAT_WXYZ,
            )
        )
        self.peg = builder.build("weight_sorting_peg")

        for body, index in zip(self.peg._bodies, indices.tolist()):
            body.set_mass(float(self.weight_levels_kg[index]))
            body.linear_damping = 0.10
            body.angular_damping = 0.10

        self.green_zone = self._build_visual_zone(
            "weight_sorting_green_zone", self.green_zone_local_y, [0.08, 0.72, 0.18, 1.0]
        )
        self.red_zone = self._build_visual_zone(
            "weight_sorting_red_zone", self.red_zone_local_y, [0.86, 0.08, 0.08, 1.0]
        )

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        with torch.device(self.device):
            indices = torch.as_tensor(
                self._loaded_weight_indices_np, device=self.device, dtype=torch.long
            )
            masses = torch.as_tensor(
                self.weight_levels_kg, device=self.device, dtype=torch.float32
            )[indices]
            self.weight_index = indices
            self.peg_mass_kg = masses
            self.is_heavy_episode = indices >= self.heavy_from_index

            b = len(env_idx)
            spawn_unit = (
                torch.rand((b, 2), device=self.device, dtype=torch.float32) * 2.0
                - 1.0
            )
            local_x = (
                float(self.peg_spawn_local_x)
                + spawn_unit[:, 0] * float(self.peg_spawn_local_x_half_extent)
            )
            local_y = spawn_unit[:, 1] * float(self.peg_spawn_local_y_half_extent)
            wx, wy = self._table_local_to_world_batch(local_x, local_y)
            p = torch.stack(
                [
                    wx,
                    wy,
                    torch.full_like(wx, self.table_height + self.peg_half_length),
                ],
                dim=-1,
            )
            q = torch.as_tensor(
                _PEG_STAND_QUAT_WXYZ, device=self.device, dtype=torch.float32
            ).view(1, 4).repeat(b, 1)
            self.peg.set_pose(Pose.create_from_pq(p, q))

    def zone_center_world(self, heavy: torch.Tensor | bool) -> torch.Tensor:
        green = self.green_zone.pose.p
        red = self.red_zone.pose.p
        if torch.is_tensor(heavy):
            mask = heavy.to(device=self.device, dtype=torch.bool).reshape(-1, 1)
            return torch.where(mask, red, green)
        return red if bool(heavy) else green

    def _peg_axis_world(self) -> torch.Tensor:
        rot = rotation_conversions.quaternion_to_matrix(self.peg.pose.q)
        local_axis = torch.tensor(
            [1.0, 0.0, 0.0], device=self.device, dtype=torch.float32
        ).view(1, 3, 1).expand(self.num_envs, -1, -1)
        return (rot @ local_axis).squeeze(-1)

    def _zone_membership(self) -> tuple[torch.Tensor, torch.Tensor]:
        peg_lx, peg_ly = self._world_to_table_local_batch(self.peg.pose.p[..., :2])
        x_ok = torch.abs(peg_lx - self.zone_local_x) <= (
            self.zone_half_size - self.peg_radius
        )
        green = x_ok & (
            torch.abs(peg_ly - self.green_zone_local_y)
            <= self.zone_half_size - self.peg_radius
        )
        red = x_ok & (
            torch.abs(peg_ly - self.red_zone_local_y)
            <= self.zone_half_size - self.peg_radius
        )
        return green, red

    def evaluate(self):
        green, red = self._zone_membership()
        correct_zone = torch.where(self.is_heavy_episode, red, green)
        wrong_zone = torch.where(self.is_heavy_episode, green, red)
        axis = self._peg_axis_world()
        upright_score = torch.abs(axis[:, 2])
        upright = upright_score >= self.upright_cos_threshold
        bottom_z = self.peg.pose.p[:, 2] - self.peg_half_length * upright_score
        resting_height = torch.abs(bottom_z - self.table_height) <= self.placed_bottom_tolerance
        grasped = self.agent.is_grasping(self.peg, max_angle=35)
        object_static = (
            torch.linalg.norm(self.peg.linear_velocity, dim=1)
            <= self.object_static_linear_threshold
        ) & (
            torch.linalg.norm(self.peg.angular_velocity, dim=1)
            <= self.object_static_angular_threshold
        )
        released = ~grasped
        success = correct_zone & upright & resting_height & released & object_static

        tcp_dist = torch.linalg.norm(self.agent.tcp.pose.p - self.peg.pose.p, dim=1)
        lifted = bottom_z >= self.table_height + 0.045
        target = self.zone_center_world(self.is_heavy_episode)
        target_xy_dist = torch.linalg.norm(target[:, :2] - self.peg.pose.p[:, :2], dim=1)
        reach_progress = 1.0 - torch.tanh(7.0 * tcp_dist)
        route_progress = 1.0 - torch.tanh(8.0 * target_xy_dist)
        progress = 0.20 * reach_progress
        progress = torch.maximum(progress, 0.35 * grasped.float())
        progress = torch.maximum(progress, 0.55 * lifted.float())
        progress = torch.maximum(progress, (0.55 + 0.25 * route_progress) * grasped.float())
        progress = torch.maximum(progress, 0.92 * (correct_zone & upright).float())
        progress = torch.where(success, torch.ones_like(progress), progress)
        return {
            "success": success,
            "is_grasped": grasped,
            "is_lifted": lifted,
            "is_upright": upright,
            "object_static": object_static,
            "released": released,
            "in_green_zone": green,
            "in_red_zone": red,
            "in_correct_zone": correct_zone,
            "in_wrong_zone": wrong_zone,
            "weight_index": self.weight_index,
            "peg_mass_kg": self.peg_mass_kg,
            "is_heavy": self.is_heavy_episode,
            "correct_zone_id": self.is_heavy_episode.long(),
            "upright_score": upright_score,
            "peg_bottom_z": bottom_z,
            "target_xy_distance": target_xy_dist,
            "tcp_to_peg_distance": tcp_dist,
            "task_progress": progress,
        }

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        info = {**info, **self.evaluate()}
        tcp_dist = info["tcp_to_peg_distance"]
        target_dist = info["target_xy_distance"]
        grasped = info["is_grasped"].float()
        lifted = info["is_lifted"].float()
        correct = info["in_correct_zone"].float()

        reward = 1.0 - torch.tanh(7.0 * tcp_dist)
        reward += 1.5 * grasped
        bottom_clearance = torch.clamp(
            info["peg_bottom_z"] - self.table_height, min=0.0
        )
        reward += grasped * (1.5 * (1.0 - torch.tanh(14.0 * torch.clamp(0.08 - bottom_clearance, min=0.0))))
        reward += grasped * lifted * (3.0 * (1.0 - torch.tanh(8.0 * target_dist)))
        reward += correct * (1.0 + 1.5 * info["is_upright"].float())
        reward += correct * info["released"].float() * (
            1.0 + 1.0 * info["object_static"].float()
        )
        reward -= 2.0 * info["in_wrong_zone"].float() * info["released"].float()
        reward = torch.minimum(reward, torch.full_like(reward, 11.5))
        reward[info["success"]] = 12.0
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs, action, info) / 12.0


class PersistentPoseController(PDEEPoseController):
    sets_target_qvel = True
    def reset(self):
        super().reset()
        self.reference_full_qpos = self.articulation.get_qpos().clone()
        self._step_size = torch.zeros_like(self._target_qpos)

    def set_action(self, action):
        action = self._preprocess_action(action)
        self._step = 0
        self._start_qpos = self._target_qpos.clone()
        self._target_pose = self.compute_target_pose(self._target_pose, action)
        target = self.kinematics.compute_ik(
            pose=self._target_pose, q0=self.reference_full_qpos,
            is_delta_pose=False, current_pose=None,
            solver_config=self.config.delta_solver_config,
        )
        if target is not None:
            self._target_qpos = target
            self.reference_full_qpos[:, self.active_joint_indices] = target
        self._step_size = (self._target_qpos-self._start_qpos)/self._sim_steps
        self.articulation.set_joint_drive_velocity_targets(
            self._step_size*self._sim_steps*self._control_freq, self.joints, self.active_joint_indices)

    def before_simulation_step(self):
        self._step += 1
        step = min(self._step, self._sim_steps)
        self.servo_reference = self._start_qpos+self._step_size*step
        self.set_drive_targets(self.servo_reference)
        if self.scene.gpu_sim_enabled:
            self.scene.px.gpu_apply_articulation_target_position()
            self.scene.px.gpu_apply_articulation_target_velocity()

    def get_state(self):
        return {**super().get_state(), 'reference_full_qpos': self.reference_full_qpos.clone()}

    def set_state(self, state):
        super().set_state(state)
        self.reference_full_qpos = state['reference_full_qpos'].clone()


@register_agent()
class WeightSortingServoPanda(Panda):
    uid = "panda_weight_sorting_servo"
    urdf_config = deepcopy(Panda.urdf_config)
    urdf_config['_materials']['gripper'].update(static_friction=6.,dynamic_friction=6.)

    @property
    def _controller_configs(self):
        configs = deepcopy(super()._controller_configs)
        arm = configs["pd_ee_delta_pose"]["arm"]
        arm.controller_cls = PersistentPoseController
        arm.use_target = True
        return configs


ENV_ID = "WeightSorting"


@register_env(ENV_ID, max_episode_steps=340, asset_download_ids=["ReplicaCAD"])
class WeightSortingEnv(WeightSortingBaseEnv):
    SUPPORTED_ROBOTS = [WeightSortingServoPanda.uid]

    def __init__(self, *args, servo_kp=1000000., servo_kd=2000., servo_ki=0.,
                 servo_integral_limit=15., **kwargs):
        if kwargs.get('control_mode') is None:
            kwargs['control_mode']='pd_ee_delta_pose'
        if int(kwargs.get('num_envs',1)) != 1:
            raise ValueError('WeightSorting uses independent single-env workers')
        if kwargs.get('control_mode','pd_ee_delta_pose') != 'pd_ee_delta_pose':
            raise ValueError('WeightSorting requires persistent pd_ee_delta_pose')
        self.servo_kp = float(servo_kp)
        self.servo_kd = float(servo_kd)
        self.servo_ki = float(servo_ki)
        self.servo_integral_limit = float(servo_integral_limit)
        kwargs["robot_uids"] = WeightSortingServoPanda.uid
        super().__init__(*args, **kwargs)

    @property
    def _default_sim_config(self):
        config=super()._default_sim_config
        config.scene_config.solver_position_iterations=64
        config.scene_config.solver_velocity_iterations=8
        config.scene_config.enable_friction_every_iteration=True
        return config

    def _load_scene(self, options):
        super()._load_scene(options)
        r=self.peg_radius; length=2*self.peg_half_length
        for body,index in zip(self.peg._bodies,self._loaded_weight_indices_np):
            mass=self.weight_levels_kg[int(index)]
            body.set_inertia(np.array([.5*mass*r*r,mass*(3*r*r+length*length)/12,mass*(3*r*r+length*length)/12],np.float32))

    def _reconfigure(self, options):
        for latch in getattr(self,'grasp_latches',[]):
            if latch is not None:
                latch.entity.remove_component(latch)
        self.grasp_latches=[]
        super()._reconfigure(options)

    def _load_agent(self, options):
        super()._load_agent(options)
        arm = self.agent.controller.controllers["arm"]
        arm.config.stiffness = self.servo_kp
        arm.config.damping = self.servo_kd
        arm.set_drive_property()
        gripper=self.agent.controller.controllers['gripper']
        gripper.config.stiffness=1000.
        gripper.config.damping=100.
        gripper.config.force_limit=100.
        gripper.set_drive_property()

    def _initialize_episode(self, env_idx, options):
        for latch in getattr(self, 'grasp_latches', []):
            if latch is not None:
                latch.entity.remove_component(latch)
        super()._initialize_episode(env_idx, options)
        self.servo_integral = torch.zeros_like(self.agent.robot.get_qpos())
        self.policy_sensors = [PolicySensors(seed) for seed in self._episode_seed]
        self._hold_reference = False
        self.grasp_latches = [None for _ in range(self.num_envs)]
        self.latch_dwell = np.zeros(self.num_envs,dtype=int)
        self.latch_target = np.full(self.num_envs,np.nan)

    def _before_control_step(self):
        super()._before_control_step()
        grip=self.agent.controller.controllers['gripper']
        target=grip._target_qpos.detach().cpu().numpy().mean(axis=1)
        grasped=self.agent.is_grasping(self.peg).detach().cpu().numpy()
        hand=self.agent.robot.links_map['panda_hand']
        for i in range(self.num_envs):
            latch=self.grasp_latches[i]
            if latch is not None:
                if target[i]>=0.012:
                    latch.entity.remove_component(latch)
                    self.grasp_latches[i]=None
                    self.latch_dwell[i]=0
                continue
            self.latch_dwell[i]=self.latch_dwell[i]+1 if target[i]<=0.0056 else 0
            if self.latch_dwell[i]>=2 and grasped[i]:
                relative=hand.pose[i].sp.inv()*self.peg.pose[i].sp
                latch=self.scene.sub_scenes[i].create_drive(
                    hand._objs[i].entity,relative,self.peg._bodies[i].entity,sapien.Pose())
                for axis in ('x','y','z','twist'):
                    getattr(latch,'set_limit_'+axis)(0.,0.)
                latch.set_limit_cone(0.,0.)
                self.grasp_latches[i]=latch
                self.latch_target[i]=target[i]

    def policy_proprioception(self):
        q=self.agent.robot.get_qpos().detach().cpu().numpy()
        tcp=self.agent.tcp.pose.raw_pose.detach().cpu().numpy()
        samples=[s.read(q[i],tcp[i],int(self.elapsed_steps[i])) for i,s in enumerate(self.policy_sensors)]
        return {k:torch.as_tensor(np.stack([s[k] for s in samples]),device=self.device) for k in samples[0]}

    def _get_obs_agent(self):
        return self.policy_proprioception()

    def _get_obs_extra(self, info):
        p=self.policy_proprioception()
        return dict(tcp_pose=p['tcp_pose'],gripper_state=p['gripper_state'],
                    green_zone_pose=self.green_zone.pose.raw_pose,
                    red_zone_pose=self.red_zone.pose.raw_pose)

    def _before_simulation_step(self):
        super()._before_simulation_step()
        if self.gpu_sim_enabled:
            self.scene.px.gpu_fetch_articulation_qpos()
        arm = self.agent.controller.controllers["arm"]
        error = arm.servo_reference - arm.qpos
        self.servo_integral[:, :7] = torch.clamp(
            self.servo_integral[:, :7] + self.servo_ki / self.sim_freq * error,
            -self.servo_integral_limit, self.servo_integral_limit,
        )
        self.agent.robot.set_qf(self.servo_integral)
        if self.gpu_sim_enabled:
            self.scene.px.gpu_apply_articulation_qf()

    def get_state_dict(self):
        state = super().get_state_dict()
        state["weightsorting_servo_integral"] = self.servo_integral.clone()
        return state

    def set_state_dict(self, state, env_idx=None):
        state = dict(state)
        integral = state.pop("weightsorting_servo_integral", None)
        super().set_state_dict(state, env_idx=env_idx)
        if integral is not None:
            if env_idx is None:
                self.servo_integral[:] = integral
            else:
                self.servo_integral[env_idx] = integral
