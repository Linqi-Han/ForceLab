# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Portions adapted from ManiSkill (https://github.com/haosulab/ManiSkill), Apache-2.0 License.

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import sapien
import torch

from mani_skill import ASSET_DIR
from mani_skill.agents.robots import Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.scene_builder.replicacad import ReplicaCADSceneBuilder
from mani_skill.utils.structs.types import GPUMemoryConfig, SimConfig
from transforms3d.euler import euler2quat

_DEFAULT_SCENE = dict(
    build_config_idx=6,
    include_staging_scenes=True,
    table_xy=(0.28, -0.25),
    table_height=0.74,
    table_yaw=float(-math.pi / 2),
    table_top_half_xy=(0.55, 0.58),
    robot_init_qpos_noise=0.0,
)
_TABLE_WOOD_TEXTURE = Path(__file__).resolve().parents[1] / "assets" / "table_wood_texture.png"


class ForceLabTableBaseEnv(BaseEnv):

    SUPPORTED_ROBOTS = ["panda"]
    agent: Panda

    def __init__(self, *args, robot_uids: str = "panda", **kwargs):
        merged = dict(_DEFAULT_SCENE)
        merged.update(kwargs)
        if "robot_uids" in merged:
            robot_uids = str(merged.pop("robot_uids"))

        self.build_config_idx = int(merged.pop("build_config_idx"))
        self.include_staging_scenes = bool(merged.pop("include_staging_scenes"))
        self.table_xy = tuple(float(v) for v in merged.pop("table_xy"))
        self.table_height = float(merged.pop("table_height"))
        self.table_yaw = float(merged.pop("table_yaw"))
        thxy = merged.pop("table_top_half_xy")
        self.table_top_half_xy = (float(thxy[0]), float(thxy[1]))
        self.robot_init_qpos_noise = float(merged.pop("robot_init_qpos_noise"))
        self.room_scene_builder = ReplicaCADSceneBuilder(
            self,
            robot_init_qpos_noise=self.robot_init_qpos_noise,
            include_staging_scenes=self.include_staging_scenes,
        )
        super().__init__(*args, robot_uids=robot_uids, **merged)

    @property
    def _default_sim_config(self):
        return SimConfig(
            spacing=50,
            gpu_memory_config=GPUMemoryConfig(
                found_lost_pairs_capacity=2**25,
                max_rigid_patch_count=2**21,
                max_rigid_contact_count=2**23,
                collision_stack_size=2**23,
            ),
        )

    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at(
            eye=[1.75, -1.80, 1.35],
            target=[self.table_xy[0], self.table_xy[1], self.table_height - 0.05],
        )
        return [CameraConfig("base_camera", pose, 224, 224, 0.9, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at(
            eye=[1.75, -1.80, 1.35],
            target=[self.table_xy[0], self.table_xy[1], self.table_height - 0.05],
        )
        return CameraConfig("render_camera", pose, 1024, 768, 0.9, 0.01, 100)

    def _table_yaw_quat(self) -> Any:
        return euler2quat(0.0, 0.0, float(self.table_yaw))

    def _offset_world(self, lx: float, ly: float) -> tuple[float, float]:
        c = float(np.cos(self.table_yaw))
        s = float(np.sin(self.table_yaw))
        cx, cy = float(self.table_xy[0]), float(self.table_xy[1])
        return (cx + c * lx - s * ly, cy + s * lx + c * ly)

    def _load_agent(self, options: dict):
        rx, ry = self._offset_world(-0.47, 0.0)
        base_pose = sapien.Pose(
            p=[rx, ry, self.table_height], q=self._table_yaw_quat()
        )
        super()._load_agent(options, base_pose)

    def _build_box(
        self,
        name,
        half_sizes,
        position,
        color,
        *,
        body_type="static",
        quat: Any | None = None,
    ):
        pq = (
            sapien.Pose(p=position)
            if quat is None
            else sapien.Pose(p=position, q=quat)
        )
        return actors.build_box(
            self.scene,
            half_sizes=half_sizes,
            color=color,
            name=name,
            body_type=body_type,
            initial_pose=pq,
        )

    def _load_scene(self, options: dict):
        asset_root = Path(ASSET_DIR) / "scene_datasets" / "replica_cad_dataset"
        if not asset_root.exists():
            raise FileNotFoundError(
                "ReplicaCAD assets are not downloaded. Run:\n"
                f"  {sys.executable} -m mani_skill.utils.download_asset ReplicaCAD\n"
                f"Expected path: {asset_root}"
            )

        self.room_scene_builder.build([self.build_config_idx] * self.num_envs)

        x, y = self.table_xy
        q_yaw = self._table_yaw_quat()
        hx, hy = self.table_top_half_xy
        top_half = [hx, hy, 0.035]
        top_z = self.table_height - top_half[2]
        table_builder = self.scene.create_actor_builder()
        table_builder.add_box_collision(half_size=top_half)
        table_material = sapien.render.RenderMaterial(base_color=[0.50, 0.30, 0.13, 1.0])
        if _TABLE_WOOD_TEXTURE.is_file():
            table_material.set_base_color_texture(
                sapien.render.RenderTexture2D(str(_TABLE_WOOD_TEXTURE))
            )
            table_material.set_roughness(0.72)
            table_material.set_specular(0.20)
        table_builder.add_box_visual(half_size=top_half, material=table_material)
        table_builder.set_initial_pose(sapien.Pose(p=[x, y, top_z], q=q_yaw))
        self.table_top = table_builder.build_static(name="wooden_tabletop")
        leg_color = [0.34, 0.20, 0.10, 1.0]
        leg_material = sapien.render.RenderMaterial(base_color=leg_color)
        if _TABLE_WOOD_TEXTURE.is_file():
            leg_material.set_base_color_texture(
                sapien.render.RenderTexture2D(str(_TABLE_WOOD_TEXTURE))
            )
            leg_material.set_roughness(0.78)
            leg_material.set_specular(0.16)
        leg_half = [0.035, 0.035, self.table_height / 2]
        inset = 0.10
        leg_lx = max(hx - inset, 0.05)
        leg_ly = max(hy - inset, 0.05)
        for i, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
            dx, dy = sx * leg_lx, sy * leg_ly
            wx, wy = self._offset_world(dx, dy)
            leg_builder = self.scene.create_actor_builder()
            leg_builder.add_box_collision(half_size=leg_half)
            leg_builder.add_box_visual(half_size=leg_half, material=leg_material)
            leg_builder.set_initial_pose(
                sapien.Pose(p=[wx, wy, self.table_height / 2], q=q_yaw)
            )
            leg_builder.build_static(name=f"table_leg_{i}")

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            qpos = np.array(
                [
                    0.0,
                    np.pi / 8,
                    0.0,
                    -np.pi * 5 / 8,
                    0.0,
                    np.pi * 3 / 4,
                    np.pi / 4,
                    0.04,
                    0.04,
                ]
            )
            if self.robot_init_qpos_noise > 0:
                b = len(env_idx)
                qpos = (
                    self._episode_rng.normal(0, self.robot_init_qpos_noise, (b, len(qpos)))
                    + qpos
                )
                qpos[:, -2:] = 0.04
            self.agent.reset(qpos)
            rx, ry = self._offset_world(-0.47, 0.0)
            self.agent.robot.set_pose(
                sapien.Pose(
                    p=[rx, ry, self.table_height],
                    q=self._table_yaw_quat(),
                )
            )

    def _get_obs_extra(self, info: dict):
        return dict(tcp_pose=self.agent.tcp_pose.raw_pose)

    def evaluate(self):
        return {"success": self.agent.is_static(0.2)}

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return info["success"].float()

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs, action, info)
