from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_DC_DIR = _Path(__file__).resolve().parent
_REPO_ROOT = _DC_DIR.parents[1]
_UTILS_DIR = _DC_DIR / "utils"
for _p in (_REPO_ROOT, _REPO_ROOT / "ManiSkill", _UTILS_DIR):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from typing import Any

import numpy as np
from PIL import Image
import sapien
import torch
from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
from mani_skill.trajectory.utils.actions.conversion import delta_pose_to_pd_ee_delta
from planning_pd_ee_delta_pose import adapt_action_provider
from trajectory_recorder import (
    arr,
    atomic_json,
    bool_scalar,
    capture_control_step_wrench_sources,
    sapien_pose,
    scalar,
)

ROOT = Path(__file__).resolve().parents[2]
ENV_ID = "CurvedSurfaceErasing"
TASK = "curved_surface_erasing"

STAGE_IDS = {
    "plan_pregrasp": 0,
    "plan_grasp": 1,
    "close_gripper": 2,
    "plan_lift": 3,
    "plan_precontact": 4,
    "plan_contact": 5,
    "seek_force": 6,
    "wipe": 7,
    "plan_final_lift": 8,
    "settle": 9,
}


@dataclass(frozen=True)
class CurvedSurfacePlanningConfig:
    gripper_hold_command: float = -0.45
    precontact_lift_m: float = 0.038
    initial_contact_lift_m: float = 0.026
    minimum_contact_lift_m: float = -0.012
    force_seek_step_m: float = 0.00015
    force_seek_medium_step_m: float = 0.00025
    force_seek_fast_step_m: float = 0.00035
    force_seek_fast_below_n: float = 0.5
    force_seek_medium_below_n: float = 2.2
    force_seek_retract_step_m: float = 0.0004
    force_seek_low_n: float = 4.6
    force_seek_high_n: float = 6.2
    force_seek_filter_slack_n: float = 1.0
    wipe_endpoint_margin_m: float = 0.002
    wipe_end_margin_m: float = 0.010
    wipe_resample_steps: int = 200
    max_wipe_passes: int = 3
    force_filter_alpha: float = 0.55
    pre_wipe_stable_steps: int = 1
    max_force_seek_steps: int = 110
    final_lift_m: float = 0.065
    final_settle_steps: int = 12
    joint_vel_scale: float = 1.5
    joint_acc_scale: float = 1.5


class CurvedSurfaceErasingExpert:

    def __init__(
        self,
        env: Any,
        config: CurvedSurfacePlanningConfig,
        *,
        feedback: bool = True,
        fixed_lift: float = 0.008,
    ):
        self.env = env
        self.config = config
        self.feedback = feedback
        self.fixed_lift = fixed_lift
        self.initialized = False
        self.planner: PandaArmMotionPlanningSolver | None = None
        self.stage = "plan_precontact"
        self.queue: list[np.ndarray] = []
        self.dwell = 0
        self.tcp_to_eraser: sapien.Pose | None = None
        self.eraser_q: np.ndarray | None = None
        self.contact_lift = config.initial_contact_lift_m
        self.filtered_force: float | None = None
        self.previous_force = 0.0
        self.force_stable_count = 0
        self.force_seek_steps = 0
        self.wipe_passes = 0
        self.wipe_index = 0.0
        self.wipe_start_xy: np.ndarray | None = None
        self.wipe_end_xy: np.ndarray | None = None
        self.wipe_path_xy: np.ndarray | None = None
        self.stage_trace: list[int] = []
        self.world = np.zeros(6)
        self.baseline: np.ndarray | None = None
        self.measured = 0.0
        self.zeros: list[np.ndarray] = []
        self.scrub_step = 0

    def _initialize(self, b: Any) -> None:
        self.planner = PandaArmMotionPlanningSolver(
            self.env,
            debug=False,
            vis=False,
            base_pose=sapien_pose(b.agent.robot.pose),
            visualize_target_grasp_pose=False,
            print_env_info=False,
            joint_vel_limits=self.config.joint_vel_scale,
            joint_acc_limits=self.config.joint_acc_scale,
        )
        self.planner.gripper_state = self.config.gripper_hold_command
        self.tcp_to_eraser = sapien_pose(b.agent.tcp.pose).inv() * sapien_pose(b.eraser.pose)
        self.eraser_q = arr(b._eraser_world_quat_batch(1, b.device))[0]
        self._compute_wipe_endpoints(b)
        self.stage = "plan_precontact"
        self._queue_eraser_target(b, self.wipe_start_xy, self.config.precontact_lift_m, "precontact")
        self.initialized = True

    def _queue_pose(self, target: sapien.Pose, label: str, gripper: float) -> None:
        assert self.planner is not None
        self.planner.gripper_state = gripper
        result = self.planner.move_to_pose_with_screw(target, dry_run=True)
        if result == -1:
            result = self.planner.move_to_pose_with_RRTConnect(target, dry_run=True)
        if result == -1:
            raise RuntimeError(f"MPlib failed to plan CurvedSurfaceErasing {label}")
        positions = np.asarray(result["position"], dtype=np.float32)
        if positions.ndim != 2 or positions.shape[1] != 7:
            raise RuntimeError(f"Unexpected MPlib path shape: {positions.shape}")
        if label in {"precontact", "final_lift"} and len(positions) > 2:
            indices = list(range(0, len(positions), 3))
            if indices[-1] != len(positions) - 1:
                indices.append(len(positions) - 1)
            positions = positions[indices]
        self.queue = [row.copy() for row in positions]

    def _hold_action(self, base_env: Any, gripper: float | None = None) -> np.ndarray:
        assert self.planner is not None
        arm = base_env.agent.robot.get_qpos()[0, :7].detach().cpu().numpy().astype(np.float32)
        value = self.planner.gripper_state if gripper is None else gripper
        return np.concatenate([arm, np.asarray([value], dtype=np.float32)])[None, :]

    def _queued_action(self) -> np.ndarray:
        assert self.planner is not None and self.queue
        arm = self.queue.pop(0)
        return np.concatenate(
            [arm, np.asarray([self.planner.gripper_state], dtype=np.float32)]
        )[None, :]

    def _tcp_target_for_eraser(self, target_eraser: sapien.Pose) -> sapien.Pose:
        assert self.tcp_to_eraser is not None
        return target_eraser * self.tcp_to_eraser.inv()

    def _eraser_target_pose(self, base_env: Any, xy: np.ndarray, lift: float) -> sapien.Pose:
        assert self.eraser_q is not None
        surface = sapien_pose(base_env.curved_surface.pose)
        yaw = float(base_env._surface_world_yaw())
        c, s = float(np.cos(yaw)), float(np.sin(yaw))
        dx, dy = float(xy[0] - surface.p[0]), float(xy[1] - surface.p[1])
        local_x = c * dx + s * dy
        local_y = -s * dx + c * dy
        phi = float(
            np.clip(
                np.arcsin(np.clip(local_y / float(base_env.surface_radius), -0.95, 0.95)),
                -base_env._surface_max_phi(),
                base_env._surface_max_phi(),
            )
        )
        surface_y = float(base_env.surface_radius) * np.sin(phi)
        surface_z = (
            float(base_env._surface_edge_z())
            + float(base_env.surface_radius) * (np.cos(phi) - np.cos(base_env._surface_max_phi()))
        )
        normal_y, normal_z = -np.sin(phi), np.cos(phi)
        target_local_y = surface_y + float(lift) * normal_y
        target = np.asarray(
            [
                surface.p[0] + c * local_x - s * target_local_y,
                surface.p[1] + s * local_x + c * target_local_y,
                surface.p[2] + surface_z + float(base_env.eraser_half_size[2]) + float(lift) * normal_z,
            ],
            dtype=np.float64,
        )
        return sapien.Pose(target, self.eraser_q)

    def _queue_eraser_target(self, base_env: Any, xy: np.ndarray, lift: float, label: str) -> None:
        target = self._tcp_target_for_eraser(self._eraser_target_pose(base_env, xy, lift))
        self._queue_pose(target, label, self.config.gripper_hold_command)

    def _compute_wipe_endpoints(self, base_env: Any) -> None:
        marks = base_env.mark_local_xy[0].detach().cpu().numpy()
        marks = marks[np.argsort(marks[:, 1])]
        arc_low = max(
            -float(base_env.surface_half_arc),
            float(marks[0, 1] - self.config.wipe_endpoint_margin_m),
        )
        arc_high = min(
            float(base_env.surface_half_arc),
            float(marks[-1, 1] + self.config.wipe_end_margin_m),
        )
        local_path = np.vstack([[marks[0, 0], arc_low], marks, [marks[-1, 0], arc_high]]).astype(np.float32)
        surface = sapien_pose(base_env.curved_surface.pose)
        yaw = float(base_env._surface_world_yaw())
        c, s = float(np.cos(yaw)), float(np.sin(yaw))
        phi = local_path[:, 1] / float(base_env.surface_radius)
        local_y = float(base_env.surface_radius) * np.sin(phi)
        world_x = surface.p[0] + c * local_path[:, 0] - s * local_y
        world_y = surface.p[1] + s * local_path[:, 0] + c * local_y
        self.wipe_path_xy = np.stack([world_x, world_y], axis=1)
        self.wipe_start_xy = self.wipe_path_xy[0].copy()
        self.wipe_end_xy = self.wipe_path_xy[-1].copy()

    def _online_target_action(self, b: Any, target: sapien.Pose) -> np.ndarray:
        current = sapien_pose(b.agent.tcp.pose)
        inverse = sapien_pose(b.agent.robot.pose).inv()
        c0, c1 = inverse * current, inverse * target
        delta = sapien.Pose(c1.p - c0.p, (c0 * c1.inv()).q)
        arm = arr(delta_pose_to_pd_ee_delta(b.agent.controller.controllers["arm"], delta)).reshape(6)
        self._direct_ee_action = np.r_[np.clip(arm, -1, 1), self.config.gripper_hold_command].astype(np.float32)
        return self._hold_action(b)

    def _wipe_action(self, b: Any, force: float) -> np.ndarray:
        if self.feedback:
            error = force - 5.5
            change = 0.0 if abs(error) < 0.25 else np.clip(0.00013 * error, -0.00040, 0.0006)
            self.contact_lift = float(np.clip(self.contact_lift + change, -0.006, 0.028))
        else:
            self.contact_lift = self.fixed_lift
        remaining = np.flatnonzero(~arr(b.mark_erased)[0])
        i = int(remaining[0]) if len(remaining) else int(b.num_marks) - 1
        mark = arr(b.mark_local_xy)[0, i]
        if not self.feedback or 4.2 <= force <= 6.8:
            self.scrub_step += 1
        arc = float(mark[1]) + 0.006 * np.sin(2 * np.pi * self.scrub_step / 18.0)
        yaw = float(b._surface_world_yaw())
        vp = arr(b.curved_surface.pose.p)[0]
        local_y = float(b.surface_radius) * np.sin(arc / float(b.surface_radius))
        goal = np.array(
            [
                vp[0] + np.cos(yaw) * mark[0] - np.sin(yaw) * local_y,
                vp[1] + np.sin(yaw) * mark[0] + np.cos(yaw) * local_y,
            ]
        )
        current = arr(b.eraser.pose.p)[0, :2]
        xy = current + np.clip(goal - current, -0.008, 0.008)
        return self._online_target_action(b, self._tcp_target_for_eraser(self._eraser_target_pose(b, xy, self.contact_lift)))

    def __call__(self, b: Any, info: dict[str, Any], step: int) -> np.ndarray:
        del step
        if self.initialized and self.stage == "settle":
            self.stage_trace.append(STAGE_IDS[self.stage])
            return self._online_target_action(
                b, self._tcp_target_for_eraser(self._eraser_target_pose(b, arr(b.eraser.pose.p)[0, :2], 0.065))
            )
        calibrating = self.initialized and self.stage == "plan_precontact" and not self.queue and len(self.zeros) < 8
        if calibrating:
            self.zeros.append(self.world[:3].copy())
            self.baseline = np.median(self.zeros[-5:], axis=0)
            self.stage_trace.append(STAGE_IDS[self.stage])
            return self._hold_action(b)
        if self.baseline is not None:
            normal = arr(b._surface_radial_normal(b.eraser.pose.p))[0]
            sensed = max(0.0, float(np.dot(self.baseline - self.world[:3], normal)))
            self.measured = 0.45 * self.measured + 0.55 * sensed
        if not self.feedback and self.stage in ("plan_contact", "seek_force") and not self.queue:
            self.contact_lift = self.fixed_lift
            self.stage = "wipe"
            self.wipe_index = 0.0

        if not self.initialized:
            self._initialize(b)
        self.stage_trace.append(STAGE_IDS[self.stage])
        grasped = bool_scalar(info.get("is_grasped"))
        if not grasped:
            tcp_p = sapien_pose(b.agent.tcp.pose).p
            eraser_p = sapien_pose(b.eraser.pose).p
            qpos = b.agent.robot.get_qpos()[0].detach().cpu().numpy()
            if np.linalg.norm(tcp_p - eraser_p) < 0.025 and float(np.max(qpos[-2:])) < 0.023:
                grasped = True
        erase_done = bool_scalar(info.get("erase_done"))
        force = self.measured

        if self.queue:
            return self._queued_action()
        if not grasped:
            raise RuntimeError(f"Eraser dropped during {self.stage}")
        assert self.wipe_start_xy is not None and self.wipe_end_xy is not None

        if self.stage == "plan_precontact":
            self.stage = "plan_contact"
            self._queue_eraser_target(b, self.wipe_start_xy, self.contact_lift, "contact")
            return self._queued_action()

        if self.stage == "plan_contact":
            self.stage = "seek_force"
            self.force_seek_steps = 0

        if self.stage == "seek_force":
            self.force_seek_steps += 1
            alpha = self.config.force_filter_alpha
            self.filtered_force = (
                force if self.filtered_force is None else (1.0 - alpha) * self.filtered_force + alpha * force
            )
            force_rise = force - self.previous_force
            self.previous_force = force
            stable_now = (
                self.config.force_seek_low_n <= force <= self.config.force_seek_high_n
                and self.config.force_seek_low_n - self.config.force_seek_filter_slack_n
                <= self.filtered_force
                <= self.config.force_seek_high_n
            )
            self.force_stable_count = self.force_stable_count + 1 if stable_now else 0
            if self.force_stable_count >= self.config.pre_wipe_stable_steps:
                self.stage = "wipe"
                self.wipe_index = 0.0
                return self._wipe_action(b, force)
            if self.force_seek_steps >= self.config.max_force_seek_steps:
                raise RuntimeError(
                    f"Force seek did not establish a stable preload within {self.config.max_force_seek_steps} steps: "
                    f"force={force:.2f}N filtered={self.filtered_force:.2f}N"
                )
            if force > 14.0 or force_rise > 2.0:
                self.contact_lift += self.config.force_seek_retract_step_m
            elif force > self.config.force_seek_high_n or self.filtered_force > self.config.force_seek_high_n - 0.2:
                self.contact_lift += self.config.force_seek_retract_step_m
            elif force < self.config.force_seek_low_n and self.filtered_force < self.config.force_seek_low_n + 0.1:
                if force < self.config.force_seek_fast_below_n:
                    seek_step = self.config.force_seek_fast_step_m
                elif force < self.config.force_seek_medium_below_n:
                    seek_step = self.config.force_seek_medium_step_m
                else:
                    seek_step = self.config.force_seek_step_m
                self.contact_lift -= seek_step
            self.contact_lift = float(
                np.clip(self.contact_lift, self.config.minimum_contact_lift_m, self.config.precontact_lift_m)
            )
            target = self._tcp_target_for_eraser(self._eraser_target_pose(b, self.wipe_start_xy, self.contact_lift))
            return self._online_target_action(b, target)

        if self.stage == "wipe":
            if not erase_done and self.wipe_index < self.config.wipe_resample_steps - 1:
                return self._wipe_action(b, force)
            self.wipe_passes += 1
            if erase_done:
                self.stage = "plan_final_lift"
                current_xy = sapien_pose(b.eraser.pose).p[:2]
                self._queue_eraser_target(b, current_xy, self.config.final_lift_m, "final_lift")
                return self._queued_action()
            if self.wipe_passes >= self.config.max_wipe_passes:
                raise RuntimeError(f"Ordered pass incomplete: erase_ratio={scalar(info.get('erase_ratio')):.2f}")
            self.stage = "seek_force"
            return self._hold_action(b)

        if self.stage == "plan_final_lift":
            self.stage = "settle"
            self.dwell = 0

        self.dwell += 1
        return self._hold_action(b)

    def close(self) -> None:
        if self.planner is not None:
            self.planner.close()


def identity():
    paths = [
        Path(__file__).resolve(),
        ROOT / "task_force/envs/curved_surface_erasing.py",
        ROOT / "task_force/data_collection/utils/trajectory_recorder.py",
        ROOT / "task_force/data_collection/utils/planning_pd_ee_delta_pose.py",
    ]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def _base_rollout(env, seed, stratum, feedback=True, fixed_lift=0.008):
    source_sha256 = identity()
    start = time.time()
    config = CurvedSurfacePlanningConfig()
    obs, info = env.reset(seed=seed, options={"pad_stratum": stratum})
    b = env.unwrapped
    expert = CurvedSurfaceErasingExpert(env, config, feedback=feedback, fixed_lift=fixed_lift)
    provider = adapt_action_provider(expert, "pd_ee_delta_pose")
    previous = np.zeros(6, np.float32)
    world = np.zeros(6, np.float32)
    keys = [
        "qpos", "qvel", "rgb", "actions", "wrench", "substeps", "world_wrench", "stage", "phase",
        "success", "damaged", "damage", "normal", "sensor_normal", "concentration",
        "tcp_pose", "eraser_pose", "hold", "mount_error", "mount_angle", "tilt",
    ]
    data = {k: [] for k in keys}
    error = None
    try:
        for t in range(300):
            expert.world = world.copy()
            action = provider(b, info, t).reshape(7)
            action[:6] = np.clip(action[:6] * 10.0, -1.0, 1.0)
            for k in ("qpos", "qvel"):
                data[k].append(arr(obs["agent"][k])[0])
            data["rgb"].append(arr(obs["sensor_data"]["base_camera"]["rgb"])[0, ..., :3])
            data["actions"].append(action)
            data["wrench"].append(previous.copy())
            data["world_wrench"].append(world.copy())
            stage = expert.stage_trace[-1]
            data["stage"].append(stage)
            contact_now = stage in (6, 7) and scalar(info["pad_force_n"]) >= 1.0
            data["phase"].append(2 if contact_now else (1 if stage in (4, 5, 6, 7) else 0))
            data["sensor_normal"].append(expert.measured)
            data["tcp_pose"].append(arr(b.agent.tcp.pose.raw_pose)[0])
            data["eraser_pose"].append(arr(b.eraser.pose.raw_pose)[0])
            with capture_control_step_wrench_sources(b, b.agent, TASK, ["incoming_joint"], "parent_to_child") as (samples, _):
                obs, _, _, truncated, info = env.step(torch.tensor(action[None], device=b.device))
            raw = np.stack(samples["incoming_joint"]["wrench"]).astype(np.float32)
            assert raw.shape == (10, 6)
            data["substeps"].append(raw)
            previous = raw.mean(0)
            world = np.stack(samples["incoming_joint"]["wrench_world"]).mean(0).astype(np.float32)
            for key, source in [
                ("success", "success"),
                ("damaged", "damaged"),
                ("damage", "pad_damage"),
                ("normal", "pad_force_n"),
                ("hold", "hold_count"),
            ]:
                data[key].append(scalar(info[source]))
            data["mount_error"].append(scalar(info["mount_translation_error"]))
            data["mount_angle"].append(scalar(info["mount_rotation_error"]))
            data["tilt"].append(scalar(info["eraser_tilt_angle"]))
            data["concentration"].append(arr(b.mark_concentration)[0])
            if scalar(info["success"]) or scalar(info["fail"]) or scalar(truncated):
                break
    except Exception as exc:
        error = repr(exc)
        traceback.print_exc()
    finally:
        expert.close()
    data = {k: np.asarray(v) for k, v in data.items()}
    n = len(data["success"])
    passed = bool(n and data["success"][-1] and error is None)
    meta = dict(
        seed=seed,
        pad_stratum=stratum,
        pad_params=arr(b.pad_params)[0].tolist(),
        success=passed,
        num_steps=n,
        error=error,
        seconds=time.time() - start,
        feedback=feedback,
        fixed_lift=fixed_lift,
        final_stage=expert.stage,
        final_concentration=arr(b.mark_concentration)[0].tolist(),
        damage=scalar(b.pad_damage),
        hold_count=scalar(b.pad_hold),
        source_sha256=source_sha256,
    )
    meta.update(
        mount_error_max=float(data["mount_error"].max(initial=0)),
        mount_angle_max=float(data["mount_angle"].max(initial=0)),
    )
    if passed:
        assert meta["mount_error_max"] < 0.003 and meta["mount_angle_max"] < 0.12
        assert all(len(v) == n for v in data.values())
        np.testing.assert_allclose(data["wrench"][1:], data["substeps"][:-1].mean(1), rtol=0, atol=1e-5)
    return data, meta


def save_raw(path, data, meta):
    temp = path.with_name(path.name + ".tmp")
    if temp.exists():
        shutil.rmtree(temp)
    rgb = temp / "observations/rgb/base_camera"
    rgb.mkdir(parents=True)
    for i, frame in enumerate(data["rgb"]):
        Image.fromarray(frame).save(rgb / f"{i:06d}.png", compress_level=1)
    mapping = {
        "qpos": "observations/states/qpos.npy",
        "qvel": "observations/states/qvel.npy",
        "actions": "actions/actions.npy",
        "wrench": "observations/force_torque/ee_force.npy",
        "substeps": "observations/force_torque/ee_force_substeps.npy",
        "world_wrench": "observations/force_torque/ee_force_world.npy",
        "phase": "phase.npy",
    }
    for k, v in data.items():
        if k == "rgb":
            continue
        dest = temp / mapping.get(k, f"observations/expert/{k}.npy")
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.save(dest, v)
    atomic_json(temp / "meta.json", meta)
    temp.rename(path)


def rollout(env, *args, **kwargs):
    original_step = env.step
    checks = 0

    def step(action):
        nonlocal checks
        result = original_step(action)
        b = env.unwrapped
        if b.scene.gpu_sim_enabled:
            b.scene._gpu_fetch_all()
        positions = torch.cat([tile.pose.p for tile in b.stain_tiles[0]])
        ids = (
            (torch.arange(b.stain_tile_count, device=b.device) + 0.5) / b.stain_tile_count * b.num_marks
        ).long().clamp_max(b.num_marks - 1)
        hidden = b.mark_erased[0, ids]
        assert torch.where(hidden, (positions > 90).all(1), (positions.abs() < 2).all(1)).all(), "GPU visual state mismatch"
        checks += 1
        return result

    env.step = step
    try:
        data, meta = _base_rollout(env, *args, **kwargs)
        meta.update(visual_pose_checks=checks, visual_sync_verified=checks == meta["num_steps"] and meta["error"] is None)
        if meta["success"]:
            assert meta["visual_sync_verified"]
        return data, meta
    finally:
        env.step = original_step


def main():
    torch.set_num_threads(2)
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--num-episodes", type=int, default=4)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--seed-base", type=int, default=217170000)
    p.add_argument("--max-attempts", type=int, default=1000)
    p.add_argument("--attempt-only", action="store_true")
    p.add_argument("--no-feedback", action="store_true")
    p.add_argument("--fixed-lift", type=float, default=0.008)
    a = p.parse_args()
    import gymnasium as gym
    import task_force

    task_force.register_all_forcelab_tasks()
    out = a.output_dir
    episodes = out / "episodes"
    episodes.mkdir(parents=True, exist_ok=True)
    records = [json.loads(f.read_text()) for f in sorted(episodes.glob("episode_[0-9][0-9][0-9][0-9][0-9][0-9]/meta.json"))]
    for r in records:
        assert r["source_sha256"] == identity()
    attempts_file = out / "attempts.jsonl"
    attempts = len(attempts_file.read_text().splitlines()) if attempts_file.exists() else 0
    targets = np.bincount((np.arange(a.num_episodes) * a.num_workers + a.worker) % 8, minlength=8)
    env = gym.make(
        ENV_ID,
        obs_mode="rgb",
        control_mode="pd_ee_delta_pose",
        reward_mode="none",
        sim_backend="physx_cuda",
        render_backend="sapien_cuda",
        num_envs=1,
        reconfiguration_freq=0,
        enhanced_determinism=True,
    )
    try:
        while (attempts < a.num_episodes if a.attempt_only else len(records) < a.num_episodes) and attempts < a.max_attempts:
            counts = np.bincount([r["pad_stratum"] for r in records], minlength=8)
            s = attempts % 8 if a.attempt_only else int(np.argmax(targets - counts))
            seed = a.seed_base + a.worker * 100000 + attempts
            attempts += 1
            data, meta = rollout(env, seed, s, not a.no_feedback, a.fixed_lift)
            with attempts_file.open("a") as f:
                f.write(json.dumps(meta) + "\n")
                f.flush()
                os.fsync(f.fileno())
            print(json.dumps(meta), flush=True)
            if meta["success"]:
                save_raw(episodes / f"episode_{len(records):06d}", data, meta)
                records.append(meta)
            atomic_json(
                out / "status.json",
                dict(
                    accepted=len(records),
                    attempts=attempts,
                    target=a.num_episodes,
                    stratum_counts=np.bincount([r["pad_stratum"] for r in records], minlength=8).tolist(),
                ),
            )
            atomic_json(
                out / "dataset_summary.json",
                dict(
                    env_id=ENV_ID,
                    control_mode="pd_ee_delta_pose",
                    force_torque_source="incoming_joint",
                    force_torque_timing="pre_action",
                    force_torque_aggregation="previous_control_interval_physx_substep_mean",
                    force_torque_first_frame="zero_no_previous_control_interval",
                    force_torque_substeps_per_control=10,
                    phase_timing="pre_action",
                    accepted=len(records),
                    attempts=attempts,
                    target=a.num_episodes,
                ),
            )
    finally:
        env.close()
    if not a.attempt_only and len(records) != a.num_episodes:
        raise RuntimeError("success quota not reached")


if __name__ == "__main__":
    main()
