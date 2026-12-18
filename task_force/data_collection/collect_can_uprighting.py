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
import sapien
from scipy.spatial.transform import Rotation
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
    save_h5_episode as save_base_episode,
    scalar,
)

ROOT = Path(__file__).resolve().parents[2]
ENV_ID = "CanUprighting"
VERSION = "can_uprighting"

STAGE_IDS = {
    "plan_pregrasp": 0,
    "plan_grasp": 1,
    "close_gripper": 2,
    "plan_horizontal_lift": 3,
    "plan_gravity_lift": 4,
    "gravity_settle": 5,
    "plan_wrist_finish": 6,
    "plan_final_lift": 7,
    "settle_upright": 8,
}

DEFAULT_WRENCH_CALIBRATION_6X3 = [
    [-1.003177759326363, 7.56068802507589e-05, 0.0022946524568098928],
    [0.0001249446233867676, -1.5930717212124332, -0.0019462592413331218],
    [-0.006413784690895686, -0.05056883194100786, -1.3779347499846022],
    [-0.0009299517658097658, 11.154280176061695, 0.010552817045183994],
    [-0.014388982265053626, 0.031580302232933524, 0.020104499110839138],
    [0.0004943114508066186, -5.965599754436729, -0.005941644632298286],
]


def vector3(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64).reshape(-1, 3)[0].copy()


@dataclass(frozen=True)
class PlanningConfig:
    pregrasp_offset_m: float = 0.070
    grasp_inset_from_near_end_m: float = 0.035
    grasp_z_offset_m: float = 0.001
    close_ramp_steps: int = 16
    close_settle_steps: int = 6
    max_close_steps: int = 34
    gripper_hold_command: float = 0.0
    grasp_path_time_scale: float = 1.50
    max_segment_steps: int = 75
    joint_vel_scale: float = 0.65
    joint_acc_scale: float = 0.65


class CanUprightingExpert:

    def __init__(
        self,
        env: Any,
        config: PlanningConfig,
        *,
        speed: float,
        probe_steps: int,
        calibration: np.ndarray,
        feedback: bool = True,
        fixed_direction: int | None = None,
    ):
        self.env = env
        self.config = config
        self.speed = speed
        self.probe_steps = probe_steps
        self.calibration = calibration
        self.feedback = feedback
        self.fixed_direction = fixed_direction
        self.initialized = False
        self.planner: PandaArmMotionPlanningSolver | None = None
        self.stage = "plan_pregrasp"
        self.mode = "planning"
        self.queue: list[np.ndarray] = []
        self.dwell = 0
        self.grasp_pose: sapien.Pose | None = None
        self.near_end_is_plus_x: bool | None = None
        self.stage_trace: list[int] = []
        self.raw = np.zeros(6)
        self.filtered = np.zeros(6)
        self.hold_pose: sapien.Pose | None = None
        self.extraction_step = 0
        self.baseline: list[np.ndarray] = []
        self.wrench_zero = np.zeros(6)
        self.anchor_xy: np.ndarray | None = None

    def _grasp_geometry(self, base_env: Any) -> tuple[sapien.Pose, sapien.Pose]:
        can_pose = sapien_pose(base_env.can.pose)
        can_rotation = can_pose.to_transformation_matrix()[:3, :3]
        near_end, far_end, _, near_plus = base_env._can_near_far_end_points()
        near = vector3(near_end)
        far = vector3(far_end)
        self.near_end_is_plus_x = bool_scalar(near_plus)
        toward_center = far - near
        toward_center /= max(float(np.linalg.norm(toward_center)), 1e-8)
        grasp_center = near + self.config.grasp_inset_from_near_end_m * toward_center
        grasp_center[2] += self.config.grasp_z_offset_m

        current_tcp = sapien_pose(base_env.agent.tcp.pose)
        preferred_closing = current_tcp.to_transformation_matrix()[:3, 1]
        closing = can_rotation[:, 1].copy()
        closing[2] = 0.0
        if float(np.dot(closing, preferred_closing)) < 0.0:
            closing = -closing
        closing /= max(float(np.linalg.norm(closing)), 1e-8)
        approaching = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
        grasp = base_env.agent.build_grasp_pose(approaching, closing, grasp_center)
        pregrasp = grasp * sapien.Pose([0.0, 0.0, -self.config.pregrasp_offset_m])
        return pregrasp, grasp

    def _initialize(self, base_env: Any) -> None:
        self.planner = PandaArmMotionPlanningSolver(
            self.env,
            debug=False,
            vis=False,
            base_pose=sapien_pose(base_env.agent.robot.pose),
            visualize_target_grasp_pose=False,
            print_env_info=False,
            joint_vel_limits=self.config.joint_vel_scale,
            joint_acc_limits=self.config.joint_acc_scale,
        )
        self.planner.gripper_state = self.planner.OPEN
        pregrasp, self.grasp_pose = self._grasp_geometry(base_env)
        self._queue_pose(pregrasp, "pregrasp", self.planner.OPEN)
        self.initialized = True

    def _queue_pose(
        self, target: sapien.Pose, label: str, gripper: float, time_scale: float = 1.0
    ) -> None:
        assert self.planner is not None
        self.planner.gripper_state = gripper
        result = self.planner.move_to_pose_with_screw(target, dry_run=True)
        if result == -1:
            if label == "grasp":
                raise RuntimeError("Straight-line near-end grasp is infeasible")
            result = self.planner.move_to_pose_with_RRTConnect(target, dry_run=True)
        if result == -1:
            raise RuntimeError(f"MPlib failed to plan CanUprighting {label}")
        positions = np.asarray(result["position"], dtype=np.float32)
        if positions.ndim != 2 or positions.shape[1] != 7:
            raise RuntimeError(f"Unexpected MPlib path shape: {positions.shape}")
        if time_scale > 1.0 and len(positions) > 1:
            old_t = np.arange(len(positions), dtype=np.float64)
            new_count = int(np.ceil((len(positions) - 1) * time_scale)) + 1
            new_t = np.linspace(0.0, len(positions) - 1, new_count)
            positions = np.stack(
                [np.interp(new_t, old_t, positions[:, joint]) for joint in range(7)], axis=1
            ).astype(np.float32)
        if len(positions) > self.config.max_segment_steps:
            old_t = np.arange(len(positions), dtype=np.float64)
            new_t = np.linspace(0.0, len(positions) - 1, self.config.max_segment_steps)
            positions = np.stack(
                [np.interp(new_t, old_t, positions[:, joint]) for joint in range(7)], axis=1
            ).astype(np.float32)
        self.queue = [row.copy() for row in positions]

    def _queued_action(self) -> np.ndarray:
        assert self.planner is not None and self.queue
        arm = self.queue.pop(0)
        return np.concatenate(
            [arm, np.asarray([self.planner.gripper_state], dtype=np.float32)]
        )[None, :]

    def _hold_action(self, base_env: Any, gripper: float) -> np.ndarray:
        arm = base_env.agent.robot.get_qpos()[0, :7].detach().cpu().numpy().astype(np.float32)
        return np.concatenate([arm, np.asarray([gripper], dtype=np.float32)])[None, :]

    def _smooth_close_command(self) -> float:
        assert self.planner is not None
        progress = min(1.0, self.dwell / max(1, self.config.close_ramp_steps))
        smooth = progress * progress * (3.0 - 2.0 * progress)
        return float(
            self.planner.OPEN
            + (self.config.gripper_hold_command - self.planner.OPEN) * smooth
        )

    def _direct(self, b: Any, target: sapien.Pose) -> np.ndarray:
        current = sapien_pose(b.agent.tcp.pose)
        ri = sapien_pose(b.agent.robot.pose).inv()
        c0 = ri * current
        c1 = ri * target
        delta = sapien.Pose(c1.p - c0.p, (c0 * c1.inv()).q)
        arm = arr(delta_pose_to_pd_ee_delta(b.agent.controller.controllers["arm"], delta)).reshape(6)
        self._direct_ee_action = np.r_[np.clip(arm, -1, 1), self.config.gripper_hold_command].astype(np.float32)
        self.stage_trace.append(STAGE_IDS[self.stage])
        return self._hold_action(b, self.config.gripper_hold_command)

    def __call__(self, b: Any, info: dict[str, Any], step: int) -> np.ndarray:
        del step
        if (
            self.mode == "planning"
            and self.stage == "close_gripper"
            and not self.queue
            and self.dwell >= self.config.close_ramp_steps + self.config.close_settle_steps
            and scalar(info["is_can_grasped"])
        ):
            self.mode = "extract"
            self.stage = "plan_horizontal_lift"
            self.extraction_pose = sapien_pose(b.agent.tcp.pose)
            self.extraction_target = self.extraction_pose.p.copy()
            self.can_start = vector3(b.can.pose.p)
            self.reference_q = self.extraction_pose.q.copy()
            self.fixed_axis = vector3(b._can_axis_world())[:2]

        if self.mode == "planning":
            if not self.initialized:
                self._initialize(b)
            assert self.planner is not None
            self.stage_trace.append(STAGE_IDS[self.stage])
            grasped = bool_scalar(info.get("is_can_grasped"))
            if self.queue:
                return self._queued_action()
            if self.stage == "plan_pregrasp":
                self.stage = "plan_grasp"
                assert self.grasp_pose is not None
                self._queue_pose(
                    self.grasp_pose,
                    "grasp",
                    self.planner.OPEN,
                    self.config.grasp_path_time_scale,
                )
                return self._queued_action()
            if self.stage == "plan_grasp":
                self.stage = "close_gripper"
                self.dwell = 0
            if self.stage == "close_gripper":
                self.dwell += 1
                close_command = self._smooth_close_command()
                minimum = self.config.close_ramp_steps + self.config.close_settle_steps
                if self.dwell <= minimum or (not grasped and self.dwell < self.config.max_close_steps):
                    return self._hold_action(b, close_command)
                if not grasped:
                    raise RuntimeError("Panda failed to grasp the fixed near end of the can")
                return self._hold_action(b, self.config.gripper_hold_command)

        current = sapien_pose(b.agent.tcp.pose)
        if self.mode == "extract":
            self.extraction_step += 1
            if self.extraction_step <= self.probe_steps:
                self.baseline.append(self.raw.copy())
                self.wrench_zero = np.median(self.baseline, axis=0)
                return self._direct(b, self.extraction_pose)
            raw_delta = self.raw - self.wrench_zero
            force_tcp = raw_delta @ self.calibration
            force_world = Rotation.from_quat(current.q[[1, 2, 3, 0]]).as_matrix() @ force_tcp
            residual = np.r_[force_world, raw_delta[3:]]
            self.filtered = 0.45 * self.filtered + 0.55 * residual
            desired = self.extraction_target.copy()
            dz = self.speed
            if self.feedback:
                desired[:2] += np.clip(0.00065 * self.filtered[:2], -0.0020, 0.0020)
                dz *= float(np.clip((8.0 + self.filtered[2]) / 6.0, 0.12, 1.0))
                if self.filtered[2] < -8.0:
                    dz = -0.0004
            elif self.fixed_direction is not None:
                angle = float(self.fixed_direction) * np.pi / 4
                ax = self.fixed_axis
                side = np.array([-ax[1], ax[0]])
                desired[:2] += 0.8 * dz * (np.cos(angle) * ax + np.sin(angle) * side)
            desired[2] += dz
            desired[:2] = np.clip(desired[:2], self.extraction_pose.p[:2] - 0.07, self.extraction_pose.p[:2] + 0.07)
            desired[2] = min(desired[2], self.extraction_pose.p[2] + 0.095)
            self.extraction_target = desired.copy()
            if vector3(b.can.pose.p)[2] - self.can_start[2] > 0.060:
                self.mode = "upright"
                self.stage = "plan_wrist_finish"
                toward = vector3(b._robot_base_reference_p(1))[:2] - current.p[:2]
                self.anchor_xy = current.p[:2] + 0.08 * toward / max(np.linalg.norm(toward), 1e-8)
            return self._direct(b, sapien.Pose(desired, self.reference_q))

        self.stage = "plan_wrist_finish"
        axis = vector3(b._can_axis_world()) * (1 if self.near_end_is_plus_x else -1)
        cross = np.cross(axis, [0.0, 0.0, 1.0])
        angle = float(np.arctan2(np.linalg.norm(cross), axis[2]))
        rotvec = cross / max(np.linalg.norm(cross), 1e-8) * min(angle, 0.035)
        desired = current.p.copy()
        desired[:2] += np.clip(self.anchor_xy - current.p[:2], -0.002, 0.002)
        if angle > 0.12:
            target_z = float(b.table_height) + 0.05 + 0.15 - self.config.grasp_inset_from_near_end_m
            desired[2] += np.clip(target_z - current.p[2], -0.006, 0.008)
            if current.p[2] < target_z - 0.015:
                rotvec *= 0.3
        else:
            self.stage = "settle_upright"
            desired[2] += np.clip(0.05 - scalar(info["can_bottom_clearance"]), -0.006, 0.010)
            if angle < 0.025:
                rotvec *= 0
        q = (Rotation.from_rotvec(rotvec) * Rotation.from_quat(current.q[[1, 2, 3, 0]])).as_quat()[[3, 0, 1, 2]]
        target = sapien.Pose(desired, q)
        if (
            self.hold_pose is None
            and angle < 0.04
            and abs(scalar(info["can_bottom_clearance"]) - 0.05) < 0.004
            and np.linalg.norm(current.p[:2] - self.anchor_xy) < 0.005
        ):
            hp = current.p.copy()
            hp[2] += 0.004
            self.hold_pose = sapien.Pose(hp, current.q)
        if self.hold_pose is not None:
            target = self.hold_pose
        return self._direct(b, target)

    def close(self) -> None:
        if self.planner is not None:
            self.planner.close()


def save_episode(path, data, meta):
    import h5py
    staging = path.with_suffix(".staging")
    save_base_episode(staging, data, meta)
    with h5py.File(staging, "a") as f:
        g = f["traj_0"]
        g.create_dataset("recovery_sample_weight", data=np.where(data["mode"] == 1, 2.0, 1.0).astype(np.float32))
        f.flush()
    with staging.open("rb") as stream:
        os.fsync(stream.fileno())
    staging.replace(path)


def source_identity():
    paths = [
        Path(__file__).resolve(),
        ROOT / "task_force/envs/can_uprighting.py",
        ROOT / "task_force/data_collection/utils/trajectory_recorder.py",
        ROOT / "task_force/data_collection/utils/planning_pd_ee_delta_pose.py",
    ]
    out = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.exists()}
    out["DEFAULT_WRENCH_CALIBRATION_6X3"] = hashlib.sha256(
        np.asarray(DEFAULT_WRENCH_CALIBRATION_6X3, dtype=np.float64).tobytes()
    ).hexdigest()
    return out


def rollout(env, seed, stratum, feedback=True, fixed_direction=None, tail_steps=24):
    rng = np.random.default_rng(seed + 7949)
    speed = float(rng.uniform(0.00065, 0.00095))
    probe_steps = int(rng.integers(6, 10))
    calibration = np.asarray(DEFAULT_WRENCH_CALIBRATION_6X3, dtype=np.float64)
    config = PlanningConfig()
    obs, info = env.reset(seed=seed, options={"guide_stratum": stratum})
    base = env.unwrapped
    expert = CanUprightingExpert(
        env,
        config,
        speed=speed,
        probe_steps=probe_steps,
        calibration=calibration,
        feedback=feedback,
        fixed_direction=fixed_direction,
    )
    provider = adapt_action_provider(expert, "pd_ee_delta_pose")
    previous = np.zeros(6, np.float32)
    world = previous.copy()
    first_success = None
    error = None
    begin = time.time()
    keys = [
        "qpos", "qvel", "rgb", "actions", "wrench", "substeps", "world_wrench", "stage",
        "success", "geometric_success", "damaged", "can_pose", "tcp_pose", "phase",
        "released", "guide_load", "guide_force", "damage_reason", "filtered_wrench",
        "mode", "contact_world",
    ]
    data = {k: [] for k in keys}
    try:
        for step in range(420):
            expert.raw = previous.copy()
            action = provider(base, info, step).reshape(7)
            for k in ["qpos", "qvel"]:
                data[k].append(arr(obs["agent"][k])[0])
            data["rgb"].append(arr(obs["sensor_data"]["base_camera"]["rgb"])[0, ..., :3])
            data["actions"].append(action)
            data["wrench"].append(previous.copy())
            data["world_wrench"].append(world.copy())
            data["stage"].append(expert.stage_trace[-1])
            data["mode"].append({"planning": 0, "extract": 1, "upright": 2}[expert.mode])
            data["filtered_wrench"].append(expert.filtered.copy())
            data["can_pose"].append(arr(base.can.pose.raw_pose)[0])
            data["tcp_pose"].append(arr(base.agent.tcp.pose.raw_pose)[0])
            data["phase"].append(
                2 if scalar(info["is_can_grasped"]) else (1 if scalar(info["tcp_to_near_end_dist"]) < 0.06 else 0)
            )
            with capture_control_step_wrench_sources(
                base, base.agent, "can_uprighting", ["incoming_joint", "contact_aggregation"], "parent_to_child"
            ) as (samples, _):
                obs, _, _, truncated, info = env.step(torch.tensor(action[None], device=base.device))
            raw = np.stack(samples["incoming_joint"]["wrench"]).astype(np.float32)
            assert raw.shape == (10, 6)
            data["substeps"].append(raw)
            previous = raw.mean(0)
            world = np.stack(samples["incoming_joint"]["wrench_world"]).mean(0).astype(np.float32)
            data["contact_world"].append(
                np.stack(samples["contact_aggregation"]["wrench_world"]).mean(0).astype(np.float32)
            )
            for key, source in [
                ("success", "success"),
                ("geometric_success", "geometric_success"),
                ("damaged", "damaged"),
                ("released", "released"),
                ("guide_load", "guide_load_n"),
                ("damage_reason", "damage_reason"),
            ]:
                data[key].append(scalar(info[source]))
            data["guide_force"].append(arr(info["guide_force"])[0])
            if scalar(info["success"]) and first_success is None:
                first_success = step
            if scalar(info["fail"]) or scalar(truncated):
                break
            if first_success is not None and step >= first_success + tail_steps and scalar(info["success"]):
                break
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        expert.close()
    data = {k: np.asarray(v) for k, v in data.items()}
    n = len(data["success"])
    passed = n > 0 and bool(data["success"][-1]) and error is None
    meta = dict(
        seed=seed,
        guide_stratum=stratum,
        guide_params=arr(base.guide_params)[0].tolist(),
        success=passed,
        num_steps=n,
        error=error,
        seconds=time.time() - begin,
        feedback=feedback,
        fixed_direction=fixed_direction,
        released=bool(scalar(info["released"])),
        damage_reason=int(scalar(info["damage_reason"])),
        guide_peak_n=scalar(info["guide_peak_n"]),
        hold_count=int(scalar(info["hold_count"])),
        first_success_step=first_success,
        extraction_speed=speed,
        probe_steps=probe_steps,
        tail_steps=tail_steps,
        final_mode=expert.mode,
        final_clearance=scalar(info["can_bottom_clearance"]),
        final_axis=scalar(info["can_near_end_up_score"]),
        collector_version=VERSION,
        source_sha256=source_identity(),
    )
    if passed:
        assert all(len(v) == n for v in data.values())
        assert np.max(np.abs(data["wrench"][1:] - data["substeps"][:-1].mean(1))) < 1e-5
    return data, meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--num-episodes", type=int, default=4)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--seed-base", type=int, default=2131150000)
    p.add_argument("--max-attempts", type=int, default=2000)
    p.add_argument("--no-feedback", action="store_true")
    p.add_argument("--fixed-direction", type=int)
    p.add_argument("--attempt-only", action="store_true")
    p.add_argument("--start-stratum", type=int, default=0)
    a = p.parse_args()
    import gymnasium as gym
    import h5py
    import task_force

    task_force.register_all_forcelab_tasks()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for path in sorted(a.output_dir.glob("episode_*.h5")):
        with h5py.File(path) as f:
            records.append(json.loads(f["traj_0"].attrs["episode_metadata"]))
    for r in records:
        assert r["source_sha256"] == source_identity()
    attempts_path = a.output_dir / "attempts.jsonl"
    attempts = len(attempts_path.read_text().splitlines()) if attempts_path.exists() else 0
    targets = np.bincount((np.arange(a.num_episodes) * a.num_workers + a.worker) % 16, minlength=16)
    env = gym.make(
        ENV_ID,
        obs_mode="rgb",
        control_mode="pd_ee_delta_pose",
        reward_mode="none",
        sim_backend="physx_cuda",
        render_backend="sapien_cuda",
        num_envs=1,
        reconfiguration_freq=1,
    )
    try:
        while (attempts < a.num_episodes if a.attempt_only else len(records) < a.num_episodes) and attempts < a.max_attempts:
            if shutil.disk_usage(a.output_dir).free < 3 * 1024**3:
                raise RuntimeError("disk free space below 3 GiB")
            counts = np.bincount([r["guide_stratum"] for r in records], minlength=16)
            stratum = (a.start_stratum + attempts) % 16 if a.attempt_only else int(np.argmax(targets - counts))
            seed = a.seed_base + a.worker * 100000 + attempts
            attempts += 1
            print(f"[ATTEMPT] {attempts} seed={seed} stratum={stratum} accepted={len(records)}/{a.num_episodes}", flush=True)
            data, meta = rollout(env, seed, stratum, not a.no_feedback, a.fixed_direction)
            with attempts_path.open("a") as f:
                f.write(json.dumps(meta) + "\n")
                f.flush()
                os.fsync(f.fileno())
            if meta["success"]:
                save_episode(a.output_dir / f"episode_{len(records):06d}.h5", data, meta)
                records.append(meta)
            atomic_json(
                a.output_dir / "status.json",
                dict(accepted=len(records), target=a.num_episodes, attempts=attempts, targets=targets.tolist(), records=records),
            )
            atomic_json(
                a.output_dir / "dataset_summary.json",
                dict(
                    env_id=ENV_ID,
                    control_mode="pd_ee_delta_pose",
                    force_torque_source="incoming_joint",
                    force_torque_timing="pre_action_causal",
                    force_torque_aggregation="previous_control_interval_physx_substep_mean",
                    force_torque_first_frame="zero",
                    force_torque_substeps_per_control=10,
                    phase_timing="pre_action",
                    accepted=len(records),
                    target=a.num_episodes,
                    attempts=attempts,
                ),
            )
            print(json.dumps(meta), flush=True)
    finally:
        env.close()
    if not a.attempt_only and len(records) != a.num_episodes:
        raise RuntimeError("successful quotas not met")


if __name__ == "__main__":
    main()
