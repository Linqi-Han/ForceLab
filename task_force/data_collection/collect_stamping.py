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
import hashlib
import json
import os
import subprocess
import sys
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch


REPO_ROOT = _REPO_ROOT


def _argv_value(name: str) -> str | None:
    for index, token in enumerate(sys.argv):
        if token == name and index + 1 < len(sys.argv):
            return sys.argv[index + 1]
        if token.startswith(f"{name}="):
            return token.split("=", 1)[1]
    return None


gpu_arg = _argv_value("--gpu")
if gpu_arg is not None:
    torch.cuda.set_device(int(gpu_arg))

import gymnasium as gym
import sapien
from mani_skill.examples.motionplanning.panda.motionplanner import (
    PandaArmMotionPlanningSolver,
)
from mani_skill.utils.wrappers.flatten import (
    FlattenActionSpaceWrapper,
    FlattenRGBDObservationWrapper,
)
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

import trajectory_recorder as collector
from planning_pd_ee_delta_pose import adapt_action_provider


ENV_ID = "Stamping"
TASK_NAME = ENV_ID.lower().replace("-", "_")
CONTROL_MODE = "pd_ee_delta_pose"
COLLECTOR_VERSION = "stamping"
SCENARIOS = ("nominal", "underforce", "overforce", "contact_loss")
SCENARIO_IDS = {name: index for index, name in enumerate(SCENARIOS)}
STAGE_IDS = {
    "plan_prepress": 0,
    "settle_prepress": 1,
    "plan_descend": 2,
    "press_servo": 3,
    "post_print_force_hold": 4,
    "plan_lift": 5,
    "settle_lift": 6,
}
PHASE_CRITERIA = {
    "0": {
        "label": "free_space",
        "criterion": (
            "not in pre_contact/contact; after the controller enters lift planning, "
            "the label is latched to free_space to suppress one-frame contact rebound"
        ),
    },
    "1": {
        "label": "pre_contact",
        "criterion": (
            "stamp grasped and not printed; stamp-paper XY error < 55 mm; "
            "lift height in [-6, 60] mm; press-axis error <= 5 deg; "
            "yaw error <= 12 deg; normal force < 0.35 N"
        ),
    },
    "2": {
        "label": "contact",
        "criterion": (
            "stable contact, normal force >= 0.35 N, or active print-contact "
            "accumulation before print completion; remains contact during the "
            "10 N post-print hold until unloading"
        ),
    },
}


def normalize_motionplanning_phases(
    raw_phase: Any, stage_trace: list[int] | np.ndarray
) -> np.ndarray:
    phase = np.asarray(raw_phase, dtype=np.int8).copy()
    stage = np.asarray(stage_trace, dtype=np.int8)
    if phase.shape != stage.shape:
        raise RuntimeError(
            f"phase/stage length mismatch: phase={phase.shape}, stage={stage.shape}"
        )
    phase[stage == STAGE_IDS["post_print_force_hold"]] = collector.PHASE_CONTACT
    phase[stage >= STAGE_IDS["plan_lift"]] = collector.PHASE_FREE_SPACE
    return phase


def scalar(value: Any) -> float:
    if torch.is_tensor(value):
        return float(value.detach().reshape(-1)[0].cpu().item())
    return float(np.asarray(value).reshape(-1)[0])


def bool_scalar(value: Any) -> bool:
    return bool(scalar(value) > 0.5)


def trajectory_digest(episode_dir: Path) -> str:
    digest = hashlib.sha256()
    for relative in (
        "actions/actions.npy",
        "observations/force_torque/ee_force.npy",
        "observations/force_torque/ee_force_substeps.npy",
        "observations/expert/scenario_id.npy",
        "observations/expert/action_loss_mask.npy",
        "observations/expert/recovery_sample_weight.npy",
    ):
        with (episode_dir / relative).open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def sapien_pose(pose: Any) -> sapien.Pose:
    p = pose.p[0]
    q = pose.q[0]
    if torch.is_tensor(p):
        p = p.detach().cpu().numpy()
    if torch.is_tensor(q):
        q = q.detach().cpu().numpy()
    return sapien.Pose(np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64))


@dataclass(frozen=True)
class PlanningConfig:
    prepress_lift_m: float = 0.040
    descend_lift_m: float = 0.0115
    initial_press_lift_m: float = 0.0090
    minimum_press_lift_m: float = 0.0010
    lift_target_m: float = 0.050
    prepress_settle_steps: int = 4
    post_print_force_hold_steps: int = 10
    force_deadband_low_n: float = 9.0
    force_deadband_high_n: float = 11.0
    force_filter_alpha: float = 0.18
    wrist_normal_to_contact_scale: float = 0.65
    recovery_stable_steps: int = 4
    recovery_sample_weight: float = 4.0
    intervention_trigger_progress: float = 0.25
    underforce_retreat_indices: int = 5
    overforce_press_indices: int = 12
    press_path_max_joint_step: float = 0.0008
    final_settle_steps: int = 20
    joint_vel_scale: float = 0.75
    joint_acc_scale: float = 0.75


class StampingMotionPlanningExpert:

    def __init__(
        self,
        env: ManiSkillVectorEnv,
        config: PlanningConfig,
        *,
        scenario: str = "nominal",
    ):
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}; expected one of {SCENARIOS}")
        self.env = env
        self.config = config
        self.scenario = scenario
        self.reset()

    def reset(self) -> None:
        self.initialized = False
        self.planner: PandaArmMotionPlanningSolver | None = None
        self.stage = "plan_prepress"
        self.queue: list[np.ndarray] = []
        self.dwell = 0
        self.press_lift_target = self.config.initial_press_lift_m
        self.post_print_force_hold = 0
        self.contact_anchor_xy: np.ndarray | None = None
        self.contact_tcp_to_stamp: sapien.Pose | None = None
        self.press_path: np.ndarray | None = None
        self.press_path_index = 0
        self.filtered_force: float | None = None
        self.previous_force = 0.0
        self.free_wrench_world: np.ndarray | None = None
        self.event_injected = self.scenario == "nominal"
        self.event_observed = self.scenario == "nominal"
        self.recovered = self.scenario == "nominal"
        self.recovery_stable_steps = 0
        self.recovery_steps = 0
        self.post_recovery_weight_steps = 0
        self.min_sensor_force_after_event = float("inf")
        self.max_sensor_force_after_event = 0.0
        self.stamp_orientation: np.ndarray | None = None
        self.plan_methods: list[str] = []
        self.plan_lengths: list[int] = []
        self.plan_failures: list[str] = []
        self.stage_trace: list[int] = []
        self.stamp_xy_trace: list[np.ndarray] = []
        self.paper_xy_trace: list[np.ndarray] = []
        self.press_force_trace: list[float] = []
        self.lift_height_trace: list[float] = []
        self.printed_trace: list[bool] = []
        self.print_progress_trace: list[float] = []
        self.stable_contact_trace: list[bool] = []
        self.press_lift_target_trace: list[float] = []
        self.filtered_force_trace: list[float] = []
        self.press_path_index_trace: list[int] = []
        self.paper_height_offset_trace: list[float] = []
        self.sensor_force_trace: list[float] = []
        self.privileged_force_trace: list[float] = []
        self.incoming_wrench_world_trace: list[np.ndarray] = []
        self.incoming_wrench_baseline_world_trace: list[np.ndarray] = []
        self.scenario_id_trace: list[int] = []
        self.disturbance_active_trace: list[bool] = []
        self.recovery_active_trace: list[bool] = []
        self.action_loss_mask_trace: list[bool] = []
        self.recovery_sample_weight_trace: list[float] = []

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
        self.planner.gripper_state = base_env._normalized_panda_gripper_action(
            base_env.grasp_hold_width
        )
        self.stamp_orientation = sapien_pose(base_env.stamp.pose).q.copy()
        self._queue_plan(base_env, self.config.prepress_lift_m, "prepress")
        self.initialized = True

    def _target_tcp_pose(self, base_env: Any, stamp_lift: float) -> sapien.Pose:
        current_tcp = sapien_pose(base_env.agent.tcp.pose)
        current_stamp = sapien_pose(base_env.stamp.pose)
        tcp_to_stamp = (
            self.contact_tcp_to_stamp
            if self.contact_tcp_to_stamp is not None
            else current_tcp.inv() * current_stamp
        )
        paper = sapien_pose(base_env.paper.pose)
        paper_top = paper.p[2] + float(base_env.paper_half_size[2])
        target_xy = (
            self.contact_anchor_xy
            if self.contact_anchor_xy is not None
            else paper.p[:2]
        )
        target_stamp = sapien.Pose(
            [target_xy[0], target_xy[1], paper_top + float(stamp_lift)],
            self.stamp_orientation,
        )
        return target_stamp * tcp_to_stamp.inv()

    def _queue_plan(self, base_env: Any, stamp_lift: float, label: str) -> None:
        assert self.planner is not None
        target = self._target_tcp_pose(base_env, stamp_lift)
        result = self.planner.move_to_pose_with_screw(target, dry_run=True)
        method = "screw"
        if result == -1:
            result = self.planner.move_to_pose_with_RRTConnect(target, dry_run=True)
            method = "rrt_connect"
        if result == -1:
            self.plan_failures.append(label)
            raise RuntimeError(f"MPlib failed to plan Stamping {label} motion")
        positions = np.asarray(result["position"], dtype=np.float32)
        if positions.ndim != 2 or positions.shape[1] != 7:
            raise RuntimeError(f"Unexpected MPlib path shape: {positions.shape}")
        self.queue = [row.copy() for row in positions]
        self.plan_methods.append(f"{label}:{method}")
        self.plan_lengths.append(len(self.queue))

    def _hold_action(self, base_env: Any) -> np.ndarray:
        assert self.planner is not None
        arm_qpos = (
            base_env.agent.robot.get_qpos()[0, :7].detach().cpu().numpy().astype(np.float32)
        )
        return np.concatenate(
            [arm_qpos, np.asarray([self.planner.gripper_state], dtype=np.float32)]
        )[None, :]

    def _queued_action(self) -> np.ndarray:
        assert self.planner is not None and self.queue
        arm_qpos = self.queue.pop(0)
        return np.concatenate(
            [arm_qpos, np.asarray([self.planner.gripper_state], dtype=np.float32)]
        )[None, :]

    def _press_servo_action(self, base_env: Any, force: float) -> np.ndarray:
        assert self.planner is not None
        if self.press_path is None:
            self._initialize_press_path(base_env)

        alpha = self.config.force_filter_alpha
        self.filtered_force = (
            force
            if self.filtered_force is None
            else (1.0 - alpha) * self.filtered_force + alpha * force
        )
        force_rise = force - self.previous_force
        self.previous_force = force

        if force > 15.0:
            self.press_path_index -= 6
        elif force > 12.5 or self.filtered_force > self.config.force_deadband_high_n:
            self.press_path_index -= 2
        elif self.filtered_force < self.config.force_deadband_low_n:
            if force < 10.5 and force_rise < 0.8:
                self.press_path_index += 1
        self.press_path_index = int(
            np.clip(self.press_path_index, 0, len(self.press_path) - 1)
        )
        progress = self.press_path_index / max(1, len(self.press_path) - 1)
        self.press_lift_target = float(
            self.config.initial_press_lift_m
            + progress
            * (self.config.minimum_press_lift_m - self.config.initial_press_lift_m)
        )
        arm_qpos = self.press_path[self.press_path_index]
        return np.concatenate(
            [arm_qpos, np.asarray([self.planner.gripper_state], dtype=np.float32)]
        )[None, :]

    def _initialize_press_path(self, base_env: Any) -> None:
        assert self.planner is not None
        current_tcp = sapien_pose(base_env.agent.tcp.pose)
        current_stamp = sapien_pose(base_env.stamp.pose)
        self.contact_anchor_xy = current_stamp.p[:2].copy()
        self.contact_tcp_to_stamp = current_tcp.inv() * current_stamp
        self.stamp_orientation = current_stamp.q.copy()
        target = self._target_tcp_pose(base_env, self.config.minimum_press_lift_m)
        result = self.planner.move_to_pose_with_screw(target, dry_run=True)
        method = "screw"
        if result == -1:
            result = self.planner.move_to_pose_with_RRTConnect(target, dry_run=True)
            method = "rrt_connect"
        if result == -1:
            raise RuntimeError("MPlib failed to build fixed vertical press path")
        current_arm = (
            base_env.agent.robot.get_qpos()[0, :7].detach().cpu().numpy().astype(np.float32)
        )
        knots = np.vstack(
            [current_arm[None, :], np.asarray(result["position"], dtype=np.float32)]
        )
        dense: list[np.ndarray] = [knots[0].copy()]
        for start, end in zip(knots[:-1], knots[1:]):
            count = max(
                1,
                int(
                    np.ceil(
                        np.max(np.abs(end - start))
                        / self.config.press_path_max_joint_step
                    )
                ),
            )
            for fraction in np.linspace(0.0, 1.0, count + 1, dtype=np.float32)[1:]:
                dense.append((start + fraction * (end - start)).astype(np.float32))
        self.press_path = np.stack(dense)
        self.press_path_index = 0
        self.plan_methods.append(f"press_fixed:{method}")
        self.plan_lengths.append(len(self.press_path))

    @staticmethod
    def _incoming_world(info: dict[str, Any]) -> np.ndarray:
        value = info.get("_collector_wrench_world")
        if value is None:
            raise RuntimeError(
                "Stamp causal-force expert requires "
                "average_physx_substep_wrench=True"
            )
        wrench = np.asarray(value, dtype=np.float32).reshape(-1)
        if wrench.shape != (6,) or not np.isfinite(wrench).all():
            raise RuntimeError(f"invalid incoming-joint world wrench: {wrench}")
        return wrench

    def _maybe_capture_free_baseline(self, wrench_world: np.ndarray) -> None:
        if (
            self.initialized
            and self.stage == "plan_prepress"
            and not self.queue
            and self.free_wrench_world is None
        ):
            self.free_wrench_world = wrench_world.copy()

    def _sensor_normal_force(self, base_env: Any, wrench_world: np.ndarray) -> float:
        if self.free_wrench_world is None:
            return 0.0
        paper_rotation = sapien_pose(base_env.paper.pose).to_transformation_matrix()[:3, :3]
        paper_normal = paper_rotation[:, 2]
        value = float(
            np.dot(self.free_wrench_world[:3] - wrench_world[:3], paper_normal)
        )
        return max(0.0, value * self.config.wrist_normal_to_contact_scale)

    def _observe_recovery(self, force: float) -> None:
        if not self.event_injected or self.recovered:
            return
        self.recovery_steps += 1
        self.min_sensor_force_after_event = min(self.min_sensor_force_after_event, force)
        self.max_sensor_force_after_event = max(self.max_sensor_force_after_event, force)
        if self.scenario == "underforce" and force <= 7.0:
            self.event_observed = True
        elif self.scenario == "overforce" and force >= 12.5:
            self.event_observed = True
        elif self.scenario == "contact_loss" and force <= 2.0:
            self.event_observed = True
        if self.event_observed and 8.5 <= force <= 11.5:
            self.recovery_stable_steps += 1
        else:
            self.recovery_stable_steps = 0
        if self.recovery_stable_steps >= self.config.recovery_stable_steps:
            self.recovered = True
            self.post_recovery_weight_steps = self.config.recovery_stable_steps

    def _should_inject(self, printed: bool, print_progress: float, force: float) -> bool:
        return bool(
            self.scenario != "nominal"
            and not self.event_injected
            and not self.queue
            and self.stage == "press_servo"
            and not printed
            and print_progress >= self.config.intervention_trigger_progress
            and 8.5 <= force <= 11.5
        )

    def _intervention_action(self, base_env: Any) -> np.ndarray:
        assert self.planner is not None
        if self.press_path is None:
            self._initialize_press_path(base_env)
        assert self.press_path is not None
        if self.scenario == "underforce":
            delta = -self.config.underforce_retreat_indices
        elif self.scenario == "overforce":
            delta = self.config.overforce_press_indices
        elif self.scenario == "contact_loss":
            self.press_path_index = 0
            delta = 0
        else:
            raise RuntimeError(f"no intervention is defined for {self.scenario}")
        self.press_path_index = int(
            np.clip(self.press_path_index + delta, 0, len(self.press_path) - 1)
        )
        arm_qpos = self.press_path[self.press_path_index]
        return np.concatenate(
            [arm_qpos, np.asarray([self.planner.gripper_state], dtype=np.float32)]
        )[None, :]

    def __call__(self, base_env: Any, info: dict[str, Any], step: int) -> np.ndarray:
        del step
        if not self.initialized:
            self._initialize(base_env)

        wrench_world = self._incoming_world(info)
        self._maybe_capture_free_baseline(wrench_world)
        stamp_xy = base_env.stamp.pose.p[0, :2].detach().cpu().numpy().copy()
        paper_xy = base_env.paper.pose.p[0, :2].detach().cpu().numpy().copy()
        privileged_force = scalar(info["press_force"])
        force = self._sensor_normal_force(base_env, wrench_world)
        lift_height = scalar(info["lift_height"])
        printed = bool_scalar(info["printed"])
        print_progress = scalar(info["print_progress"])
        stable_contact = bool_scalar(info["stable_contact"])
        paper_height_offset = scalar(info["planning_paper_height_offset"])
        self._observe_recovery(force)
        disturbance_active = self._should_inject(printed, print_progress, force)
        if disturbance_active:
            self.event_injected = True
        recovery_active = self.event_injected and not self.recovered
        if recovery_active:
            sample_weight = self.config.recovery_sample_weight
        elif self.post_recovery_weight_steps > 0:
            sample_weight = self.config.recovery_sample_weight
            self.post_recovery_weight_steps -= 1
        else:
            sample_weight = 1.0
        baseline = (
            self.free_wrench_world
            if self.free_wrench_world is not None
            else np.zeros(6, dtype=np.float32)
        )

        self.stage_trace.append(STAGE_IDS[self.stage])
        self.stamp_xy_trace.append(stamp_xy)
        self.paper_xy_trace.append(paper_xy)
        self.press_force_trace.append(force)
        self.lift_height_trace.append(lift_height)
        self.printed_trace.append(printed)
        self.print_progress_trace.append(print_progress)
        self.stable_contact_trace.append(stable_contact)
        self.press_lift_target_trace.append(self.press_lift_target)
        self.filtered_force_trace.append(
            force if self.filtered_force is None else self.filtered_force
        )
        self.press_path_index_trace.append(self.press_path_index)
        self.paper_height_offset_trace.append(paper_height_offset)
        self.sensor_force_trace.append(force)
        self.privileged_force_trace.append(privileged_force)
        self.incoming_wrench_world_trace.append(wrench_world.copy())
        self.incoming_wrench_baseline_world_trace.append(baseline.copy())
        self.scenario_id_trace.append(SCENARIO_IDS[self.scenario])
        self.disturbance_active_trace.append(disturbance_active)
        self.recovery_active_trace.append(recovery_active)
        self.action_loss_mask_trace.append(not disturbance_active)
        self.recovery_sample_weight_trace.append(sample_weight)

        if disturbance_active:
            return self._intervention_action(base_env)

        if self.queue:
            return self._queued_action()

        if self.stage == "plan_prepress":
            self.stage = "settle_prepress"
            self.dwell = 0

        if self.stage == "settle_prepress":
            self.dwell += 1
            if self.dwell >= self.config.prepress_settle_steps:
                self.stage = "plan_descend"
                self._queue_plan(base_env, self.config.descend_lift_m, "descend")
                return self._queued_action()
            return self._hold_action(base_env)

        if self.stage == "plan_descend":
            self.stage = "press_servo"

        if self.stage == "press_servo":
            if printed:
                self.stage = "post_print_force_hold"
                self.post_print_force_hold = 0
            else:
                return self._press_servo_action(base_env, force)

        if self.stage == "post_print_force_hold":
            filtered = force if self.filtered_force is None else self.filtered_force
            if 8.0 <= force <= 12.0 and 9.0 <= filtered <= 11.0:
                self.post_print_force_hold += 1
            else:
                self.post_print_force_hold = 0
            if self.post_print_force_hold >= self.config.post_print_force_hold_steps:
                self.stage = "plan_lift"
                self._queue_plan(base_env, self.config.lift_target_m, "lift")
                return self._queued_action()
            return self._press_servo_action(base_env, force)

        if self.stage == "plan_lift":
            self.stage = "settle_lift"
            self.dwell = 0

        self.dwell += 1
        return self._hold_action(base_env)

    def trace_arrays(self) -> dict[str, np.ndarray]:
        return {
            "stage_id": np.asarray(self.stage_trace, dtype=np.int8),
            "stamp_xy": np.asarray(self.stamp_xy_trace, dtype=np.float32),
            "paper_xy": np.asarray(self.paper_xy_trace, dtype=np.float32),
            "press_force": np.asarray(self.press_force_trace, dtype=np.float32),
            "lift_height": np.asarray(self.lift_height_trace, dtype=np.float32),
            "printed": np.asarray(self.printed_trace, dtype=bool),
            "print_progress": np.asarray(self.print_progress_trace, dtype=np.float32),
            "stable_contact": np.asarray(self.stable_contact_trace, dtype=bool),
            "press_lift_target": np.asarray(self.press_lift_target_trace, dtype=np.float32),
            "filtered_press_force": np.asarray(self.filtered_force_trace, dtype=np.float32),
            "press_path_index": np.asarray(self.press_path_index_trace, dtype=np.int32),
            "paper_height_offset": np.asarray(
                self.paper_height_offset_trace, dtype=np.float32
            ),
            "sensor_normal_force": np.asarray(self.sensor_force_trace, dtype=np.float32),
            "privileged_normal_force": np.asarray(
                self.privileged_force_trace, dtype=np.float32
            ),
            "incoming_wrench_world_mean": np.asarray(
                self.incoming_wrench_world_trace, dtype=np.float32
            ),
            "incoming_wrench_free_baseline_world": np.asarray(
                self.incoming_wrench_baseline_world_trace, dtype=np.float32
            ),
            "scenario_id": np.asarray(self.scenario_id_trace, dtype=np.int8),
            "disturbance_active": np.asarray(
                self.disturbance_active_trace, dtype=bool
            ),
            "recovery_active": np.asarray(self.recovery_active_trace, dtype=bool),
            "action_loss_mask": np.asarray(
                self.action_loss_mask_trace, dtype=bool
            ),
            "recovery_sample_weight": np.asarray(
                self.recovery_sample_weight_trace, dtype=np.float32
            ),
        }

    def diagnostics(self) -> dict[str, Any]:
        trace = self.trace_arrays()
        force = trace["sensor_normal_force"]
        privileged_force = trace["privileged_normal_force"]
        contact = force >= 0.35
        points = trace["stamp_xy"][contact]
        if len(points):
            pairwise = points[:, None, :] - points[None, :, :]
            diameter_mm = float(np.linalg.norm(pairwise, axis=-1).max() * 1000.0)
        else:
            diameter_mm = float("inf")
        print_contact = (
            contact
            & (trace["stage_id"] == STAGE_IDS["press_servo"])
            & (~trace["printed"])
        )
        print_points = trace["stamp_xy"][print_contact]
        if len(print_points):
            print_pairwise = print_points[:, None, :] - print_points[None, :, :]
            print_diameter_mm = float(
                np.linalg.norm(print_pairwise, axis=-1).max() * 1000.0
            )
        else:
            print_diameter_mm = float("inf")
        valid_print_contact = (
            (trace["print_progress"] > 0.0)
            & (~trace["printed"])
            & trace["stable_contact"]
        )
        valid_points = trace["stamp_xy"][valid_print_contact]
        if len(valid_points):
            valid_pairwise = valid_points[:, None, :] - valid_points[None, :, :]
            valid_diameter_mm = float(
                np.linalg.norm(valid_pairwise, axis=-1).max() * 1000.0
            )
        else:
            valid_diameter_mm = float("inf")
        printed_indices = np.flatnonzero(trace["printed"])
        if len(printed_indices):
            first_print = int(printed_indices[0])
            streak_start = max(0, first_print - 8)
            streak_points = trace["stamp_xy"][streak_start:first_print]
        else:
            streak_points = np.empty((0, 2), dtype=np.float32)
        if len(streak_points):
            streak_pairwise = streak_points[:, None, :] - streak_points[None, :, :]
            streak_diameter_mm = float(
                np.linalg.norm(streak_pairwise, axis=-1).max() * 1000.0
            )
        else:
            streak_diameter_mm = float("inf")
        in_target = (force >= 7.0) & (force <= 13.0)
        press_stage = (trace["stage_id"] == STAGE_IDS["press_servo"]) | (
            trace["stage_id"] == STAGE_IDS["post_print_force_hold"]
        )
        hold_stage = trace["stage_id"] == STAGE_IDS["post_print_force_hold"]
        target_loaded = press_stage & (force >= 9.0)

        def xy_diameter(mask: np.ndarray) -> float:
            selected = trace["stamp_xy"][mask]
            if len(selected) == 0:
                return float("inf")
            delta = selected[:, None, :] - selected[None, :, :]
            return float(np.linalg.norm(delta, axis=-1).max() * 1000.0)

        hold_force = force[hold_stage]
        press_force = force[press_stage]
        correlation_mask = contact | (privileged_force >= 0.35)
        correlation = 0.0
        if (
            correlation_mask.sum() >= 3
            and np.std(force[correlation_mask]) > 1e-6
            and np.std(privileged_force[correlation_mask]) > 1e-6
        ):
            correlation = float(
                np.corrcoef(
                    force[correlation_mask], privileged_force[correlation_mask]
                )[0, 1]
            )
        return {
            "collector_version": COLLECTOR_VERSION,
            "paper_height_offset_m": (
                float(trace["paper_height_offset"][0])
                if len(trace["paper_height_offset"])
                else 0.0
            ),
            "scenario": self.scenario,
            "scenario_id": SCENARIO_IDS[self.scenario],
            "event_injected": self.event_injected,
            "event_observed": self.event_observed,
            "recovered": self.recovered,
            "recovery_steps": self.recovery_steps,
            "min_sensor_force_after_event": (
                self.min_sensor_force_after_event
                if np.isfinite(self.min_sensor_force_after_event)
                else None
            ),
            "max_sensor_force_after_event": self.max_sensor_force_after_event,
            "sensor_privileged_force_correlation": correlation,
            "action_loss_mask_false_steps": int(
                np.count_nonzero(~trace["action_loss_mask"])
            ),
            "recovery_weighted_steps": int(
                np.count_nonzero(trace["recovery_sample_weight"] > 1.0)
            ),
            "expert_final_stage": self.stage,
            "planning_methods": self.plan_methods,
            "planning_path_lengths": self.plan_lengths,
            "planning_failures": self.plan_failures,
            "contact_samples": int(contact.sum()),
            "stamp_contact_xy_diameter_mm": diameter_mm,
            "stamp_print_contact_xy_diameter_mm": print_diameter_mm,
            "stamp_valid_print_xy_diameter_mm": valid_diameter_mm,
            "stamp_successful_print_streak_xy_diameter_mm": streak_diameter_mm,
            "max_press_force_n": float(force.max()) if len(force) else 0.0,
            "max_privileged_press_force_n": (
                float(privileged_force.max()) if len(privileged_force) else 0.0
            ),
            "minimum_lift_height_m": float(trace["lift_height"].min()),
            "final_press_lift_target_m": float(self.press_lift_target),
            "mean_contact_force_n": float(force[contact].mean()) if contact.any() else 0.0,
            "force_7_13n_ratio": float(in_target[contact].mean()) if contact.any() else 0.0,
            "press_mean_abs_delta_force_n": (
                float(np.abs(np.diff(press_force)).mean()) if len(press_force) > 1 else 0.0
            ),
            "post_print_hold_force_mean_n": (
                float(hold_force.mean()) if len(hold_force) else float("nan")
            ),
            "post_print_hold_force_std_n": (
                float(hold_force.std()) if len(hold_force) else float("inf")
            ),
            "post_print_hold_force_min_n": (
                float(hold_force.min()) if len(hold_force) else float("nan")
            ),
            "post_print_hold_force_max_n": (
                float(hold_force.max()) if len(hold_force) else float("nan")
            ),
            "post_print_hold_xy_diameter_mm": xy_diameter(hold_stage),
            "target_loaded_xy_diameter_mm": xy_diameter(target_loaded),
        }

    def close(self) -> None:
        if self.planner is not None:
            self.planner.close()


def encode_preview(episode_dir: Path, fps: int = 20) -> Path:
    cameras = sorted((episode_dir / "observations" / "rgb").iterdir())
    if not cameras:
        raise RuntimeError(f"No RGB camera data in {episode_dir}")
    output = episode_dir / "preview.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-framerate", str(fps),
            "-i", str(cameras[0] / "%06d.png"), "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-crf", "20", str(output),
        ],
        check=True,
    )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-mode", choices=("pd_joint_pos", "pd_ee_delta_pose"), default=CONTROL_MODE)
    parser.add_argument("--num-episodes", type=int, default=1000)
    parser.add_argument("--seed-min", type=int, default=2026081800)
    parser.add_argument("--seed-max", type=int, default=2026089999)
    parser.add_argument("--num-steps", type=int, default=240)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--scenario-offset",
        type=int,
        default=0,
        help="balanced scenario schedule offset, useful for multi-GPU shards",
    )
    parser.add_argument("--global-schedule-size", type=int, default=1000)
    parser.add_argument(
        "--schedule-offset",
        type=int,
        default=None,
        help="global accepted-episode offset; defaults to --scenario-offset",
    )
    parser.add_argument(
        "--wrench-source",
        choices=(
            collector.WRENCH_SOURCE_INCOMING_JOINT,
            collector.WRENCH_SOURCE_CONTACT_AGGREGATION,
        ),
        default=collector.WRENCH_SOURCE_INCOMING_JOINT,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            REPO_ROOT
            / "task_force"
            / "datasets"
            / "planning_pd_ee_delta_pose"
            / "stamping"
        ),
    )
    parser.add_argument("--max-contact-xy-mm", type=float, default=2.5)
    parser.add_argument("--max-force-n", type=float, default=24.0)
    parser.add_argument("--max-hold-force-std-n", type=float, default=1.5)
    parser.add_argument("--max-target-loaded-xy-mm", type=float, default=2.5)
    parser.add_argument("--min-sensor-force-correlation", type=float, default=0.90)
    parser.add_argument("--skip-preview", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def write_summary(path: Path, args: argparse.Namespace, attempts: int, episodes: list[dict[str, Any]]) -> None:
    payload = {
        "created_at": datetime.now().astimezone().isoformat(),
        "env_id": ENV_ID,
        "collector_version": COLLECTOR_VERSION,
        "collection_pipeline": "mplib_free_space_plus_causal_mean5_force_recovery_servo",
        "contact_servo_force_field": "previous-control incoming_joint PhysX-substep mean",
        "control_mode": CONTROL_MODE,
        "obs_mode": "rgbd",
        "sim_backend": f"physx_cuda:{args.gpu}",
        "render_backend": f"sapien_cuda:{args.gpu}",
        "gpu": args.gpu,
        "force_torque_source": args.wrench_source,
        "force_torque_timing": "pre_action",
        "force_torque_aggregation": "previous_control_interval_physx_substep_mean",
        "force_torque_first_frame": "zero_no_previous_control_interval",
        "force_torque_substeps_per_control": 5,
        "scenario_schedule": list(SCENARIOS),
        "scenario_offset": int(args.scenario_offset) % len(SCENARIOS),
        "global_schedule_size": args.global_schedule_size,
        "schedule_offset": args.schedule_offset,
        "global_schedule_range": [
            args.schedule_offset,
            args.schedule_offset + args.num_episodes,
        ],
        "planning_task_definition": {
            "force_window_n": [8.0, 12.0],
            "print_hold_steps": 12,
            "post_print_force_hold_steps": 8,
            "terminal_hold_steps": 8,
            "overforce_failure_n": 28.0,
            "paper_height_offset_range_m": [0.0, 0.0035],
            },
        "scenario_counts": {
            scenario: sum(record["scenario"] == scenario for record in episodes)
            for scenario in SCENARIOS
        },
        "action_loss_mask_semantics": (
            "false only on externally injected intervention actions; "
            "sensor-driven recovery actions remain supervised"
        ),
        "recovery_sample_weight_semantics": (
            "upweights sensor-driven recovery and immediate post-recovery actions"
        ),
        "phase_timing": "pre_action",
        "phase_labels": {str(key): value for key, value in collector.PHASE_LABELS.items()},
        "phase_criteria": PHASE_CRITERIA,
        "target_success_episodes": args.num_episodes,
        "attempts": attempts,
        "success_episodes": len(episodes),
        "planning_config": asdict(PlanningConfig()),
        "quality_limits": {
            "max_contact_xy_mm": args.max_contact_xy_mm,
            "max_force_n": args.max_force_n,
            "max_hold_force_std_n": args.max_hold_force_std_n,
            "max_target_loaded_xy_mm": args.max_target_loaded_xy_mm,
            "min_sensor_force_correlation": args.min_sensor_force_correlation,
        },
        "episodes": episodes,
    }
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    os.replace(temp, path)


def main() -> None:
    global CONTROL_MODE
    args = parse_args()
    if args.schedule_offset is None:
        args.schedule_offset = args.scenario_offset
    if args.schedule_offset != args.scenario_offset:
        raise ValueError("schedule and scenario offsets must match")
    if (
        args.schedule_offset < 0
        or args.schedule_offset + args.num_episodes > args.global_schedule_size
    ):
        raise ValueError("shard schedule range lies outside global schedule")
    CONTROL_MODE = args.control_mode
    if args.num_episodes <= 0 or args.num_steps <= 0:
        raise ValueError("num episodes/steps must be positive")
    if args.wrench_source != collector.WRENCH_SOURCE_INCOMING_JOINT:
        raise ValueError(
            "force-identifiable Stamp collection requires --wrench-source incoming_joint"
        )
    torch.cuda.set_device(args.gpu)
    out_root = args.output_dir.resolve()
    dataset_dir = out_root if out_root.name == TASK_NAME else out_root / TASK_NAME
    records: list[dict[str, Any]] = []
    attempts = 0
    first_seed = args.seed_min
    if dataset_dir.exists() and not args.resume:
        raise FileExistsError(f"Refusing to overwrite existing {dataset_dir}")
    if dataset_dir.exists() and args.resume:
        summary_path = dataset_dir / "dataset_summary.json"
        if summary_path.is_file():
            previous = json.loads(summary_path.read_text())
            if previous.get("collector_version") != COLLECTOR_VERSION:
                raise RuntimeError("cannot resume an incompatible collector version")
            if int(previous.get("schedule_offset", -1)) != args.schedule_offset:
                raise RuntimeError("cannot resume with a different schedule offset")
            records = list(previous.get("episodes", []))
            attempts = int(previous.get("attempts", len(records)))
            if records:
                first_seed = max(
                    args.seed_min,
                    max(int(record["seed"]) for record in records) + 1,
                )
        elif (dataset_dir / "episodes").exists() and any(
            (dataset_dir / "episodes").iterdir()
        ):
            raise RuntimeError(
                "cannot safely resume: episodes exist but dataset_summary.json is missing"
            )
    episodes_dir = dataset_dir / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=args.resume)

    raw_env = gym.make(
        ENV_ID,
        num_envs=1,
        reconfiguration_freq=1,
        obs_mode="rgbd",
        control_mode=CONTROL_MODE,
        reward_mode="dense",
        render_mode="rgb_array",
        sim_backend=f"physx_cuda:{args.gpu}",
        render_backend=f"sapien_cuda:{args.gpu}",
        keep_gripper_gently_closed=True,
    )
    if isinstance(raw_env.action_space, gym.spaces.Dict):
        raw_env = FlattenActionSpaceWrapper(raw_env)
    raw_env = FlattenRGBDObservationWrapper(raw_env, rgb=True, depth=True, state=True)
    env = ManiSkillVectorEnv(
        raw_env, 1, auto_reset=False, ignore_terminations=True, record_metrics=True
    )
    base_env = collector._base_env(env)
    config = PlanningConfig()
    try:
        for seed in range(first_seed, args.seed_max + 1):
            if len(records) >= args.num_episodes:
                break
            attempts += 1
            global_position = args.schedule_offset + len(records)
            scenario = SCENARIOS[global_position % len(SCENARIOS)]
            expert = StampingMotionPlanningExpert(env, config, scenario=scenario)
            action_provider = adapt_action_provider(expert, CONTROL_MODE)
            print(
                f"[attempt {attempts}] seed={seed} scenario={scenario} "
                f"saved={len(records)}/{args.num_episodes}",
                flush=True,
            )
            try:
                episode_data, meta = collector.run_single_episode(
                    agent=None,
                    rgbd_env=env,
                    state_env=None,
                    base_env=base_env,
                    num_steps=args.num_steps,
                    seed=seed,
                    episode_id=len(records) + 1,
                    task_name=TASK_NAME,
                    control_mode=CONTROL_MODE,
                    obs_mode="rgbd",
                    wrench_source=args.wrench_source,
                    auxiliary_wrench_sources=(
                        collector.WRENCH_SOURCE_CONTACT_AGGREGATION,
                    ),
                    action_provider=action_provider,
                    average_physx_substep_wrench=True,
                    zero_initial_wrench=True,
                    stop_on_success=False,
                    stop_condition=lambda _env, _info, _step, step_success: bool(
                        step_success
                        and expert.stage == "settle_lift"
                        and expert.dwell >= config.final_settle_steps
                    ),
                )
            except Exception as exc:
                print(f"  reject: planner/controller error: {exc}", flush=True)
                traceback.print_exc()
                expert.close()
                continue
            episode_data["phase"] = normalize_motionplanning_phases(
                episode_data["phase"], expert.stage_trace
            )
            diagnostics = expert.diagnostics()
            expert.close()
            scenario_ok = (
                diagnostics["action_loss_mask_false_steps"] == 0
                if scenario == "nominal"
                else (
                    diagnostics["event_injected"]
                    and diagnostics["event_observed"]
                    and diagnostics["recovered"]
                    and diagnostics["action_loss_mask_false_steps"] == 1
                    and diagnostics["recovery_weighted_steps"] > 0
                )
            )
            quality_ok = (
                bool(meta["success"])
                and scenario_ok
                and diagnostics["contact_samples"] > 0
                and diagnostics["stamp_successful_print_streak_xy_diameter_mm"]
                <= args.max_contact_xy_mm
                and diagnostics["max_privileged_press_force_n"] <= args.max_force_n
                and diagnostics["sensor_privileged_force_correlation"]
                >= args.min_sensor_force_correlation
                and 9.0 <= diagnostics["post_print_hold_force_mean_n"] <= 11.0
                and diagnostics["post_print_hold_force_std_n"]
                <= args.max_hold_force_std_n
                and diagnostics["target_loaded_xy_diameter_mm"]
                <= args.max_target_loaded_xy_mm
            )
            if not quality_ok:
                print(
                    "  reject: "
                    f"success={meta['success']} final_streak_drift={diagnostics['stamp_successful_print_streak_xy_diameter_mm']:.3f}mm "
                    f"scenario={scenario} scenario_ok={scenario_ok} "
                    f"valid_print_drift={diagnostics['stamp_valid_print_xy_diameter_mm']:.3f}mm "
                    f"print_drift={diagnostics['stamp_print_contact_xy_diameter_mm']:.3f}mm "
                    f"all_contact_drift={diagnostics['stamp_contact_xy_diameter_mm']:.3f}mm "
                    f"sensor_peak={diagnostics['max_press_force_n']:.2f}N "
                    f"direct_peak={diagnostics['max_privileged_press_force_n']:.2f}N "
                    f"corr={diagnostics['sensor_privileged_force_correlation']:.3f} "
                    f"hold={diagnostics['post_print_hold_force_mean_n']:.2f}±"
                    f"{diagnostics['post_print_hold_force_std_n']:.2f}N "
                    f"loaded_xy={diagnostics['target_loaded_xy_diameter_mm']:.3f}mm "
                    f"min_lift={diagnostics['minimum_lift_height_m']:.4f}m "
                    f"target={diagnostics['final_press_lift_target_m']:.4f}m "
                    f"stage={diagnostics['expert_final_stage']}",
                    flush=True,
                )
                continue

            episode_id = len(records) + 1
            meta.update(diagnostics)
            meta.update(
                {
                    "episode_id": episode_id,
                    "attempt_id": attempts,
                    "global_schedule_position": global_position,
                    "collector_version": COLLECTOR_VERSION,
                    "collection_pipeline": "mplib_free_space_plus_causal_mean5_force_recovery_servo",
                    "planning_config": asdict(config),
                    "sim_backend": f"physx_cuda:{args.gpu}",
                    "render_backend": f"sapien_cuda:{args.gpu}",
                }
            )
            episode_dir = collector._save_episode_atomically(
                episodes_dir, episode_id, episode_data, meta, expert.trace_arrays()
            )
            preview = None if args.skip_preview else encode_preview(episode_dir)
            digest = trajectory_digest(episode_dir)
            record = {
                "episode_id": episode_id,
                "attempt_id": attempts,
                "seed": seed,
                "global_schedule_position": global_position,
                "num_steps": int(meta["num_steps"]),
                "preview": str(preview.relative_to(dataset_dir)) if preview else None,
                "trajectory_sha256": digest,
                **diagnostics,
            }
            records.append(record)
            write_summary(dataset_dir / "dataset_summary.json", args, attempts, records)
            print(
                f"  saved episode_{episode_id:06d}: steps={meta['num_steps']} "
                f"scenario={scenario} "
                f"final_streak_drift={diagnostics['stamp_successful_print_streak_xy_diameter_mm']:.3f}mm "
                f"hold={diagnostics['post_print_hold_force_mean_n']:.2f}±"
                f"{diagnostics['post_print_hold_force_std_n']:.2f}N "
                f"loaded_xy={diagnostics['target_loaded_xy_diameter_mm']:.3f}mm",
                flush=True,
            )
    finally:
        env.close()

    write_summary(dataset_dir / "dataset_summary.json", args, attempts, records)
    if len(records) != args.num_episodes:
        raise RuntimeError(f"Collected {len(records)}/{args.num_episodes} accepted episodes")
    print(f"[DONE] {len(records)} episodes saved to {dataset_dir}", flush=True)


if __name__ == "__main__":
    main()
