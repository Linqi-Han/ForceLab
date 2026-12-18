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
import json
import os
import sys
import traceback
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import sapien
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
from mani_skill.examples.motionplanning.panda.motionplanner import (
    PandaArmMotionPlanningSolver,
)
from mani_skill.utils.wrappers.flatten import (
    FlattenActionSpaceWrapper,
    FlattenRGBDObservationWrapper,
)
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

import trajectory_recorder as collector
from mani_skill.trajectory.utils.actions.conversion import delta_pose_to_pd_ee_delta
from planning_pd_ee_delta_pose import JointTargetToEEDeltaPose


class ReferenceAdapter(JointTargetToEEDeltaPose):

    def __call__(self, base_env: Any, info: dict[str, Any], step: int) -> np.ndarray:
        joint_action = np.asarray(self.joint_target_provider(base_env, info, step), dtype=np.float32).reshape(-1)
        if getattr(base_env, "_hold_reference", False):
            base_env._hold_reference = False
            return np.r_[np.zeros(6), joint_action[7]][None].astype(np.float32)
        if self.arm_controller is None:
            self._initialize(base_env)
            q = base_env.agent.robot.get_qpos()[0].cpu().numpy().copy()
            self.pin_model.compute_forward_kinematics(q)
            pose = self.pin_model.get_link_pose(self.move_group_link_id)
            self.fk_to_world = self.arm_controller.ee_link.pose.sp * sapien.Pose(pose[:3], pose[3:]).inv()
        q = self.arm_controller.reference_full_qpos[0].cpu().numpy().copy()
        q[:7] = joint_action[:7]
        self.pin_model.compute_forward_kinematics(q)
        pose = self.pin_model.get_link_pose(self.move_group_link_id)
        target = self.arm_controller.articulation.pose.sp.inv() * self.fk_to_world * sapien.Pose(pose[:3], pose[3:])
        prev = self.arm_controller._target_pose.sp
        delta = sapien.Pose(target.p - prev.p, (prev * target.inv()).q)
        arm_action = np.asarray(delta_pose_to_pd_ee_delta(self.arm_controller, delta), dtype=np.float32)
        if np.max(np.abs(arm_action)) > 1.0001:
            raise RuntimeError("Reference action exceeds controller limits")
        return np.r_[arm_action, joint_action[7]][None].astype(np.float32)


def adapt_action_provider(provider: Any, control_mode: str) -> ReferenceAdapter:
    if control_mode != "pd_ee_delta_pose":
        raise ValueError("WeightSorting requires the persistent TCP controller")
    return ReferenceAdapter(provider)
import task_force; task_force.register_all_forcelab_tasks()
from task_force.envs.weight_sorting import SENSOR_SPEC


ENV_ID = "WeightSorting"
TASK_NAME = "weight_sorting"
CONTROL_MODE = "pd_ee_delta_pose"
COLLECTOR_VERSION = "weight_sorting"
WEIGHT_LEVELS_KG = [0.20, 0.40, 0.80, 1.00]
DEFAULT_GLOBAL_SCHEDULE_SIZE = 1000
PAIR_COMBINATIONS = ((0, 2), (0, 3), (1, 2), (1, 3))
FORCE_ROUTE_THRESHOLD_N = 5.75
FORCE_ROUTE_WINDOW = 16
MAX_FIRST_SUCCESS_STEP = 325

STAGE_IDS = {
    "plan_pregrasp": 0,
    "plan_grasp": 1,
    "close_gripper": 2,
    "plan_lift": 3,
    "weigh_hold_low": 4,
    "plan_weigh_pulse": 5,
    "weigh_hold_high": 6,
    "plan_commit": 7,
    "plan_transport": 8,
    "above_zone_hold": 9,
    "plan_lower": 10,
    "release": 11,
    "settle": 12,
}
STAGE_LABELS = {str(value): key for key, value in STAGE_IDS.items()}
PHASE_CRITERIA = {
    "0": {"label": "free_space", "criterion": "not grasped and TCP-to-peg >= 60 mm"},
    "1": {"label": "pre_contact", "criterion": "not grasped and TCP-to-peg < 60 mm"},
    "2": {"label": "contact", "criterion": "peg grasped or already in the correct zone"},
}


def scalar(value: Any) -> float:
    if torch.is_tensor(value):
        return float(value.detach().reshape(-1)[0].cpu().item())
    return float(np.asarray(value).reshape(-1)[0])


def bool_scalar(value: Any) -> bool:
    return bool(scalar(value) > 0.5)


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
    pregrasp_offset_m: float = 0.075
    grasp_z_offset_m: float = 0.046
    lift_bottom_clearance_m: float = 0.095
    transport_bottom_clearance_m: float = 0.115
    place_bottom_clearance_m: float = 0.003
    place_target_local_x_m: float = 0.0
    place_target_local_y_m: float = 0.0
    route_commit_distance_m: float = 0.052
    close_ramp_steps: int = 24
    close_settle_steps: int = 2
    common_gripper_command: float = -0.38
    weigh_hold_low_steps: int = 16
    weigh_hold_high_steps: int = 16
    above_zone_hold_steps: int = 5
    release_ramp_steps: int = 10
    release_open_hold_steps: int = 6
    final_settle_steps: int = 12
    grasp_path_time_scale: float = 1.62
    loaded_path_time_scale: float = 0.92
    transport_path_time_scale: float = 0.84
    place_path_time_scale: float = 0.78
    joint_vel_scale: float = 0.70
    joint_acc_scale: float = 0.70
    max_segment_steps: int = 65


def randomized_planning_config(seed: int) -> PlanningConfig:
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x57534754]))
    nominal = PlanningConfig()
    return replace(
        nominal,
        pregrasp_offset_m=float(rng.uniform(0.070, 0.085)),
        lift_bottom_clearance_m=float(rng.uniform(0.082, 0.110)),
        transport_bottom_clearance_m=float(rng.uniform(0.108, 0.122)),
        place_bottom_clearance_m=float(rng.uniform(0.0020, 0.0040)),
        place_target_local_x_m=float(rng.uniform(-0.018, 0.018)),
        place_target_local_y_m=float(rng.uniform(-0.018, 0.018)),
        route_commit_distance_m=float(rng.uniform(0.045, 0.060)),
        weigh_hold_low_steps=16,
        weigh_hold_high_steps=16,
        above_zone_hold_steps=int(rng.integers(4, 7)),
        grasp_path_time_scale=float(rng.uniform(1.52, 1.72)),
        loaded_path_time_scale=float(rng.uniform(1.30, 1.50)),
        transport_path_time_scale=float(rng.uniform(1.00, 1.20)),
        place_path_time_scale=float(rng.uniform(0.85, 1.00)),
    )


class WeightSortingMotionPlanningExpert:

    def __init__(
        self,
        env: ManiSkillVectorEnv,
        config: PlanningConfig,
        *,
        start_post_weigh: bool = False,
        route_override: bool | None = None,
    ):
        self.env = env
        self.config = config
        self.initialized = False
        self.start_post_weigh = bool(start_post_weigh)
        self.route_override = route_override
        self.planner: PandaArmMotionPlanningSolver | None = None
        self.stage = "plan_pregrasp"
        self.queue: list[np.ndarray] = []
        self.dwell = 0
        self.grasp_pose: sapien.Pose | None = None
        self.tcp_to_peg: sapien.Pose | None = None
        self.pending_transport_pose: sapien.Pose | None = None
        self.active_gripper_command = self.config.common_gripper_command
        self.plan_methods: list[str] = []
        self.plan_lengths: list[int] = []
        self.plan_failures: list[str] = []
        self.stage_trace: list[int] = []
        self.peg_pos_trace: list[np.ndarray] = []
        self.tcp_pos_trace: list[np.ndarray] = []
        self.grasped_trace: list[bool] = []
        self.correct_zone_trace: list[bool] = []
        self.wrong_zone_trace: list[bool] = []
        self.mass_index_trace: list[int] = []
        self.mass_kg_trace: list[float] = []
        self.left_finger_force_trace: list[float] = []
        self.right_finger_force_trace: list[float] = []
        self.nonfinger_gripper_force_trace: list[float] = []
        self.wrench_trace: list[np.ndarray] = []
        self.policy_sensor_trace = []
        self.reference_qpos_trace = []
        self.latch_trace = []
        self.force_route_score_n = float("nan")
        self.force_predicted_heavy: bool | None = None
        self.branch_step: int | None = None

    def _grasp_geometry(self, base_env: Any) -> tuple[sapien.Pose, sapien.Pose]:
        peg = sapien_pose(base_env.peg.pose)
        tcp_rotation = sapien_pose(base_env.agent.tcp.pose).to_transformation_matrix()[:3, :3]
        closing = np.asarray(tcp_rotation[:, 1], dtype=np.float64)
        closing[2] = 0.0
        if np.linalg.norm(closing) < 1e-6:
            table_q = sapien.Pose(q=base_env._table_yaw_quat())
            closing = table_q.to_transformation_matrix()[:3, 1]
        closing /= max(float(np.linalg.norm(closing)), 1e-8)
        approaching = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
        center = peg.p.copy()
        center[2] += self.config.grasp_z_offset_m
        grasp = base_env.agent.build_grasp_pose(approaching, closing, center)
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

    def _initialize_post_weigh(self, base_env: Any) -> None:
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
        self.active_gripper_command = self.config.common_gripper_command
        self.planner.gripper_state = self.active_gripper_command
        self.tcp_to_peg = sapien_pose(base_env.agent.tcp.pose).inv() * sapien_pose(
            base_env.peg.pose
        )
        if self.route_override is None:
            raise RuntimeError("post-weigh expert requires a measured-force route")
        self.force_predicted_heavy = bool(self.route_override)
        self._begin_route(base_env, self.force_predicted_heavy)
        self.initialized = True

    def _queue_pose(
        self,
        target: sapien.Pose,
        label: str,
        gripper: float,
        time_scale: float = 1.0,
    ) -> None:
        assert self.planner is not None
        self.planner.gripper_state = float(gripper)
        result = self.planner.move_to_pose_with_screw(target, dry_run=True)
        method = "screw"
        if result == -1:
            if label == "grasp":
                self.plan_failures.append(label)
                raise RuntimeError("Straight-line vertical-peg grasp is infeasible")
            result = self.planner.move_to_pose_with_RRTConnect(target, dry_run=True)
            method = "rrt_connect"
        if result == -1:
            self.plan_failures.append(label)
            raise RuntimeError(f"MPlib failed to plan WeightSorting {label}")
        positions = np.asarray(result["position"], dtype=np.float32)
        if positions.ndim != 2 or positions.shape[1] != 7:
            raise RuntimeError(f"Unexpected MPlib path shape: {positions.shape}")
        desired = min(
            self.config.max_segment_steps,
            int(np.ceil(max(0, len(positions) - 1) * time_scale)) + 1,
        )
        if len(positions) > 1 and desired != len(positions):
            old_t = np.arange(len(positions), dtype=np.float64)
            new_t = np.linspace(0.0, len(positions) - 1, desired)
            positions = np.stack(
                [np.interp(new_t, old_t, positions[:, j]) for j in range(7)], axis=1
            ).astype(np.float32)
        self.queue = [row.copy() for row in positions]
        self.plan_methods.append(f"{label}:{method}")
        self.plan_lengths.append(len(self.queue))

    def _queued_action(self) -> np.ndarray:
        assert self.planner is not None and self.queue
        return np.concatenate(
            [self.queue.pop(0), np.asarray([self.planner.gripper_state], dtype=np.float32)]
        )[None, :]

    @staticmethod
    def _hold_action(base_env: Any, gripper: float) -> np.ndarray:
        base_env._hold_reference = True
        arm = base_env.agent.controller.controllers["arm"]._target_qpos[0].detach().cpu().numpy().astype(np.float32)
        return np.concatenate([arm, np.asarray([gripper], dtype=np.float32)])[None, :]

    def _smooth_close_command(self) -> float:
        assert self.planner is not None
        progress = min(1.0, self.dwell / max(1, self.config.close_ramp_steps))
        smooth = progress * progress * (3.0 - 2.0 * progress)
        return float(
            self.planner.OPEN
            + (self.config.common_gripper_command - self.planner.OPEN) * smooth
        )

    def _smooth_open_command(self) -> float:
        assert self.planner is not None
        progress = min(1.0, self.dwell / max(1, self.config.release_ramp_steps))
        smooth = progress * progress * (3.0 - 2.0 * progress)
        return float(
            self.active_gripper_command
            + (self.planner.OPEN - self.active_gripper_command) * smooth
        )

    def _target_tcp_for_peg(self, target_peg: sapien.Pose) -> sapien.Pose:
        assert self.tcp_to_peg is not None
        return target_peg * self.tcp_to_peg.inv()

    def _target_peg_pose(self, base_env: Any, center: np.ndarray) -> sapien.Pose:
        current = sapien_pose(base_env.peg.pose)
        return sapien.Pose(np.asarray(center, dtype=np.float64), current.q)

    def _zone_target(self, base_env: Any, heavy: bool) -> np.ndarray:
        target = base_env.zone_center_world(heavy)[0]
        if torch.is_tensor(target):
            target = target.detach().cpu().numpy()
        target = np.asarray(target, dtype=np.float64).copy()
        yaw = float(base_env.table_yaw)
        c, s = float(np.cos(yaw)), float(np.sin(yaw))
        dx = self.config.place_target_local_x_m
        dy = self.config.place_target_local_y_m
        target[0] += c * dx - s * dy
        target[1] += s * dx + c * dy
        target[2] = (
            float(base_env.table_height)
            + float(base_env.peg_half_length)
            + self.config.transport_bottom_clearance_m
        )
        return target

    def _begin_route(self, base_env: Any, heavy: bool) -> None:
        assert self.planner is not None and self.tcp_to_peg is not None
        current = sapien_pose(base_env.peg.pose)
        final_target = self._zone_target(base_env, heavy)
        direction = final_target[:2] - current.p[:2]
        direction /= max(float(np.linalg.norm(direction)), 1e-8)
        commit = current.p.copy()
        commit[:2] += direction * self.config.route_commit_distance_m
        commit[2] = final_target[2]
        self.pending_transport_pose = self._target_tcp_for_peg(
            sapien.Pose(final_target, current.q)
        )
        self.stage = "plan_commit"
        if not self.start_post_weigh:
            self.branch_step = max(0, len(self.stage_trace) - 1)
        self._queue_pose(
            self._target_tcp_for_peg(sapien.Pose(commit, current.q)),
            "route_commit",
            self.active_gripper_command,
            self.config.transport_path_time_scale,
        )

    def _measured_route(self) -> bool:
        stages = np.asarray(self.stage_trace, dtype=np.int8)
        mask = np.isin(
            stages,
            [STAGE_IDS["weigh_hold_low"], STAGE_IDS["weigh_hold_high"]],
        )
        samples = np.asarray(self.wrench_trace, dtype=np.float32)[mask]
        if len(samples) < FORCE_ROUTE_WINDOW:
            raise RuntimeError(
                f"only {len(samples)} stable wrench samples before route; "
                f"need {FORCE_ROUTE_WINDOW}"
            )
        norms = np.linalg.norm(samples[-FORCE_ROUTE_WINDOW:, :3], axis=1)
        self.force_route_score_n = float(np.median(norms))
        self.force_predicted_heavy = self.force_route_score_n > FORCE_ROUTE_THRESHOLD_N
        return bool(self.force_predicted_heavy)

    def _trace(self, base_env: Any, info: dict[str, Any]) -> None:
        self.policy_sensor_trace.append({k:v[0].cpu().numpy().copy() for k,v in base_env.policy_proprioception().items()})
        self.latch_trace.append(base_env.grasp_latches[0] is not None)
        self.reference_qpos_trace.append(base_env.agent.controller.controllers["arm"]._target_qpos[0].detach().cpu().numpy().copy())
        self.stage_trace.append(STAGE_IDS[self.stage])
        self.peg_pos_trace.append(sapien_pose(base_env.peg.pose).p.copy())
        self.tcp_pos_trace.append(sapien_pose(base_env.agent.tcp.pose).p.copy())
        left_force = base_env.scene.get_pairwise_contact_forces(
            base_env.agent.finger1_link, base_env.peg
        )
        right_force = base_env.scene.get_pairwise_contact_forces(
            base_env.agent.finger2_link, base_env.peg
        )
        nonfinger_force = 0.0
        for link_name in ("panda_hand", "panda_hand_tcp", "panda_link7", "panda_link8"):
            link = base_env.agent.robot.links_map.get(link_name)
            if link is None:
                continue
            force = base_env.scene.get_pairwise_contact_forces(link, base_env.peg)
            nonfinger_force = max(
                nonfinger_force, scalar(torch.linalg.vector_norm(force, dim=-1))
            )
        self.left_finger_force_trace.append(
            scalar(torch.linalg.vector_norm(left_force, dim=-1))
        )
        self.right_finger_force_trace.append(
            scalar(torch.linalg.vector_norm(right_force, dim=-1))
        )
        self.nonfinger_gripper_force_trace.append(nonfinger_force)
        self.grasped_trace.append(bool_scalar(info.get("is_grasped")))
        self.correct_zone_trace.append(bool_scalar(info.get("in_correct_zone")))
        self.wrong_zone_trace.append(bool_scalar(info.get("in_wrong_zone")))
        self.mass_index_trace.append(int(round(scalar(info.get("weight_index")))))
        self.mass_kg_trace.append(scalar(info.get("peg_mass_kg")))
        wrench = np.asarray(
            info.get("_collector_wrench", np.zeros(6, dtype=np.float32)),
            dtype=np.float32,
        ).reshape(-1)
        if wrench.shape != (6,):
            raise RuntimeError(f"unexpected causal wrench shape {wrench.shape}")
        self.wrench_trace.append(wrench.copy())

    def __call__(self, base_env: Any, info: dict[str, Any], step: int) -> np.ndarray:
        del step
        if not self.initialized:
            if self.start_post_weigh:
                self._initialize_post_weigh(base_env)
            else:
                self._initialize(base_env)
        assert self.planner is not None
        self._trace(base_env, info)
        grasped = bool_scalar(info.get("is_grasped"))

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
            command = self._smooth_close_command()
            minimum = self.config.close_ramp_steps + self.config.close_settle_steps
            if self.dwell <= minimum:
                return self._hold_action(base_env, command)
            if not grasped:
                raise RuntimeError("Panda failed to grasp the vertical peg")
            self.active_gripper_command = self.config.common_gripper_command
            self.planner.gripper_state = self.active_gripper_command
            self.tcp_to_peg = sapien_pose(base_env.agent.tcp.pose).inv() * sapien_pose(
                base_env.peg.pose
            )
            current = sapien_pose(base_env.peg.pose)
            target = current.p.copy()
            target[2] = (
                float(base_env.table_height)
                + float(base_env.peg_half_length)
                + self.config.lift_bottom_clearance_m
            )
            self.stage = "plan_lift"
            self._queue_pose(
                self._target_tcp_for_peg(self._target_peg_pose(base_env, target)),
                "lift",
                self.active_gripper_command,
                self.config.loaded_path_time_scale,
            )
            return self._queued_action()

        if self.stage == "plan_lift":
            if not grasped:
                raise RuntimeError("Peg dropped during lift")
            self.stage = "weigh_hold_low"
            self.dwell = 0

        if self.stage == "weigh_hold_low":
            if not grasped:
                raise RuntimeError("Peg dropped during low weighing hold")
            self.dwell += 1
            if self.dwell <= self.config.weigh_hold_low_steps:
                return self._hold_action(base_env, self.active_gripper_command)
            self.stage = "weigh_hold_high"
            self.dwell = 0
            return self._hold_action(base_env, self.active_gripper_command)

        if self.stage == "weigh_hold_high":
            if not grasped:
                raise RuntimeError("Peg dropped during high weighing hold")
            self.dwell += 1
            if self.dwell <= self.config.weigh_hold_high_steps:
                return self._hold_action(base_env, self.active_gripper_command)

            heavy = self._measured_route()
            hidden_heavy = bool_scalar(base_env.is_heavy_episode)
            if heavy != hidden_heavy:
                raise RuntimeError(
                    f"measured-force route mismatch score={self.force_route_score_n:.3f}N "
                    f"predicted_heavy={heavy} hidden_heavy={hidden_heavy}"
                )
            self._begin_route(base_env, heavy)
            return self._queued_action()

        if self.stage == "plan_commit":
            if not grasped:
                raise RuntimeError("Peg dropped during route commit")
            self.stage = "plan_transport"
            assert self.pending_transport_pose is not None
            self._queue_pose(
                self.pending_transport_pose,
                "transport",
                self.active_gripper_command,
                self.config.transport_path_time_scale,
            )
            return self._queued_action()

        if self.stage == "plan_transport":
            if not grasped:
                raise RuntimeError("Peg dropped during transport")
            self.stage = "above_zone_hold"
            self.dwell = 0

        if self.stage == "above_zone_hold":
            if not grasped:
                raise RuntimeError("Peg dropped during above-zone hold")
            self.dwell += 1
            if self.dwell <= self.config.above_zone_hold_steps:
                return self._hold_action(base_env, self.active_gripper_command)
            current = sapien_pose(base_env.peg.pose)
            target = current.p.copy()
            target[2] = (
                float(base_env.table_height)
                + float(base_env.peg_half_length)
                + self.config.place_bottom_clearance_m
            )
            self.stage = "plan_lower"
            self._queue_pose(
                self._target_tcp_for_peg(sapien.Pose(target, current.q)),
                "lower",
                self.active_gripper_command,
                self.config.place_path_time_scale,
            )
            return self._queued_action()

        if self.stage == "plan_lower":
            if not grasped:
                raise RuntimeError("Peg dropped before release")
            self.stage = "release"
            self.dwell = 0

        if self.stage == "release":
            self.dwell += 1
            command = self._smooth_open_command()
            if self.dwell <= (
                self.config.release_ramp_steps
                + self.config.release_open_hold_steps
            ):
                return self._hold_action(base_env, command)
            self.planner.gripper_state = self.planner.OPEN
            self.stage = "settle"
            self.dwell = 0

        self.dwell += 1
        return self._hold_action(base_env, self.planner.OPEN)

    def diagnostics(self, wrench: np.ndarray | None = None) -> dict[str, Any]:
        stages = np.asarray(self.stage_trace, dtype=np.int8)
        low_mask = stages == STAGE_IDS["weigh_hold_low"]
        high_mask = stages == STAGE_IDS["weigh_hold_high"]
        release_mask = stages == STAGE_IDS["release"]
        settle_mask = stages == STAGE_IDS["settle"]
        result: dict[str, Any] = {
            "expert_final_stage": self.stage,
            "planning_methods": self.plan_methods,
            "planning_path_lengths": self.plan_lengths,
            "planning_failures": self.plan_failures,
            "weight_index": self.mass_index_trace[0] if self.mass_index_trace else -1,
            "peg_mass_kg": self.mass_kg_trace[0] if self.mass_kg_trace else float("nan"),
            "is_heavy": bool(self.mass_index_trace and self.mass_index_trace[0] >= 2),
            "grasped_steps": int(np.count_nonzero(self.grasped_trace)),
            "weigh_hold_low_steps": int(np.count_nonzero(low_mask)),
            "weigh_hold_high_steps": int(np.count_nonzero(high_mask)),
            "release_steps": int(np.count_nonzero(release_mask)),
            "settle_steps": int(np.count_nonzero(settle_mask)),
            "final_grasped": bool(self.grasped_trace[-1]) if self.grasped_trace else True,
            "correct_zone_steps": int(np.count_nonzero(self.correct_zone_trace)),
            "wrong_zone_steps": int(np.count_nonzero(self.wrong_zone_trace)),
            "force_route_threshold_n": FORCE_ROUTE_THRESHOLD_N,
            "force_route_score_n": self.force_route_score_n,
            "force_predicted_heavy": self.force_predicted_heavy,
            "branch_step": self.branch_step,
            "initial_peg_pos_m": (
                self.peg_pos_trace[0].astype(float).tolist()
                if self.peg_pos_trace
                else []
            ),
            "initial_tcp_pos_m": (
                self.tcp_pos_trace[0].astype(float).tolist()
                if self.tcp_pos_trace
                else []
            ),
        }
        peg_pos = np.asarray(self.peg_pos_trace, dtype=np.float32)
        tcp_pos = np.asarray(self.tcp_pos_trace, dtype=np.float32)
        transport_mask = stages == STAGE_IDS["plan_transport"]
        if transport_mask.any():
            relative_z = peg_pos[:, 2] - tcp_pos[:, 2]
            transport_relative_z = relative_z[transport_mask]
            result.update(
                {
                    "transport_relative_z_slip_mm": float(
                        abs(transport_relative_z[-1] - transport_relative_z[0]) * 1000.0
                    ),
                    "transport_relative_z_range_mm": float(
                        np.ptp(transport_relative_z) * 1000.0
                    ),
                }
            )
        else:
            result.update(
                {
                    "transport_relative_z_slip_mm": float("nan"),
                    "transport_relative_z_range_mm": float("nan"),
                }
            )
        left = np.asarray(self.left_finger_force_trace, dtype=np.float32)
        right = np.asarray(self.right_finger_force_trace, dtype=np.float32)
        nonfinger = np.asarray(self.nonfinger_gripper_force_trace, dtype=np.float32)
        close_mask = stages == STAGE_IDS["close_gripper"]
        grasp_contact_mask = close_mask | np.asarray(self.grasped_trace, dtype=bool)
        if len(left):
            finger_max = np.maximum(left, right)
            sensing_stage_ids = {
                STAGE_IDS["close_gripper"],
                STAGE_IDS["plan_lift"],
                STAGE_IDS["weigh_hold_low"],
                STAGE_IDS["weigh_hold_high"],
            }
            sensing_mask = np.isin(stages, list(sensing_stage_ids))
            post_classification_mask = np.isin(
                stages,
                [
                    STAGE_IDS["plan_commit"],
                    STAGE_IDS["plan_transport"],
                    STAGE_IDS["above_zone_hold"],
                    STAGE_IDS["plan_lower"],
                ],
            )
            result.update(
                {
                    "left_finger_force_peak_n": float(left.max()),
                    "right_finger_force_peak_n": float(right.max()),
                    "finger_force_peak_n": float(finger_max.max()),
                    "nonfinger_gripper_contact_force_peak_n": float(
                        nonfinger.max()
                    ),
                    "nonfinger_gripper_contact_steps": int(
                        np.count_nonzero(nonfinger > 0.05)
                    ),
                    "sensing_finger_force_peak_n": (
                        float(finger_max[sensing_mask].max())
                        if sensing_mask.any()
                        else 0.0
                    ),
                    "post_classification_finger_force_peak_n": (
                        float(finger_max[post_classification_mask].max())
                        if post_classification_mask.any()
                        else 0.0
                    ),
                    "grasp_contact_finger_force_mean_n": (
                        float(finger_max[grasp_contact_mask].mean())
                        if grasp_contact_mask.any()
                        else 0.0
                    ),
                }
            )
        if wrench is not None and len(wrench) == len(stages):
            wrench = np.asarray(wrench, dtype=np.float32)
            force_norm = np.linalg.norm(wrench[:, :3], axis=1)
            torque_norm = np.linalg.norm(wrench[:, 3:], axis=1)
            weigh_mask = low_mask | high_mask
            approach_mask = stages == STAGE_IDS["plan_grasp"]
            result.update(
                {
                    "episode_force_peak_n": float(force_norm.max()),
                    "episode_torque_peak_nm": float(torque_norm.max()),
                    "weigh_force_mean_n": (
                        float(force_norm[weigh_mask].mean()) if weigh_mask.any() else float("nan")
                    ),
                    "weigh_force_std_n": (
                        float(force_norm[weigh_mask].std()) if weigh_mask.any() else float("nan")
                    ),
                    "weigh_torque_mean_nm": (
                        float(torque_norm[weigh_mask].mean()) if weigh_mask.any() else float("nan")
                    ),
                    "grasp_approach_wrist_force_peak_n": (
                        float(force_norm[approach_mask].max())
                        if approach_mask.any()
                        else 0.0
                    ),
                }
            )
        return result

    def trace_arrays(self) -> dict[str, np.ndarray]:
        return {
            "stage_id": np.asarray(self.stage_trace, dtype=np.int8),
            "peg_pos": np.asarray(self.peg_pos_trace, dtype=np.float32),
            "tcp_pos": np.asarray(self.tcp_pos_trace, dtype=np.float32),
            "is_grasped": np.asarray(self.grasped_trace, dtype=bool),
            "in_correct_zone": np.asarray(self.correct_zone_trace, dtype=bool),
            "in_wrong_zone": np.asarray(self.wrong_zone_trace, dtype=bool),
            "weight_index": np.asarray(self.mass_index_trace, dtype=np.int8),
            "peg_mass_kg": np.asarray(self.mass_kg_trace, dtype=np.float32),
            "left_finger_contact_force_n": np.asarray(
                self.left_finger_force_trace, dtype=np.float32
            ),
            "right_finger_contact_force_n": np.asarray(
                self.right_finger_force_trace, dtype=np.float32
            ),
            "nonfinger_gripper_contact_force_n": np.asarray(
                self.nonfinger_gripper_force_trace, dtype=np.float32
            ),
            "causal_wrench": np.asarray(self.wrench_trace, dtype=np.float32),
        }

    def close(self) -> None:
        if self.planner is not None:
            self.planner.close()


class ReplayPrefixThenRoute:

    def __init__(
        self,
        env: ManiSkillVectorEnv,
        config: PlanningConfig,
        prefix_actions: np.ndarray,
        prefix_stage_ids: np.ndarray,
        control_mode: str,
    ) -> None:
        self.prefix_actions = np.asarray(prefix_actions, dtype=np.float32)
        self.prefix_stage_ids = np.asarray(prefix_stage_ids, dtype=np.int8)
        if len(self.prefix_actions) != len(self.prefix_stage_ids):
            raise ValueError("prefix action/stage length mismatch")
        self.route_expert = WeightSortingMotionPlanningExpert(
            env,
            config,
            start_post_weigh=True,
        )
        self.route_provider = adapt_action_provider(self.route_expert, control_mode)
        self.wrench_history: list[np.ndarray] = []
        self.route_started = False
        self.branch_step = len(self.prefix_actions)

    def __call__(self, base_env: Any, info: dict[str, Any], step: int) -> np.ndarray:
        wrench = np.asarray(
            info.get("_collector_wrench", np.zeros(6, dtype=np.float32)),
            dtype=np.float32,
        ).reshape(6)
        self.wrench_history.append(wrench.copy())
        if step < self.branch_step:
            stage_id = int(self.prefix_stage_ids[step])
            self.route_expert.stage = STAGE_LABELS[str(stage_id)]
            self.route_expert._trace(base_env, info)
            return self.prefix_actions[step : step + 1].copy()

        if not self.route_started:
            if len(self.wrench_history) < FORCE_ROUTE_WINDOW:
                raise RuntimeError("insufficient replayed wrench history")
            score = float(
                np.median(
                    np.linalg.norm(
                        np.asarray(self.wrench_history[-FORCE_ROUTE_WINDOW:])[:, :3],
                        axis=1,
                    )
                )
            )
            predicted_heavy = score > FORCE_ROUTE_THRESHOLD_N
            hidden_heavy = bool_scalar(base_env.is_heavy_episode)
            if predicted_heavy != hidden_heavy:
                raise RuntimeError(
                    f"replayed measured-force route mismatch score={score:.3f}N "
                    f"predicted_heavy={predicted_heavy} hidden_heavy={hidden_heavy}"
                )
            self.route_expert.route_override = predicted_heavy
            self.route_expert.force_route_score_n = score
            self.route_expert.force_predicted_heavy = predicted_heavy
            self.route_expert.branch_step = self.branch_step
            self.route_started = True
        return self.route_provider(base_env, info, step)

    def diagnostics(self, wrench: np.ndarray | None = None) -> dict[str, Any]:
        result = self.route_expert.diagnostics(wrench)
        result["branch_step"] = self.branch_step
        return result

    def trace_arrays(self) -> dict[str, np.ndarray]:
        return self.route_expert.trace_arrays()

    @property
    def stage(self) -> str:
        return self.route_expert.stage

    @property
    def dwell(self) -> int:
        return self.route_expert.dwell

    def close(self) -> None:
        self.route_expert.close()


def pair_for_group(group_id: int) -> tuple[int, int]:
    return PAIR_COMBINATIONS[group_id % len(PAIR_COMBINATIONS)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect light/heavy paired WeightSorting demonstrations"
    )
    parser.add_argument(
        "--control-mode",
        choices=("pd_ee_delta_pose",),
        default=CONTROL_MODE,
    )
    parser.add_argument("--num-episodes", type=int, default=1000)
    parser.add_argument("--seed-min", type=int, default=2026086000)
    parser.add_argument("--seed-max", type=int, default=2026999999)
    parser.add_argument(
        "--global-schedule-size", type=int, default=DEFAULT_GLOBAL_SCHEDULE_SIZE
    )
    parser.add_argument("--schedule-offset", type=int, default=0)
    parser.add_argument("--num-steps", type=int, default=340)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            REPO_ROOT
            / "task_force"
            / "datasets"
            / "planning_pd_ee_delta_pose"
            / "weight_sorting"
        ),
    )
    parser.add_argument(
        "--wrench-source",
        choices=(
            collector.WRENCH_SOURCE_INCOMING_JOINT,
            collector.WRENCH_SOURCE_CONTACT_AGGREGATION,
        ),
        default=collector.WRENCH_SOURCE_INCOMING_JOINT,
    )
    parser.add_argument("--skip-preview", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-approach-wrist-force-n", type=float, default=5.0)
    parser.add_argument("--max-sensing-finger-contact-force-n", type=float, default=18.0)
    parser.add_argument("--max-finger-contact-force-n", type=float, default=18.0)
    parser.add_argument("--max-transport-relative-z-slip-mm", type=float, default=6.0)
    parser.add_argument(
        "--max-nonfinger-gripper-contact-force-n", type=float, default=1.0
    )
    parser.add_argument("--servo-kp", type=float, default=1000000.)
    parser.add_argument("--servo-kd", type=float, default=2000.)
    parser.add_argument("--servo-ki", type=float, default=0.)
    parser.add_argument("--evaluation-seed", type=int)
    parser.add_argument("--evaluation-block", type=int, default=3)
    parser.add_argument("--save-failed-traces", action="store_true")
    return parser.parse_args()


def write_summary(
    path: Path, args: argparse.Namespace, attempts: int, records: list[dict[str, Any]]
) -> None:
    counts = {str(i): 0 for i in range(4)}
    for record in records:
        counts[str(int(record["weight_index"]))] += 1
    payload = {
        "created_at": datetime.now().astimezone().isoformat(),
        "env_id": ENV_ID,
        "collector_version": COLLECTOR_VERSION,
        "collection_pipeline": (
            "same_scene_light_heavy_pair_exact_policy_action_prefix_"
            "physical_pi_servo_real_rgb_proprio_wrench_then_"
            "measured_force_route_commit_hover_release_settle"
        ),
        "control_mode": args.control_mode,
        "action_semantics": "normalized_delta_of_persistent_tcp_reference_plus_gripper" if args.control_mode == "pd_ee_delta_pose" else "absolute_joint_target_plus_gripper",
        "obs_mode": "rgbd",
        "force_torque_source": args.wrench_source,
        "force_torque_timing": "pre_action",
        "force_torque_aggregation": "previous_control_interval_physx_substep_mean",
        "force_torque_first_frame": "zero_no_previous_control_interval",
        "force_torque_substeps_per_control": 10,
        "force_torque_raw_substeps_hz": 200,
        "force_torque_raw_substeps_timing": "post_action_control_interval",
        "phase_timing": "pre_action",
        "phase_labels": {str(k): v for k, v in collector.PHASE_LABELS.items()},
        "phase_criteria": PHASE_CRITERIA,
        "expert_stage_labels": STAGE_LABELS,
        "weight_levels_kg": WEIGHT_LEVELS_KG,
        "light_weight_indices": [0, 1],
        "heavy_weight_indices": [2, 3],
        "light_target": "green",
        "heavy_target": "red",
        "expert_route_source": "median_last_16_causal_wrist_force_norm",
        "force_route_threshold_n": FORCE_ROUTE_THRESHOLD_N,
        "common_gripper_command_for_all_weights": PlanningConfig().common_gripper_command,
        "stop_on_first_success": False,
        "pair_grouping": (
            "same_seed_scene_and_planning_config_one_light_one_heavy; "
            "pair combinations cycle (0,2),(0,3),(1,2),(1,3)"
        ),
        "pair_group_size": 2,
        "pair_group_count": len(records) // 2,
        "balanced_weight_schedule": "four light-heavy pair combinations cycle equally",
        "grasp_model": "fixed_joint_latch_after_physical_grasp_release_on_open",
        "peg_inertia": "solid_cylinder_mass_consistent",
        "finger_friction": 6.0,
        "substep_reference_interpolation": True,
        "controller_protocol": "persistent_tcp_target_reference_ik_pi_no_mass_or_force_feedback",
        "exact_shared_policy_action_prefix": True,
        "global_schedule_size": args.global_schedule_size,
        "schedule_offset": args.schedule_offset,
        "weight_counts": counts,
        "target_success_episodes": args.num_episodes,
        "evaluation_seed": args.evaluation_seed,
        "attempts": attempts,
        "success_episodes": len(records),
        "planning_config_nominal": asdict(PlanningConfig()),
        "planning_randomization": {
            "per_pair_group_seeded": True,
            "pregrasp_offset_m": [0.070, 0.085],
            "lift_bottom_clearance_m": [0.082, 0.110],
            "transport_bottom_clearance_m": [0.108, 0.122],
            "place_bottom_clearance_m": [0.002, 0.004],
            "place_target_local_xy_m": [-0.018, 0.018],
            "route_commit_distance_m": [0.045, 0.060],
            "weigh_hold_low_steps": 16,
            "weigh_hold_high_steps": 16,
            "above_zone_hold_steps_inclusive": [4, 6],
            "release_ramp_steps": 10,
            "release_open_hold_steps": 6,
            "final_settle_steps": 12,
            "grasp_path_time_scale": [1.52, 1.72],
            "loaded_path_time_scale": [1.30, 1.50],
            "transport_path_time_scale": [1.00, 1.20],
            "place_path_time_scale": [0.85, 1.00],
        },
        "environment_randomization": {
            "peg_spawn_local_x_half_extent_m": 0.020,
            "peg_spawn_local_y_half_extent_m": 0.035,
            "robot_init_qpos_noise_rad": 0.02,
        },
        "quality_thresholds": {
            "max_approach_wrist_force_n": args.max_approach_wrist_force_n,
            "max_sensing_finger_contact_force_n": (
                args.max_sensing_finger_contact_force_n
            ),
            "max_finger_contact_force_n": args.max_finger_contact_force_n,
            "max_transport_relative_z_slip_mm": (
                args.max_transport_relative_z_slip_mm
            ),
            "max_nonfinger_gripper_contact_force_n": (
                args.max_nonfinger_gripper_contact_force_n
            ),
        },
        "sim_backend": f"physx_cuda:{args.gpu}",
        "render_backend": f"sapien_cuda:{args.gpu}",
        "gpu": args.gpu,
        "sensor_spec": SENSOR_SPEC,
        "servo": {"kp": args.servo_kp, "kd": args.servo_kd, "ki": args.servo_ki},
        "episodes": records,
    }
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    os.replace(temp, path)


def main() -> None:
    args = parse_args()
    group_size = 2
    if args.num_episodes <= 0 or args.num_episodes % group_size:
        raise ValueError("num_episodes must be a positive multiple of two")
    if args.global_schedule_size <= 0 or args.global_schedule_size % group_size:
        raise ValueError("global_schedule_size must be a positive multiple of two")
    if args.schedule_offset % group_size:
        raise ValueError("schedule_offset must start at a pair boundary")
    if args.schedule_offset < 0 or (
        args.schedule_offset + args.num_episodes > args.global_schedule_size
    ):
        raise ValueError(
            "schedule slice is outside the global schedule: "
            f"offset={args.schedule_offset} episodes={args.num_episodes} "
            f"global={args.global_schedule_size}"
        )
    torch.cuda.set_device(args.gpu)
    out_root = args.output_dir.resolve()
    dataset_dir = out_root if out_root.name == TASK_NAME else out_root / TASK_NAME
    episodes_dir = dataset_dir / "episodes"
    records: list[dict[str, Any]] = []
    attempts = 0
    rollouts_attempted = 0
    successful_rollouts = 0

    if dataset_dir.exists() and not args.resume:
        raise FileExistsError(f"Refusing to overwrite {dataset_dir}")
    if args.resume:
        summary_path = dataset_dir / "dataset_summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"Cannot resume without {summary_path}")
        previous = json.loads(summary_path.read_text())
        if previous.get("collector_version") != COLLECTOR_VERSION:
            raise RuntimeError("Refusing to resume a dataset from another collector")
        records = list(previous.get("episodes", []))
        attempts = int(previous.get("attempts", 0))
        if len(list(episodes_dir.glob("episode_*"))) != len(records):
            raise RuntimeError("Resume summary/episode directory count mismatch")
    else:
        episodes_dir.mkdir(parents=True)

    raw_env = gym.make(
        ENV_ID,
        num_envs=1,
        reconfiguration_freq=1,
        obs_mode="rgbd",
        control_mode=args.control_mode,
        reward_mode="dense",
        render_mode="rgb_array",
        servo_kp=args.servo_kp, servo_kd=args.servo_kd, servo_ki=args.servo_ki,
        sim_backend=f"physx_cuda:{args.gpu}",
        render_backend=f"sapien_cuda:{args.gpu}",
    )
    if isinstance(raw_env.action_space, gym.spaces.Dict):
        raw_env = FlattenActionSpaceWrapper(raw_env)
    raw_env = FlattenRGBDObservationWrapper(raw_env, rgb=True, depth=True, state=True)
    env = ManiSkillVectorEnv(
        raw_env, 1, auto_reset=False, ignore_terminations=True, record_metrics=True
    )
    base_env = collector._base_env(env)

    def run_member(
        *,
        seed: int,
        desired_weight_index: int,
        active: WeightSortingMotionPlanningExpert | ReplayPrefixThenRoute,
        action_provider: Any,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
        episode_data, meta = collector.run_single_episode(
            agent=None,
            rgbd_env=env,
            state_env=None,
            base_env=base_env,
            num_steps=args.num_steps,
            seed=seed,
            episode_id=len(records) + 1,
            task_name=TASK_NAME,
            control_mode=args.control_mode,
            obs_mode="rgbd",
            wrench_source=args.wrench_source,
            action_provider=action_provider,
            reset_options={"reconfigure": True, "weight_index": desired_weight_index},
            average_physx_substep_wrench=True,
            zero_initial_wrench=True,
            strict_collection_errors=True,
            record_depth=False,
            rgb_png_compress_level=1,
            stop_on_success=False,
            stop_condition=(
                lambda _base, _info, _step, _success: (
                    active.stage == "settle"
                    and active.dwell > randomized_config.final_settle_steps
                )
            ),
        )
        wrench = np.asarray(episode_data["force_torque"]["ee_force"], dtype=np.float32)
        diagnostics = active.diagnostics(wrench)
        traces = active.trace_arrays()
        traced_expert = active.route_expert if isinstance(active, ReplayPrefixThenRoute) else active
        traces["reference_qpos"] = np.stack(traced_expert.reference_qpos_trace)
        traces["rigid_grasp_latched"] = np.asarray(traced_expert.latch_trace,dtype=bool)
        sensor_trace = traced_expert.policy_sensor_trace
        if len(sensor_trace) != len(episode_data["actions"]):
            raise RuntimeError("Policy sensor/action alignment mismatch")
        for key in episode_data["proprio"]:
            traces["raw_"+key] = np.asarray(episode_data["proprio"][key]).copy()
            episode_data["proprio"][key] = np.stack([frame[key] for frame in sensor_trace])
        meta["sensor_spec"] = SENSOR_SPEC
        meta["raw_state_audit_path"] = "observations/expert/raw_*.npy"
        success_steps = np.flatnonzero(np.asarray(episode_data["success"], dtype=bool))
        diagnostics["first_success_step"] = (
            int(success_steps[0]) + 1 if len(success_steps) else args.num_steps + 1
        )
        return episode_data, meta, traces, diagnostics

    def quality_ok(
        desired_weight_index: int,
        meta: dict[str, Any],
        diagnostics: dict[str, Any],
        config: PlanningConfig,
    ) -> bool:
        return bool(
            bool(meta["success"])
            and diagnostics["weight_index"] == desired_weight_index
            and diagnostics["grasped_steps"] > 0
            and diagnostics["weigh_hold_low_steps"] >= config.weigh_hold_low_steps
            and diagnostics["weigh_hold_high_steps"] >= config.weigh_hold_high_steps
            and diagnostics["correct_zone_steps"] > 0
            and diagnostics["wrong_zone_steps"] == 0
            and diagnostics["expert_final_stage"] == "settle"
            and diagnostics["release_steps"]
            >= config.release_ramp_steps + config.release_open_hold_steps
            and diagnostics["settle_steps"] >= config.final_settle_steps
            and not diagnostics["final_grasped"]
            and diagnostics["first_success_step"] <= MAX_FIRST_SUCCESS_STEP
            and diagnostics["force_predicted_heavy"]
            == (desired_weight_index >= 2)
            and diagnostics["grasp_approach_wrist_force_peak_n"]
            <= args.max_approach_wrist_force_n
            and diagnostics["sensing_finger_force_peak_n"]
            <= args.max_sensing_finger_contact_force_n
            and diagnostics["finger_force_peak_n"] <= args.max_finger_contact_force_n
            and diagnostics["transport_relative_z_slip_mm"]
            <= args.max_transport_relative_z_slip_mm
            and diagnostics["nonfinger_gripper_contact_force_peak_n"]
            <= args.max_nonfinger_gripper_contact_force_n
        )

    if args.evaluation_seed is None:
        scene_seeds = range(args.seed_min + attempts, args.seed_max + 1)
    else:
        scene_seeds = [int(np.random.SeedSequence([args.evaluation_seed,0x5756,i+args.evaluation_block*1000]).generate_state(1)[0] % (2**31-1)) for i in range(10)]
    try:
        for seed in scene_seeds:
            if len(records) >= args.num_episodes:
                break
            attempts += 1
            group_start_position = args.schedule_offset + (2*(attempts-1) if args.evaluation_seed is not None else len(records))
            pair_group_id = group_start_position // group_size
            randomized_config = randomized_planning_config(seed)
            pair = pair_for_group(pair_group_id)
            canonical_member = pair_group_id % 2
            collection_order = [pair[canonical_member], pair[1 - canonical_member]]
            print(
                f"[group attempt {attempts}] group={pair_group_id} "
                f"seed={seed} pair={pair} canonical_weight={collection_order[0]} "
                f"saved={len(records)}/{args.num_episodes}",
                flush=True,
            )
            pending: dict[
                int,
                tuple[
                    dict[str, Any], dict[str, Any], dict[str, np.ndarray], dict[str, Any]
                ],
            ] = {}
            group_ok = True
            canonical_data: dict[str, Any] | None = None
            canonical_actions: np.ndarray | None = None
            canonical_stage_ids: np.ndarray | None = None
            branch_step: int | None = None
            for order_index, desired_weight_index in enumerate(collection_order):
                rollouts_attempted += 1
                if order_index == 0 or canonical_actions is None:
                    active: WeightSortingMotionPlanningExpert | ReplayPrefixThenRoute = (
                        WeightSortingMotionPlanningExpert(env, randomized_config)
                    )
                    action_provider = adapt_action_provider(active, args.control_mode)
                else:
                    assert canonical_actions is not None
                    assert canonical_stage_ids is not None
                    active = ReplayPrefixThenRoute(
                        env,
                        randomized_config,
                        canonical_actions,
                        canonical_stage_ids,
                        args.control_mode,
                    )
                    action_provider = active
                try:
                    episode_data, meta, traces, diagnostics = run_member(
                        seed=seed,
                        desired_weight_index=desired_weight_index,
                        active=active,
                        action_provider=action_provider,
                    )
                except Exception as exc:
                    print(
                        f"  reject whole group at weight={desired_weight_index}: "
                        f"{type(exc).__name__}: {exc!r}",
                        flush=True,
                    )
                    traceback.print_exc()
                    if args.save_failed_traces:
                        fail_dir = dataset_dir / 'rejected_diagnostics'
                        fail_dir.mkdir(exist_ok=True)
                        np.savez_compressed(fail_dir / f'{seed}_{desired_weight_index}.npz', **active.trace_arrays())
                        try:
                            from PIL import Image
                            frame=base_env.render_rgb_array()
                            if torch.is_tensor(frame):frame=frame.detach().cpu().numpy()
                            if frame.ndim==4:frame=frame[0]
                            Image.fromarray(frame.astype(np.uint8)).save(fail_dir/f'{seed}_{desired_weight_index}.png')
                        except Exception:
                            pass
                    group_ok = False
                    active.close()
                    with (dataset_dir / "attempts.jsonl").open("a") as audit_file:
                        audit_file.write(json.dumps({"seed":seed,"group":pair_group_id,"weight_index":desired_weight_index,"accepted":False,"success":False,"error":repr(exc)})+"\n")
                    if args.evaluation_seed is not None:
                        continue
                    break
                active.close()
                successful_rollouts += int(bool(meta['success']))
                with (dataset_dir / "attempts.jsonl").open("a") as audit_file:
                    audit_file.write(json.dumps({"seed":seed,"group":pair_group_id,"weight_index":desired_weight_index,"success":bool(meta['success']),"accepted":quality_ok(desired_weight_index,meta,diagnostics,randomized_config),**diagnostics})+"\n")
                if not quality_ok(
                    desired_weight_index, meta, diagnostics, randomized_config
                ):
                    print(
                        "  reject whole group: "
                        f"weight={desired_weight_index} success={meta['success']} "
                        f"first_success={diagnostics['first_success_step']} "
                        f"stage={diagnostics['expert_final_stage']} "
                        f"release/settle={diagnostics['release_steps']}/{diagnostics['settle_steps']} "
                        f"final_grasped={diagnostics['final_grasped']} "
                        f"correct/wrong={diagnostics['correct_zone_steps']}/{diagnostics['wrong_zone_steps']} "
                        f"sensing_finger_peak={diagnostics.get('sensing_finger_force_peak_n', float('nan')):.2f}N "
                        f"finger_peak={diagnostics.get('finger_force_peak_n', float('nan')):.2f}N "
                        f"transport_slip={diagnostics.get('transport_relative_z_slip_mm', float('nan')):.2f}mm "
                        f"nonfinger_peak={diagnostics.get('nonfinger_gripper_contact_force_peak_n', float('nan')):.2f}N",
                        flush=True,
                    )
                    group_ok = False
                    if args.evaluation_seed is None:
                        break
                pending[desired_weight_index] = (episode_data, meta, traces, diagnostics)
                if order_index == 0:
                    branch_step = int(diagnostics["branch_step"])
                    if branch_step < FORCE_ROUTE_WINDOW:
                        raise RuntimeError(f"invalid branch step {branch_step}")
                    canonical_data = episode_data
                    canonical_actions = np.asarray(episode_data["actions"][:branch_step]).copy()
                    canonical_stage_ids = np.asarray(traces["stage_id"][:branch_step]).copy()

            if group_ok and len(pending) == group_size:
                initial_pegs = np.asarray(
                    [pending[index][3]["initial_peg_pos_m"] for index in pair],
                    dtype=np.float64,
                )
                initial_tcps = np.asarray(
                    [pending[index][3]["initial_tcp_pos_m"] for index in pair],
                    dtype=np.float64,
                )
                if not (
                    np.allclose(initial_pegs, initial_pegs[0], atol=1e-6, rtol=0.0)
                    and np.allclose(initial_tcps, initial_tcps[0], atol=1e-6, rtol=0.0)
                ):
                    print("  reject whole group: initial scene mismatch", flush=True)
                    group_ok = False
                assert canonical_data is not None and branch_step is not None
                ref0=pending[pair[0]][2]["reference_qpos"][:branch_step+1]
                ref1=pending[pair[1]][2]["reference_qpos"][:branch_step+1]
                if not np.array_equal(ref0,ref1):
                    raise RuntimeError(f"Reference qpos prefix mismatch: {np.max(np.abs(ref0-ref1))}")
                latch0=pending[pair[0]][2]['rigid_grasp_latched'][:branch_step+1]
                latch1=pending[pair[1]][2]['rigid_grasp_latched'][:branch_step+1]
                if not (np.array_equal(latch0,latch1) and np.all(latch0[-16:])):
                    print('reject whole group: unmatched or absent rigid grasp latch',flush=True)
                    group_ok=False
                paired_pose_errors={}
                for key in ('tcp_pos','peg_pos'):
                    v0=pending[pair[0]][2][key][:branch_step+1]
                    v1=pending[pair[1]][2][key][:branch_step+1]
                    distance=np.linalg.norm(v0-v1,axis=1)*1000.
                    paired_pose_errors[key+'_prefix_pair_max_mm']=float(distance.max())
                    paired_pose_errors[key+'_hold_pair_max_mm']=float(distance[-16:].max())
                pose_ok=(paired_pose_errors['tcp_pos_prefix_pair_max_mm']<=0.5
                         and paired_pose_errors['peg_pos_prefix_pair_max_mm']<=0.5
                         and paired_pose_errors['peg_pos_hold_pair_max_mm']<=0.2)
                if not pose_ok:
                    print('reject whole group: physical pose mismatch',paired_pose_errors,flush=True)
                    group_ok=False
                with (dataset_dir/'pair_checks.jsonl').open('a') as audit_file:
                    audit_file.write(json.dumps({'seed':seed,'accepted':group_ok,**paired_pose_errors})+'\n')
                for desired_weight_index in pair:
                    episode_data, _, traces, diagnostics = pending[desired_weight_index]
                    diagnostics.update(paired_pose_errors)
                    if not np.array_equal(
                        np.asarray(episode_data["actions"][:branch_step]),
                        np.asarray(canonical_data["actions"][:branch_step]),
                    ):
                        raise RuntimeError("stored policy action prefix is not exact")
                    traces["route_label"] = np.full(
                        len(episode_data["actions"]), desired_weight_index >= 2, dtype=bool
                    )
                    diagnostics["branch_step"] = branch_step
                    diagnostics["grasp_model"] = "fixed_joint_latch_after_physical_grasp_release_on_open"
                    diagnostics["exact_shared_policy_action_prefix"] = True

            if not group_ok:
                write_summary(
                    dataset_dir / "dataset_summary.json", args, attempts, records
                )
                continue

            new_records: list[dict[str, Any]] = []
            for member_index, desired_weight_index in enumerate(pair):
                episode_data, meta, traces, diagnostics = pending[desired_weight_index]
                episode_id = len(records) + member_index + 1
                schedule_position = group_start_position + member_index
                meta.update(
                    {
                        **diagnostics,
                        "episode_id": episode_id,
                        "evaluation_seed": args.evaluation_seed,
                        "attempt_id": attempts,
                        "pair_group_id": pair_group_id,
                        "pair_group_member": member_index,
                        "weight_schedule_position": schedule_position,
                        "env_id": ENV_ID,
                        "collector_version": COLLECTOR_VERSION,
                        "pair_weight_indices": list(pair),
                        "canonical_weight_index": collection_order[0],
                        "expert_route_source": "measured_causal_wrist_force",
                        "common_gripper_command_for_all_weights": randomized_config.common_gripper_command,
                        "planning_config": asdict(randomized_config),
                        "wrench_source": args.wrench_source,
                        "stop_on_first_success": False,
                    }
                )
                episode_dir = collector.save_episode_atomically(
                    episodes_dir, episode_id, episode_data, meta, traces
                )
                preview = None
                if not args.skip_preview:
                    preview_path = collector.encode_preview(episode_dir)
                    preview = str(preview_path.relative_to(dataset_dir))
                new_records.append(
                    {
                        "episode_id": episode_id,
                        "evaluation_seed": args.evaluation_seed,
                        "attempt_id": attempts,
                        "seed": seed,
                        "pair_group_id": pair_group_id,
                        "pair_group_member": member_index,
                        "weight_schedule_position": schedule_position,
                        "num_steps": int(meta["num_steps"]),
                        "preview": preview,
                        **diagnostics,
                    }
                )
            records.extend(new_records)
            write_summary(dataset_dir / "dataset_summary.json", args, attempts, records)
            print(
                f"  saved complete group={pair_group_id} seed={seed} "
                f"pair={pair} branch_step={branch_step} "
                f"episodes={new_records[0]['episode_id']}..{new_records[-1]['episode_id']} "
                f"steps={[record['num_steps'] for record in new_records]} "
                f"first_success={[record['first_success_step'] for record in new_records]}",
                flush=True,
            )
    finally:
        env.close()

    write_summary(dataset_dir / "dataset_summary.json", args, attempts, records)
    if args.evaluation_seed is not None:
        assert rollouts_attempted == 20, rollouts_attempted
        (dataset_dir / "evaluation.json").write_text(json.dumps({"evaluation_seed":args.evaluation_seed,"evaluation_block":args.evaluation_block,"planned_episodes":20,"actual_episodes":rollouts_attempted,"successful_rollouts":successful_rollouts,"accepted_episodes":len(records),"pairs_attempted":attempts,"all_passed":len(records)==20},indent=2)+"\n")
        return
    if len(records) != args.num_episodes:
        raise RuntimeError(f"Collected {len(records)}/{args.num_episodes} episodes")
    print(f"[DONE] {len(records)} episodes saved to {dataset_dir}", flush=True)


if __name__ == "__main__":
    main()
