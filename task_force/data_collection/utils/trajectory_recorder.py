from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_DC_DIR = _Path(__file__).resolve().parent
_REPO_ROOT = _DC_DIR.parents[2]
_UTILS_DIR = _DC_DIR
for _p in (_REPO_ROOT, _REPO_ROOT / "ManiSkill", _UTILS_DIR):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))


import os
import sys
import json
import shutil
import subprocess
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Union

import numpy as np
import sapien
import torch
from PIL import Image

WORKSPACE = Path(__file__).resolve().parents[3]


def _preselect_cuda_device_from_argv() -> None:
    gpu_arg = None
    for idx, token in enumerate(sys.argv):
        if token == "--gpu" and idx + 1 < len(sys.argv):
            gpu_arg = sys.argv[idx + 1]
            break
        if token.startswith("--gpu="):
            gpu_arg = token.split("=", 1)[1]
            break
    if gpu_arg is not None and gpu_arg.lower() != "cpu":
        torch.cuda.set_device(int(gpu_arg))


_preselect_cuda_device_from_argv()

for p in (WORKSPACE, WORKSPACE / "ManiSkill"):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

import task_force

task_force.register_all_forcelab_tasks()

from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.link import Link


def _get_ee_links(agent):
    robot = agent.robot if hasattr(agent, "robot") else agent
    links = []

    links_map = getattr(robot, "links_map", None)
    if links_map:
        for name, link in links_map.items():
            lname = name.lower()
            if (
                "hand" in lname
                or "finger" in lname
                or "pad" in lname
                or "tcp" in lname
                or "ee" in lname
                or "gripper" in lname
            ):
                links.append(link)

    if not links and hasattr(robot, "get_links"):
        for link in robot.get_links():
            lname = getattr(link, "name", "").lower()
            if (
                "hand" in lname
                or "finger" in lname
                or "pad" in lname
                or "tcp" in lname
                or "ee" in lname
                or "gripper" in lname
            ):
                links.append(link)

    return links


TASK_FORCE_BODY_ATTRS = (
    (
        ("can_uprighting", "canuprighting"),
        ("table_top", "can", "roll_guard_l", "roll_guard_r"),
    ),
    (
        ("cylindrical_peg_insertion", "cylindricalpeginsertion", "peg_insertion"),
        ("table_top", "peg", "receptacle", "internal_gates"),
    ),
    (
        ("occluded_grasping", "occludedgrasping"),
        ("table_top", "cube", "wall_back", "wall_front", "wall_left", "wall_right"),
    ),
    (
        ("stamping", "stamp"),
        ("table_top", "stamp", "paper"),
    ),
    (
        ("usb_insertion", "usbinsertion", "usb"),
        ("table_top", "usb", "port"),
    ),
    (
        ("planar_erasing", "planarerasing"),
        ("table_top", "eraser", "board"),
    ),
    (
        ("curved_surface_erasing", "curvedsurfaceerasing"),
        ("table_top", "eraser", "curved_surface"),
    ),
    (
        ("weight_sorting", "weightsorting"),
        ("table_top", "peg", "green_zone", "red_zone"),
    ),
)


def _normalize_task_key(task_name: Optional[str]) -> str:
    if not task_name:
        return ""
    return str(task_name).lower().replace("-", "_")


def _task_force_body_attr_names(task_name: Optional[str]) -> Optional[tuple[str, ...]]:
    task_key = _normalize_task_key(task_name)
    compact_key = task_key.replace("_", "")
    if not task_key:
        return None
    for patterns, attr_names in TASK_FORCE_BODY_ATTRS:
        for pattern in patterns:
            normalized_pattern = pattern.lower().replace("-", "_")
            compact_pattern = normalized_pattern.replace("_", "")
            if normalized_pattern in task_key or compact_pattern in compact_key:
                return attr_names
    return None


def _iter_query_bodies(value):
    if value is None:
        return
    if isinstance(value, (Actor, Link)):
        yield value
        return
    if isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _iter_query_bodies(item)
        return
    if isinstance(value, dict):
        for item in value.values():
            yield from _iter_query_bodies(item)
        return

    links_map = getattr(value, "links_map", None)
    if isinstance(links_map, dict):
        for link in links_map.values():
            yield from _iter_query_bodies(link)
        return

    get_links = getattr(value, "get_links", None)
    if callable(get_links):
        try:
            for link in get_links():
                yield from _iter_query_bodies(link)
        except Exception:
            return


def _has_query_body(obj):
    bodies = getattr(obj, "_bodies", None)
    try:
        return bool(bodies)
    except Exception:
        return bodies is not None


def _collect_external_bodies(env, agent, task_name: Optional[str] = None):
    robot = agent.robot if hasattr(agent, "robot") else None
    robot_links = set(robot.get_links()) if robot is not None and hasattr(robot, "get_links") else set()
    candidates = []
    task_attr_names = _task_force_body_attr_names(task_name)

    if task_attr_names is not None:
        for attr_name in task_attr_names:
            candidates.extend(_iter_query_bodies(getattr(env, attr_name, None)))
    else:
        def _walk(v):
            if isinstance(v, (Actor, Link)):
                candidates.append(v)
            elif isinstance(v, (list, tuple, set)):
                for x in v:
                    _walk(x)
            elif isinstance(v, dict):
                for x in v.values():
                    _walk(x)

        for _, value in vars(env).items():
            _walk(value)

    dedup = []
    seen = set()
    for obj in candidates:
        if obj in robot_links:
            continue
        if not _has_query_body(obj):
            continue
        oid = id(obj)
        if oid in seen:
            continue
        seen.add(oid)
        dedup.append(obj)
    return dedup


def _compute_gripper_openness(robot, qpos: np.ndarray) -> np.ndarray:
    if qpos.shape[0] < 2:
        return np.array([0.0], dtype=np.float32)

    finger_qpos = qpos[-2:].astype(np.float32)

    try:
        qlimits = robot.get_qlimits()
        if isinstance(qlimits, torch.Tensor):
            qlimits = qlimits[0].detach().cpu().numpy() if qlimits.ndim == 3 else qlimits.detach().cpu().numpy()
        qlimits = np.asarray(qlimits, dtype=np.float32)
        if qlimits.ndim >= 2 and qlimits.shape[0] >= 2 and qlimits.shape[1] >= 2:
            finger_limits = qlimits[-2:, :2]
            mins = finger_limits[:, 0]
            maxs = finger_limits[:, 1]
            denom = np.maximum(maxs - mins, 1e-6)
            finger_norm = np.clip((finger_qpos - mins) / denom, 0.0, 1.0)
            openness = float(np.mean(finger_norm))
            return np.array([openness], dtype=np.float32)
    except Exception:
        pass

    openness = float(np.clip(np.mean(finger_qpos) / 0.04, 0.0, 1.0))
    return np.array([openness], dtype=np.float32)


def _select_target_object(env):
    candidate_names = [
        "stamp",
        "cube",
        "can",
        "peg",
        "usb",
        "curved_surface",
        "eraser",
        "object",
        "obj",
        "target",
        "goal_object",
        "paper",
        "board",
    ]
    for attr_name in candidate_names:
        if not hasattr(env, attr_name):
            continue
        obj = getattr(env, attr_name)
        if obj is not None and hasattr(obj, "pose"):
            return obj, attr_name
    return None, None


FORCELAB_TASK_INSTRUCTIONS = (
    (
        ("can_uprighting", "canuprighting"),
        "Extract the horizontal can gently from the compliant cradle, lift it upright with the grasped end facing up without damage, and hold it stable above the table.",
    ),
    (
        ("occluded_grasping", "occludedgrasping"),
        "Find the occluded red cube by vision and touch, grasp it, move it to the green goal, release it, and hold still.",
    ),
    (
        ("stamping",),
        "Keep holding the red stamp, align its face flat on the paper, press steadily until the mark is made without sliding, then lift and hold still.",
    ),
    (
        ("weight_sorting", "weightsorting"),
        "Weigh the visually identical peg through interaction, then place light pegs on green and heavy pegs on red.",
    ),
    (
        ("cylindrical_peg_insertion", "cylindricalpeginsertion"),
        "Grasp the peg, precisely align it with the socket, insert it fully without jamming, and hold the robot still.",
    ),
    (
        ("usb_insertion", "usbinsertion"),
        "Keep the USB plug gently grasped, align it with the recessed compliant carrier, insert it fully without overload, and hold it seated and still.",
    ),
    (
        ("planar_erasing", "planarerasing"),
        "Keep the mounted eraser flat on the moving compliant planar surface, sweep all marked lines with controlled contact force until they are erased, then hold still.",
    ),
    (
        ("curved_surface_erasing", "curvedsurfaceerasing"),
        "Grasp the eraser, keep it flat on the curved surface, sweep the marked strip with controlled contact force until it is erased, then lift and hold still.",
    ),
)


def get_task_instruction(task_name: str) -> str:
    task_name_lower = task_name.lower().replace("-", "_")
    compact_task_name = task_name_lower.replace("_", "")

    for patterns, instruction in FORCELAB_TASK_INSTRUCTIONS:
        for pattern in patterns:
            normalized_pattern = pattern.lower().replace("-", "_")
            compact_pattern = normalized_pattern.replace("_", "")
            if (
                normalized_pattern in task_name_lower
                or compact_pattern in compact_task_name
            ):
                return instruction

    return f"Complete the {task_name} task."


PHASE_LABELS = {
    0: "free_space",
    1: "pre_contact",
    2: "contact",
}

PHASE_FREE_SPACE = 0
PHASE_PRE_CONTACT = 1
PHASE_CONTACT = 2


def _first_scalar(value, default: float = 0.0) -> float:
    if value is None:
        return float(default)
    try:
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return float(default)
            return float(value.reshape(-1)[0].detach().cpu().item())
        arr = np.asarray(value)
        if arr.size == 0:
            return float(default)
        return float(arr.reshape(-1)[0])
    except Exception:
        return float(default)


def _first_bool(value, default: bool = False) -> bool:
    return bool(_first_scalar(value, 1.0 if default else 0.0))


def _info_scalar(info: Optional[dict], key: str, default: float = 0.0) -> float:
    if not isinstance(info, dict) or key not in info:
        return float(default)
    return _first_scalar(info[key], default)


def _info_bool(info: Optional[dict], key: str, default: bool = False) -> bool:
    if not isinstance(info, dict) or key not in info:
        return bool(default)
    return _first_bool(info[key], default)


def _tensor_norm_first(value, default: float = 0.0) -> float:
    try:
        if isinstance(value, torch.Tensor):
            t = value
        else:
            t = torch.as_tensor(value)
        if t.numel() == 0:
            return float(default)
        if t.ndim == 1:
            return float(torch.linalg.norm(t).detach().cpu().item())
        return float(torch.linalg.norm(t[0]).detach().cpu().item())
    except Exception:
        return float(default)


def _pairwise_force_norm_first(env, obj_a, obj_b, default: float = 0.0) -> float:
    if obj_a is None or obj_b is None:
        return float(default)
    try:
        force = env.scene.get_pairwise_contact_forces(obj_a, obj_b)
        return _tensor_norm_first(force, default)
    except Exception:
        return float(default)


def _world_distance_first(a, b, default: float = 1e9) -> float:
    try:
        if hasattr(a, "pose"):
            pa = a.pose.p
        elif hasattr(a, "p"):
            pa = a.p
        else:
            pa = a
        if hasattr(b, "pose"):
            pb = b.pose.p
        elif hasattr(b, "p"):
            pb = b.p
        else:
            pb = b
        if isinstance(pa, torch.Tensor) and isinstance(pb, torch.Tensor):
            return _tensor_norm_first(pa - pb, default)
        return float(np.linalg.norm(np.asarray(pa)[0] - np.asarray(pb)[0]))
    except Exception:
        return float(default)


def _task_key_flags(task_name: Optional[str]) -> dict:
    key = _normalize_task_key(task_name)
    compact = key.replace("_", "")
    return {
        "can_uprighting": "canuprighting" in compact,
        "peg": "peginsertion" in compact,
        "occluded_grasping": "occludedgrasping" in compact,
        "stamp": "stamp" in compact,
        "usb": "usbinsertion" in compact,
        "planar_erasing": "planarerasing" in compact,
        "curved_surface_erasing": "curvedsurfaceerasing" in compact,
        "weight_sorting": "weightsorting" in compact,
    }


def _get_phase_pre_action(env, task_name: Optional[str], info: Optional[dict] = None) -> int:
    flags = _task_key_flags(task_name)
    info = info if isinstance(info, dict) else {}

    if flags["weight_sorting"]:
        if _info_bool(info, "is_grasped") or _info_bool(info, "in_correct_zone"):
            return PHASE_CONTACT
        tcp_peg_dist = _info_scalar(info, "tcp_to_peg_distance", 1e9)
        if tcp_peg_dist < 0.06:
            return PHASE_PRE_CONTACT
        return PHASE_FREE_SPACE

    if flags["can_uprighting"]:
        if _info_bool(info, "is_can_grasped"):
            return PHASE_CONTACT
        if (
            _info_scalar(info, "tcp_to_near_end_dist", 1e9) < 0.06
            and _info_scalar(info, "tcp_to_near_end_dist", 1e9)
            < _info_scalar(info, "tcp_to_center_dist", 1e9)
        ):
            return PHASE_PRE_CONTACT
        return PHASE_FREE_SPACE

    if flags["peg"]:
        inserted = _info_bool(info, "inserted")
        peg_contact_force = _pairwise_force_norm_first(
            env, getattr(env, "peg", None), getattr(env, "receptacle", None)
        )
        if inserted or peg_contact_force > 0.05:
            return PHASE_CONTACT

        try:
            peg_bottom = env.peg_bottom_pos
            hole_top_pos = env.receptacle.pose.p.clone()
            hole_top_pos[:, 2] += env.receptacle_height / 2.0
            xy_error = _tensor_norm_first((peg_bottom - hole_top_pos)[:, :2], 1e9)
            peg_bottom_wrt_receptacle = info.get("peg_bottom_wrt_receptacle", None)
            if peg_bottom_wrt_receptacle is None:
                _inserted, peg_bottom_wrt_receptacle = env.has_peg_inserted()
            hole_top_z_local = env.receptacle_height / 2.0
            insertion_depth = hole_top_z_local - _first_scalar(peg_bottom_wrt_receptacle[:, 2], -1e9)
            distance_to_hole = max(-insertion_depth, 0.0)
        except Exception:
            xy_error = 1e9
            insertion_depth = -1e9
            distance_to_hole = 1e9

        is_grasped = False
        try:
            is_grasped = _first_bool(env.agent.is_grasping(env.peg, max_angle=30))
        except Exception:
            pass
        if is_grasped and xy_error < 0.0045 and insertion_depth >= -0.001:
            return PHASE_CONTACT
        if is_grasped and xy_error < 0.0045 and insertion_depth < 0.0 and distance_to_hole < 0.05:
            return PHASE_PRE_CONTACT
        return PHASE_FREE_SPACE

    if flags["occluded_grasping"]:
        if _info_bool(info, "is_grasped") or _info_bool(info, "is_obj_placed"):
            return PHASE_CONTACT
        tcp_obj = getattr(env.agent, "tcp_pose", None)
        if tcp_obj is None:
            tcp_obj = getattr(env.agent, "tcp", None)
        tcp_cube_dist = _world_distance_first(tcp_obj, getattr(env, "cube", None))
        if tcp_cube_dist < 0.06:
            return PHASE_PRE_CONTACT
        return PHASE_FREE_SPACE

    if flags["stamp"]:
        printed = _info_bool(info, "printed")
        press_force = _info_scalar(info, "press_force")
        contact_force_threshold = float(
            getattr(env, "press_force_progress_start", 0.35)
        )
        if (
            _info_bool(info, "stable_contact")
            or press_force >= contact_force_threshold
            or (not printed and _info_scalar(info, "print_contact_steps") > 0)
        ):
            return PHASE_CONTACT
        if printed:
            return PHASE_FREE_SPACE

        task_grasped = _info_bool(info, "task_grasped") or _info_bool(info, "is_grasped")
        stamp_xy_dist = _info_scalar(info, "stamp_xy_dist", 1e9)
        lift_height = _info_scalar(info, "lift_height", 1e9)
        near_paper = -0.006 < lift_height < 0.060
        pose_ok = (
            _info_scalar(info, "press_axis_align", 0.0)
            >= np.cos(float(getattr(env, "press_axis_print_thresh", np.deg2rad(5.0))))
            and _info_scalar(info, "stamp_yaw_align", 0.0)
            >= np.cos(float(getattr(env, "stamp_yaw_print_thresh", np.deg2rad(12.0))))
        )
        if (
            task_grasped
            and not _info_bool(info, "printed")
            and stamp_xy_dist < float(getattr(env, "reward_press_xy_gate_thresh", 0.055))
            and near_paper
            and pose_ok
        ):
            return PHASE_PRE_CONTACT
        return PHASE_FREE_SPACE

    if flags["usb"]:
        inserted = _info_bool(info, "inserted")
        usb_port_force = _pairwise_force_norm_first(
            env, getattr(env, "usb", None), getattr(env, "port", None)
        )
        tip_depth = _info_scalar(info, "tip_depth", -1e9)
        xy_insert_ok = _info_bool(info, "xy_insert_ok")
        preinsert_xy_ok = _info_bool(info, "preinsert_xy_ok")
        orientation_ok = _info_bool(info, "orientation_ok")
        cos_align = _info_scalar(info, "cos_align", 0.0)
        cos_cross = _info_scalar(info, "cos_cross_section_align", 0.0)
        coarse_orientation_ok = (
            cos_align > float(np.cos(np.deg2rad(20.0)))
            and cos_cross > float(np.cos(np.deg2rad(20.0)))
        )
        insertion_contact = (
            inserted
            or (tip_depth > 0.0 and xy_insert_ok and orientation_ok)
            or (
                usb_port_force > 0.05
                and (xy_insert_ok or preinsert_xy_ok)
                and (orientation_ok or coarse_orientation_ok)
            )
        )
        if insertion_contact:
            return PHASE_CONTACT
        if preinsert_xy_ok and -0.03 < tip_depth <= 0.0 and (orientation_ok or coarse_orientation_ok):
            return PHASE_PRE_CONTACT
        return PHASE_FREE_SPACE

    if flags["planar_erasing"] or flags["curved_surface_erasing"]:
        is_curved_surface = flags["curved_surface_erasing"]
        force_present_thresh = float(getattr(env, "contact_force_present_thresh", 0.45 if is_curved_surface else 1.0))
        active_mark_dist = _info_scalar(info, "active_mark_dist", 1e9)
        lift_height = _info_scalar(info, "lift_height", 1e9)
        normal_force = _info_scalar(info, "normal_force", 0.0)
        is_grasped = _info_bool(info, "is_grasped")
        has_target = not _info_bool(info, "erase_done")
        near_active = active_mark_dist < float(getattr(env, "erase_dist_thresh", 0.045 if is_curved_surface else 0.03))
        if is_curved_surface:
            height_ok = abs(_info_scalar(info, "eraser_surface_dist", lift_height)) < float(
                getattr(env, "erase_height_thresh", 0.032)
            )
        else:
            height_ok = abs(lift_height) < float(getattr(env, "erase_height_thresh", 0.006))
        if (
            _info_bool(info, "active_stable_contact")
            or _info_scalar(info, "active_delta_concentration") > 0.0
            or (is_grasped and has_target and near_active and height_ok and normal_force > force_present_thresh)
        ):
            return PHASE_CONTACT
        pre_height_ok = (
            abs(_info_scalar(info, "eraser_surface_dist", lift_height)) < 0.065
            if is_curved_surface
            else abs(lift_height) < 2.0 * float(getattr(env, "erase_height_thresh", 0.006))
        )
        pre_dist_thresh = 0.075 if is_curved_surface else 0.06
        if is_grasped and has_target and active_mark_dist < pre_dist_thresh and pre_height_ok:
            return PHASE_PRE_CONTACT
        return PHASE_FREE_SPACE

    return PHASE_FREE_SPACE


WRENCH_SOURCE_CONTACT_AGGREGATION = "contact_aggregation"
WRENCH_SOURCE_INCOMING_JOINT = "incoming_joint"
INCOMING_JOINT_CONVENTION_PARENT_TO_CHILD = "parent_to_child"
INCOMING_JOINT_CONVENTION_CHILD_TO_PARENT = "child_to_parent"


def _get_panda_hand_link(agent) -> Link:
    robot = agent.robot if hasattr(agent, "robot") else agent
    links_map = getattr(robot, "links_map", None)
    if not isinstance(links_map, dict) or "panda_hand" not in links_map:
        available = sorted(links_map) if isinstance(links_map, dict) else []
        raise ValueError(
            "incoming_joint wrench source currently requires a Panda robot with "
            f"a 'panda_hand' link; available links: {available}"
        )
    hand_link = links_map["panda_hand"]
    if getattr(hand_link, "joint", None) is None:
        raise RuntimeError("panda_hand has no incoming joint; cannot read its transmitted wrench")
    return hand_link


def get_ee_wrench_from_incoming_joint(
    agent,
    convention: str = INCOMING_JOINT_CONVENTION_PARENT_TO_CHILD,
):
    if convention not in {
        INCOMING_JOINT_CONVENTION_PARENT_TO_CHILD,
        INCOMING_JOINT_CONVENTION_CHILD_TO_PARENT,
    }:
        raise ValueError(f"unsupported incoming-joint convention: {convention}")

    robot = agent.robot if hasattr(agent, "robot") else agent
    hand_link = _get_panda_hand_link(agent)
    all_link_wrenches = robot.get_link_incoming_joint_forces()
    if all_link_wrenches.ndim != 3 or all_link_wrenches.shape[-1] != 6:
        raise RuntimeError(
            "unexpected get_link_incoming_joint_forces shape: "
            f"{tuple(all_link_wrenches.shape)}; expected (num_envs, num_links, 6)"
        )

    link_index = torch.as_tensor(
        hand_link.index, device=all_link_wrenches.device, dtype=torch.long
    ).reshape(-1)
    if link_index.numel() == 1:
        wrench_joint = all_link_wrenches[:, link_index.item(), :]
    elif link_index.numel() == all_link_wrenches.shape[0]:
        env_index = torch.arange(
            all_link_wrenches.shape[0], device=all_link_wrenches.device
        )
        wrench_joint = all_link_wrenches[env_index, link_index, :]
    else:
        raise RuntimeError(
            f"panda_hand index has {link_index.numel()} entries for "
            f"{all_link_wrenches.shape[0]} environments"
        )
    force_joint, torque_joint = wrench_joint[..., :3], wrench_joint[..., 3:]
    joint_pose = hand_link.joint.global_pose
    tcp_pose = agent.tcp_pose

    joint_rot_world = joint_pose.to_transformation_matrix()[..., :3, :3]
    tcp_rot_world = tcp_pose.to_transformation_matrix()[..., :3, :3]

    force_world = torch.matmul(joint_rot_world, force_joint.unsqueeze(-1)).squeeze(-1)
    torque_world_joint = torch.matmul(
        joint_rot_world, torque_joint.unsqueeze(-1)
    ).squeeze(-1)
    joint_to_tcp_world = joint_pose.p - tcp_pose.p
    torque_world_tcp = torque_world_joint + torch.cross(
        joint_to_tcp_world, force_world, dim=-1
    )

    world_rot_tcp = tcp_rot_world.transpose(-1, -2)
    force_tcp = torch.matmul(world_rot_tcp, force_world.unsqueeze(-1)).squeeze(-1)
    torque_tcp = torch.matmul(world_rot_tcp, torque_world_tcp.unsqueeze(-1)).squeeze(-1)
    wrench_tcp = torch.cat((force_tcp, torque_tcp), dim=-1)
    wrench_world = torch.cat((force_world, torque_world_tcp), dim=-1)

    if convention == INCOMING_JOINT_CONVENTION_CHILD_TO_PARENT:
        wrench_tcp = -wrench_tcp
        wrench_world = -wrench_world

    return {
        "wrench": wrench_tcp.detach().cpu().numpy().astype(np.float32, copy=False),
        "wrench_world": wrench_world.detach().cpu().numpy().astype(np.float32, copy=False),
        "sensor_link": hand_link.name,
        "source": WRENCH_SOURCE_INCOMING_JOINT,
        "convention": convention,
    }


def get_ee_wrench(
    env,
    agent,
    task_name: Optional[str] = None,
    wrench_source: str = WRENCH_SOURCE_CONTACT_AGGREGATION,
    incoming_joint_convention: str = INCOMING_JOINT_CONVENTION_PARENT_TO_CHILD,
):
    if wrench_source == WRENCH_SOURCE_INCOMING_JOINT:
        return get_ee_wrench_from_incoming_joint(
            agent, convention=incoming_joint_convention
        )
    if wrench_source != WRENCH_SOURCE_CONTACT_AGGREGATION:
        raise ValueError(f"unsupported wrench source: {wrench_source}")

    num_envs = env.num_envs if hasattr(env, "num_envs") else 1
    device = env.device if hasattr(env, "device") else "cpu"

    try:
        tcp_pos = agent.tcp_pose.p
        tcp_rot = agent.tcp_pose.to_transformation_matrix()[:, :3, :3]
    except Exception:
        tcp_pos = torch.zeros((num_envs, 3), device=device)
        tcp_rot = torch.eye(3, device=device).unsqueeze(0).expand(num_envs, -1, -1)

    ee_links = _get_ee_links(agent)
    external_bodies = _collect_external_bodies(env, agent, task_name=task_name)
    force_agg = np.zeros((num_envs, 3), dtype=np.float32)
    moment_agg = np.zeros((num_envs, 3), dtype=np.float32)
    tcp_pos_np = tcp_pos.detach().cpu().numpy()

    for ee_link in ee_links:
        try:
            ee_pos_np = ee_link.pose.p.detach().cpu().numpy()
        except Exception:
            continue
        if ee_pos_np.ndim == 1:
            ee_pos_np = ee_pos_np.reshape(1, 3)

        for obj in external_bodies:
            if obj is ee_link:
                continue
            try:
                pair_force = env.scene.get_pairwise_contact_forces(ee_link, obj)
            except Exception:
                continue
            if pair_force is None:
                continue
            if isinstance(pair_force, torch.Tensor):
                force_np = pair_force.detach().cpu().numpy().astype(np.float32)
            else:
                force_np = np.asarray(pair_force, dtype=np.float32)
            if force_np.ndim == 1:
                force_np = force_np.reshape(1, 3)
            if force_np.shape[0] != num_envs:
                continue

            force_agg += force_np
            r = ee_pos_np - tcp_pos_np
            moment_agg += np.cross(r, force_np).astype(np.float32)

    force_tcp = np.zeros_like(force_agg)
    moment_tcp = np.zeros_like(moment_agg)

    for env_idx in range(num_envs):
        R_tcp_T = tcp_rot[env_idx].detach().cpu().numpy().T
        force_tcp[env_idx] = R_tcp_T @ force_agg[env_idx]
        moment_tcp[env_idx] = R_tcp_T @ moment_agg[env_idx]

    wrench_tcp = np.concatenate([force_tcp, moment_tcp], axis=1)
    wrench_world = np.concatenate([force_agg, moment_agg], axis=1)

    return {
        "wrench": wrench_tcp,
        "wrench_world": wrench_world,
        "sensor_link": "ee_contact_links",
        "source": WRENCH_SOURCE_CONTACT_AGGREGATION,
        "convention": "external_contact_force_on_robot",
    }


@contextmanager
def capture_control_step_wrench_sources(
    base_env,
    agent,
    task_name: Optional[str],
    wrench_sources: Sequence[str],
    incoming_joint_convention: str,
):
    ordered_sources = tuple(dict.fromkeys(str(source) for source in wrench_sources))
    if not ordered_sources:
        raise ValueError("wrench_sources must contain at least one source")
    samples = {
        source: {"wrench": [], "wrench_world": []}
        for source in ordered_sources
    }
    original_after_simulation_step = base_env._after_simulation_step

    def wrapped_after_simulation_step():
        original_after_simulation_step()
        if base_env.gpu_sim_enabled:
            base_env.scene._gpu_fetch_all()
        for source in ordered_sources:
            wrench_data = get_ee_wrench(
                base_env,
                agent,
                task_name=task_name,
                wrench_source=source,
                incoming_joint_convention=incoming_joint_convention,
            )
            samples[source]["wrench"].append(
                np.asarray(wrench_data["wrench"][0], dtype=np.float32).copy()
            )
            samples[source]["wrench_world"].append(
                np.asarray(wrench_data["wrench_world"][0], dtype=np.float32).copy()
            )

    base_env._after_simulation_step = wrapped_after_simulation_step
    try:
        yield samples, []
    finally:
        base_env._after_simulation_step = original_after_simulation_step


def save_episode_data(episode_dir, episode_data, meta_info):
    episode_dir = Path(episode_dir)
    episode_dir.mkdir(parents=True, exist_ok=True)

    meta_path = episode_dir / "meta.json"
    with open(meta_path, 'w') as f:
        json.dump(meta_info, f, indent=2)

    obs_dir = episode_dir / "observations"

    if 'rgb_images' in episode_data:
        rgb_dir = obs_dir / "rgb"
        for cam_name, images in episode_data['rgb_images'].items():
            cam_dir = rgb_dir / cam_name
            cam_dir.mkdir(parents=True, exist_ok=True)
            for step_idx, img in enumerate(images):
                img_path = cam_dir / f"{step_idx:06d}.png"
                if isinstance(img, torch.Tensor):
                    img = img.cpu().numpy()
                if img.dtype != np.uint8:
                    img = np.clip(img, 0, 255).astype(np.uint8)
                png_level = meta_info.get("rgb_png_compress_level")
                if png_level is None:
                    Image.fromarray(img).save(img_path)
                else:
                    Image.fromarray(img).save(
                        img_path, compress_level=int(png_level)
                    )


    if 'depth_images' in episode_data:
        depth_dir = obs_dir / "depth"
        for cam_name, depths in episode_data['depth_images'].items():
            cam_dir = depth_dir / cam_name
            cam_dir.mkdir(parents=True, exist_ok=True)
            for step_idx, depth in enumerate(depths):
                depth_path = cam_dir / f"{step_idx:06d}.npy"
                if isinstance(depth, torch.Tensor):
                    depth = depth.cpu().numpy()
                np.save(depth_path, depth)

    if 'proprio' in episode_data:
        states_dir = obs_dir / "states"
        states_dir.mkdir(parents=True, exist_ok=True)
        for key in ["qpos", "qvel", "tcp_pose", "gripper_state"]:
            if key in episode_data['proprio']:
                value = episode_data['proprio'][key]
                if isinstance(value, torch.Tensor):
                    value = value.cpu().numpy()
                np.save(states_dir / f"{key}.npy", value)

    if 'force_torque' in episode_data:
        ft_dir = obs_dir / "force_torque"
        ft_dir.mkdir(parents=True, exist_ok=True)

        if 'ee_force' in episode_data['force_torque']:
            ee_force_path = ft_dir / "ee_force.npy"
            ee_force = episode_data['force_torque']['ee_force']
            if isinstance(ee_force, torch.Tensor):
                ee_force = ee_force.cpu().numpy()
            np.save(ee_force_path, ee_force)

        if 'ee_force_world' in episode_data['force_torque']:
            ee_force_world_path = ft_dir / "ee_force_world.npy"
            ee_force_world = episode_data['force_torque']['ee_force_world']
            if isinstance(ee_force_world, torch.Tensor):
                ee_force_world = ee_force_world.cpu().numpy()
            np.save(ee_force_world_path, ee_force_world)

        if 'ee_force_substeps' in episode_data['force_torque']:
            ee_force_substeps = episode_data['force_torque']['ee_force_substeps']
            if isinstance(ee_force_substeps, torch.Tensor):
                ee_force_substeps = ee_force_substeps.cpu().numpy()
            np.save(ft_dir / "ee_force_substeps.npy", ee_force_substeps)

        if 'ee_force_world_substeps' in episode_data['force_torque']:
            ee_force_world_substeps = episode_data['force_torque'][
                'ee_force_world_substeps'
            ]
            if isinstance(ee_force_world_substeps, torch.Tensor):
                ee_force_world_substeps = ee_force_world_substeps.cpu().numpy()
            np.save(
                ft_dir / "ee_force_world_substeps.npy",
                ee_force_world_substeps,
            )

        standard_keys = {
            'ee_force',
            'ee_force_world',
            'ee_force_substeps',
            'ee_force_world_substeps',
        }
        for key, value in episode_data['force_torque'].items():
            if key in standard_keys:
                continue
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            np.save(ft_dir / f"{key}.npy", np.asarray(value))

    if 'actions' in episode_data:
        actions_dir = episode_dir / "actions"
        actions_dir.mkdir(parents=True, exist_ok=True)
        actions_path = actions_dir / "actions.npy"
        actions = episode_data['actions']
        if isinstance(actions, torch.Tensor):
            actions = actions.cpu().numpy()
        np.save(actions_path, actions)

    if 'phase' in episode_data:
        phase_path = episode_dir / "phase.npy"
        phase_array = episode_data['phase']
        if isinstance(phase_array, torch.Tensor):
            phase_array = phase_array.cpu().numpy()
        if not isinstance(phase_array, np.ndarray):
            phase_array = np.array(phase_array, dtype=np.int8)
        np.save(phase_path, phase_array.astype(np.int8, copy=False))

    if 'success' in episode_data:
        success_path = episode_dir / "success.npy"
        success_array = episode_data['success']
        if isinstance(success_array, torch.Tensor):
            success_array = success_array.cpu().numpy()
        if not isinstance(success_array, np.ndarray):
            success_array = np.array(success_array, dtype=bool)
        np.save(success_path, success_array)

    if 'terminated' in episode_data:
        terminated_path = episode_dir / "terminated.npy"
        terminated_array = episode_data['terminated']
        if isinstance(terminated_array, torch.Tensor):
            terminated_array = terminated_array.cpu().numpy()
        if not isinstance(terminated_array, np.ndarray):
            terminated_array = np.array(terminated_array, dtype=bool)
        np.save(terminated_path, terminated_array)

    if 'truncated' in episode_data:
        truncated_path = episode_dir / "truncated.npy"
        truncated_array = episode_data['truncated']
        if isinstance(truncated_array, torch.Tensor):
            truncated_array = truncated_array.cpu().numpy()
        if not isinstance(truncated_array, np.ndarray):
            truncated_array = np.array(truncated_array, dtype=bool)
        np.save(truncated_path, truncated_array)

    if 'instruction' in episode_data:
        language_dir = episode_dir / "language"
        language_dir.mkdir(parents=True, exist_ok=True)
        instruction_path = language_dir / "instruction.txt"
        with open(instruction_path, 'w') as f:
            f.write(episode_data['instruction'])


def _validate_episode_schema(
    episode_data, control_mode: str, *, record_depth: bool = True
):
    required_obs_keys = ["rgb_images", "depth_images", "proprio", "force_torque", "actions"]
    for key in required_obs_keys:
        if key not in episode_data:
            raise ValueError(f"episode_data missing required key: {key}")

    num_actions = len(episode_data["actions"])
    proprio_keys = ["qpos", "qvel", "tcp_pose", "gripper_state"]
    for key in proprio_keys:
        if key not in episode_data["proprio"]:
            raise ValueError(f"proprio missing required key: {key}")
    proprio_lengths = {k: len(episode_data["proprio"][k]) for k in proprio_keys}
    num_proprio = proprio_lengths["qpos"]
    num_force_tcp = len(episode_data["force_torque"].get("ee_force", []))
    num_force_world = len(episode_data["force_torque"].get("ee_force_world", []))
    force_substeps = episode_data["force_torque"].get("ee_force_substeps")
    force_world_substeps = episode_data["force_torque"].get(
        "ee_force_world_substeps"
    )

    if len(set(proprio_lengths.values())) != 1:
        raise ValueError(f"proprio length mismatch: {proprio_lengths}")

    if not (num_actions == num_proprio == num_force_tcp == num_force_world):
        raise ValueError(
            f"Step length mismatch: actions={num_actions}, proprio={num_proprio}, "
            f"ee_force={num_force_tcp}, ee_force_world={num_force_world}"
        )

    for name, value in (
        ("ee_force_substeps", force_substeps),
        ("ee_force_world_substeps", force_world_substeps),
    ):
        if value is None:
            continue
        array = np.asarray(value)
        if array.ndim != 3 or array.shape[0] != num_actions or array.shape[-1] != 6:
            raise ValueError(
                f"{name}: invalid array shape {array.shape}, expected (T, substeps, 6)"
            )

    for name, value in episode_data["force_torque"].items():
        if name in {
            "ee_force",
            "ee_force_world",
            "ee_force_substeps",
            "ee_force_world_substeps",
        }:
            continue
        array = np.asarray(value)
        if array.shape[0] != num_actions:
            raise ValueError(
                f"Extra wrench field {name} step count mismatch: {array.shape}, expected T={num_actions}"
            )
        expected_last_dim = 7 if name == "tool_mount_pose_substeps" else 6
        if "substeps" in name and (
            array.ndim != 3 or array.shape[-1] != expected_last_dim
        ):
            raise ValueError(
                f"Extra substep field {name} invalid format: {array.shape}, "
                f"expected=(T, substeps, {expected_last_dim})"
            )

    transition_lengths = {
        key: len(episode_data[key])
        for key in ["success", "terminated", "truncated", "phase"]
        if key in episode_data
    }
    bad_transition_lengths = {
        key: length for key, length in transition_lengths.items() if length != num_actions
    }
    if bad_transition_lengths:
        raise ValueError(
            f"Transition step length mismatch: actions={num_actions}, {bad_transition_lengths}"
        )

    if not episode_data["rgb_images"]:
        raise ValueError("No RGB frames recorded")
    if record_depth and not episode_data["depth_images"]:
        raise ValueError("No depth frames recorded")
    if not record_depth and any(episode_data["depth_images"].values()):
        raise ValueError("Depth frames should not be recorded when record_depth=False")

    for cam_name, rgbs in episode_data["rgb_images"].items():
        depths = episode_data["depth_images"].get(cam_name, [])
        expected_depth = num_actions if record_depth else 0
        if len(rgbs) != num_actions or len(depths) != expected_depth:
            raise ValueError(
                f"Camera {cam_name} frame count mismatch: rgb={len(rgbs)}, "
                f"depth={len(depths)}, expected_depth={expected_depth}, "
                f"actions={num_actions}"
            )

    if num_actions > 0:
        first_action = np.asarray(episode_data["actions"][0])
        if control_mode == "pd_ee_delta_pose" and first_action.shape[-1] != 7:
            raise ValueError(
                f"control_mode={control_mode} expected action_dim=7, got {first_action.shape[-1]}"
            )

        first_wrench = np.asarray(episode_data["force_torque"]["ee_force"][0])
        first_wrench_world = np.asarray(episode_data["force_torque"]["ee_force_world"][0])
        if first_wrench.shape[-1] != 6 or first_wrench_world.shape[-1] != 6:
            raise ValueError(
                f"Invalid 6-D wrench shape: ee_force={first_wrench.shape}, ee_force_world={first_wrench_world.shape}"
            )


def _apply_pre_step_action_overrides(action, env, task_name: Optional[str] = None):
    task_env = getattr(env, "base_env", env)
    env_key = _normalize_task_key(task_name or getattr(task_env, "spec", None) or task_env.__class__.__name__)
    if "stamp" not in env_key:
        return action
    if not bool(getattr(task_env, "keep_gripper_gently_closed", False)):
        return action
    if not (
        hasattr(task_env, "_normalized_panda_gripper_action")
        and hasattr(task_env, "_gripper_action_indices")
    ):
        return action

    gripper_action = float(
        task_env._normalized_panda_gripper_action(
            float(getattr(task_env, "grasp_hold_width", 0.0060))
        )
    )
    gripper_start, gripper_end = task_env._gripper_action_indices()
    if isinstance(action, torch.Tensor):
        if action.shape[-1] < gripper_end:
            return action
        action = action.clone()
        action[..., gripper_start:gripper_end] = gripper_action
        return action
    if isinstance(action, np.ndarray):
        if action.shape[-1] < gripper_end:
            return action
        action = action.copy()
        action[..., gripper_start:gripper_end] = gripper_action
        return action
    return action


def _bool_any(value) -> bool:
    if isinstance(value, torch.Tensor):
        return bool(value.any().item())
    return bool(np.asarray(value).any())


def _step_success(base_env, info, terminated) -> bool:
    try:
        if isinstance(info, dict) and "success" in info:
            if _bool_any(info["success"]):
                return True
        eval_result = base_env.evaluate()
        if isinstance(eval_result, dict) and "success" in eval_result:
            return _bool_any(eval_result["success"])
    except Exception:
        pass
    return _bool_any(terminated)


def run_single_episode(
    agent,
    rgbd_env,
    state_env,
    base_env,
    num_steps,
    seed,
    episode_id,
    task_name,
    control_mode,
    obs_mode,
    wrench_source: str = WRENCH_SOURCE_CONTACT_AGGREGATION,
    incoming_joint_convention: str = INCOMING_JOINT_CONVENTION_PARENT_TO_CHILD,
    action_provider=None,
    reset_options=None,
    average_physx_substep_wrench: bool = False,
    zero_initial_wrench: bool = False,
    record_depth: bool = True,
    rgb_png_compress_level: int | None = None,
    auxiliary_wrench_sources: Optional[Sequence[str]] = None,
    stop_on_success: bool = True,
    stop_condition: Optional[
        Callable[[Any, dict, int, bool], bool]
    ] = None,
    strict_collection_errors: bool = False,
):
    del agent, state_env
    if action_provider is None:
        raise ValueError("action_provider is required")
    auxiliary_wrench_sources = tuple(
        dict.fromkeys(str(source) for source in (auxiliary_wrench_sources or ()))
    )
    if auxiliary_wrench_sources and not average_physx_substep_wrench:
        raise ValueError(
            "auxiliary_wrench_sources requires average_physx_substep_wrench=True"
        )
    if zero_initial_wrench and not average_physx_substep_wrench:
        raise ValueError(
            "zero_initial_wrench requires average_physx_substep_wrench=True"
        )
    if rgb_png_compress_level is not None and not (
        0 <= int(rgb_png_compress_level) <= 9
    ):
        raise ValueError("rgb_png_compress_level must be in [0, 9]")
    all_wrench_sources = tuple(
        dict.fromkeys((str(wrench_source), *auxiliary_wrench_sources))
    )

    device = rgbd_env.device
    obs_rgbd, _ = rgbd_env.reset(seed=seed, options=reset_options)
    if isinstance(obs_rgbd, dict):
        obs_rgbd = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in obs_rgbd.items()}

    agent_robot = base_env.agent

    _, target_obj_name = _select_target_object(base_env)

    episode_data = {
        'rgb_images': defaultdict(list),
        'depth_images': defaultdict(list),
        'proprio': {
            'qpos': [],
            'qvel': [],
            'tcp_pose': [],
            'gripper_state': [],
        },
        'force_torque': {'ee_force': [], 'ee_force_world': []},
        'actions': [],
        'phase': [],
        'success': [],
        'terminated': [],
        'truncated': [],
        'instruction': None,
    }

    success = False
    num_actual_steps = 0
    rollout_steps = num_steps

    if average_physx_substep_wrench:
        episode_data['force_torque'].update(
            {
                'ee_force_substeps': [],
                'ee_force_world_substeps': [],
            }
        )
        try:
            previous_wrenches = {}
            for source in all_wrench_sources:
                if zero_initial_wrench:
                    previous_wrenches[source] = {
                        "wrench": np.zeros(6, dtype=np.float32),
                        "wrench_world": np.zeros(6, dtype=np.float32),
                    }
                else:
                    initial_wrench_data = get_ee_wrench(
                        base_env,
                        agent_robot,
                        task_name=task_name,
                        wrench_source=source,
                        incoming_joint_convention=incoming_joint_convention,
                    )
                    previous_wrenches[source] = {
                        "wrench": np.asarray(
                            initial_wrench_data['wrench'][0], dtype=np.float32
                        ).copy(),
                        "wrench_world": np.asarray(
                            initial_wrench_data['wrench_world'][0], dtype=np.float32
                        ).copy(),
                    }
                previous_wrenches[source]["substeps"] = previous_wrenches[source][
                    "wrench"
                ][None, :]
                previous_wrenches[source]["world_substeps"] = previous_wrenches[
                    source
                ]["wrench_world"][None, :]
            previous_control_wrench = previous_wrenches[wrench_source]["wrench"]
            previous_control_wrench_world = previous_wrenches[wrench_source][
                "wrench_world"
            ]
            for source in auxiliary_wrench_sources:
                episode_data['force_torque'].update(
                    {
                        f'{source}_force': [],
                        f'{source}_force_world': [],
                        f'{source}_force_substeps': [],
                        f'{source}_force_world_substeps': [],
                    }
                )
        except Exception as e:
            raise RuntimeError(f"Failed to read initial TCP wrench on reset: {e}") from e

    for step in range(rollout_steps):
        pre_info = None
        try:
            pre_info = base_env.get_info()
            raw_obs = base_env._get_obs_with_sensor_data(pre_info, apply_texture_transforms=True)

            if "sensor_data" in raw_obs:
                sensor_data = raw_obs["sensor_data"]
                for cam_name, cam_data in sensor_data.items():
                    if "rgb" in cam_data:
                        rgb_tensor = cam_data["rgb"]
                        if isinstance(rgb_tensor, torch.Tensor):
                            rgb_np = rgb_tensor[0].detach().cpu().numpy().copy()
                        else:
                            rgb_np = np.array(rgb_tensor[0], copy=True)
                        if rgb_np.dtype != np.uint8:
                            if rgb_np.max() <= 1.0:
                                rgb_np = (rgb_np * 255).astype(np.uint8)
                            else:
                                rgb_np = np.clip(rgb_np, 0, 255).astype(np.uint8)
                        if rgb_np.ndim == 3 and rgb_np.shape[2] == 3:
                            pass
                        elif rgb_np.ndim == 3 and rgb_np.shape[2] == 4:
                            rgb_np = rgb_np[:, :, :3]
                        elif rgb_np.ndim == 4 and rgb_np.shape[0] == 1:
                            rgb_np = rgb_np[0]
                        episode_data["rgb_images"][cam_name].append(rgb_np)

                    if record_depth and "depth" in cam_data:
                        depth_tensor = cam_data["depth"]
                        if isinstance(depth_tensor, torch.Tensor):
                            depth_np = depth_tensor[0].detach().cpu().numpy().copy()
                        else:
                            depth_np = np.array(depth_tensor[0], copy=True)

                        if depth_np.ndim == 3 and depth_np.shape[2] == 1:
                            depth_np = depth_np[:, :, 0]
                        elif depth_np.ndim == 4 and depth_np.shape[0] == 1:
                            depth_np = depth_np[0, :, :, 0] if depth_np.shape[3] == 1 else depth_np[0, :, :]
                        elif depth_np.ndim == 3:
                            depth_np = depth_np[:, :, 0]

                        if depth_np.dtype == np.float32 or depth_np.dtype == np.float64:
                            depth_np = depth_np.astype(np.float32)
                        elif depth_np.dtype == np.int16:
                            depth_np = depth_np.astype(np.int16)
                        elif depth_np.dtype == np.uint16:
                            depth_np = depth_np.astype(np.uint16)
                        else:
                            pass


                        episode_data["depth_images"][cam_name].append(depth_np)
            elif strict_collection_errors:
                raise RuntimeError(
                    f"[Step {step}] observation missing sensor_data"
                )
            elif step == 0:
                print(f"  [Step {step}] Warning: sensor_data unavailable on base_env")
        except Exception as e:
            if strict_collection_errors:
                raise RuntimeError(f"[Step {step}] Failed to extract image observation: {e}") from e
            if step % 50 == 0:
                print(f"  [Step {step}] Failed to extract image observation: {e}")
                import traceback
                traceback.print_exc()

        try:
            qpos = agent_robot.robot.get_qpos()[0].cpu().numpy()
            qvel = agent_robot.robot.get_qvel()[0].cpu().numpy()

            tcp_pose = agent_robot.tcp_pose
            tcp_pos = tcp_pose.p[0].cpu().numpy()
            tcp_quat = tcp_pose.q[0].cpu().numpy()
            tcp_pose_vec = np.concatenate([tcp_pos, tcp_quat]).astype(np.float32)

            gripper_state = _compute_gripper_openness(agent_robot.robot, qpos)

            episode_data['proprio']['qpos'].append(qpos.astype(np.float32))
            episode_data['proprio']['qvel'].append(qvel.astype(np.float32))
            episode_data['proprio']['tcp_pose'].append(tcp_pose_vec)
            episode_data['proprio']['gripper_state'].append(gripper_state)
        except Exception as e:
            if strict_collection_errors:
                raise RuntimeError(
                    f"[Step {step}] Failed to extract proprioceptive state: {e}"
                ) from e
            if step % 50 == 0:
                print(f"  [Step {step}] Failed to extract proprioceptive state: {e}")
            episode_data['proprio']['qpos'].append(np.zeros(9, dtype=np.float32))
            episode_data['proprio']['qvel'].append(np.zeros(9, dtype=np.float32))
            episode_data['proprio']['tcp_pose'].append(np.zeros(7, dtype=np.float32))
            episode_data['proprio']['gripper_state'].append(np.zeros(1, dtype=np.float32))

        if average_physx_substep_wrench:
            episode_data['force_torque']['ee_force'].append(
                previous_control_wrench.copy()
            )
            episode_data['force_torque']['ee_force_world'].append(
                previous_control_wrench_world.copy()
            )
            for source in auxiliary_wrench_sources:
                episode_data['force_torque'][f'{source}_force'].append(
                    previous_wrenches[source]['wrench'].copy()
                )
                episode_data['force_torque'][f'{source}_force_world'].append(
                    previous_wrenches[source]['wrench_world'].copy()
                )
        else:
            try:
                wrench_data = get_ee_wrench(
                    base_env,
                    agent_robot,
                    task_name=task_name,
                    wrench_source=wrench_source,
                    incoming_joint_convention=incoming_joint_convention,
                )
                episode_data['force_torque']['ee_force'].append(
                    wrench_data['wrench'][0].astype(np.float32)
                )
                episode_data['force_torque']['ee_force_world'].append(
                    wrench_data['wrench_world'][0].astype(np.float32)
                )
            except Exception as e:
                raise RuntimeError(
                    f"[Step {step}] Failed to capture pre-action TCP wrench: {e}"
                ) from e

        try:
            phase_id = _get_phase_pre_action(base_env, task_name, pre_info)
        except Exception as e:
            if strict_collection_errors:
                raise RuntimeError(
                    f"[Step {step}] Phase label computation failed: {e}"
                ) from e
            if step % 50 == 0:
                print(f"  [Step {step}] Phase label fallback to free_space: {e}")
            phase_id = PHASE_FREE_SPACE
        episode_data['phase'].append(np.int8(phase_id))

        if average_physx_substep_wrench:
            if not isinstance(pre_info, dict):
                pre_info = {}
            pre_info = dict(pre_info)
            pre_info['_collector_wrench_source'] = wrench_source
            pre_info['_collector_wrench'] = previous_control_wrench.copy()
            pre_info['_collector_wrench_world'] = (
                previous_control_wrench_world.copy()
            )
            pre_info['_collector_wrenches'] = {
                source: values['wrench'].copy()
                for source, values in previous_wrenches.items()
            }
            pre_info['_collector_wrenches_world'] = {
                source: values['wrench_world'].copy()
                for source, values in previous_wrenches.items()
            }
            pre_info['_collector_wrench_substeps'] = {
                source: values['substeps'].copy()
                for source, values in previous_wrenches.items()
            }
            pre_info['_collector_wrench_world_substeps'] = {
                source: values['world_substeps'].copy()
                for source, values in previous_wrenches.items()
            }

        action = action_provider(base_env, pre_info, step)
        if isinstance(action, torch.Tensor):
            if action.ndim == 1:
                action = action.unsqueeze(0)
        else:
            action = np.asarray(action, dtype=np.float32)
            if action.ndim == 1:
                action = action[None, :]
        action = _apply_pre_step_action_overrides(
            action, base_env, task_name=task_name
        )
        action_to_execute = (
            action.to(device=rgbd_env.device, dtype=torch.float32)
            if isinstance(action, torch.Tensor)
            else torch.as_tensor(action, dtype=torch.float32, device=rgbd_env.device)
        )

        if isinstance(action_to_execute, torch.Tensor):
            episode_data['actions'].append(action_to_execute[0].detach().cpu().numpy())
        else:
            episode_data['actions'].append(np.asarray(action_to_execute[0], dtype=np.float32).copy())

        try:
            action_rgbd = action_to_execute.to(rgbd_env.device) if isinstance(action_to_execute, torch.Tensor) else action_to_execute
            if average_physx_substep_wrench:
                with capture_control_step_wrench_sources(
                    base_env,
                    agent_robot,
                    task_name,
                    all_wrench_sources,
                    incoming_joint_convention,
                ) as (
                    substep_wrenches_by_source,
                    _,
                ):
                    obs_rgbd, reward, terminated, truncated, info = rgbd_env.step(action_rgbd)

                expected_substeps = int(base_env._sim_steps_per_control)
                current_wrenches = {}
                for source, substep_wrenches in substep_wrenches_by_source.items():
                    actual_substeps = len(substep_wrenches['wrench'])
                    if actual_substeps != expected_substeps:
                        raise RuntimeError(
                            f"[Step {step}] {source} PhysX wrench substep count mismatch: "
                            f"expected={expected_substeps}, actual={actual_substeps}"
                        )
                    source_substeps = np.stack(
                        substep_wrenches['wrench'], axis=0
                    ).astype(np.float32, copy=False)
                    source_world_substeps = np.stack(
                        substep_wrenches['wrench_world'], axis=0
                    ).astype(np.float32, copy=False)
                    current_wrenches[source] = {
                        'wrench': source_substeps.mean(axis=0, dtype=np.float32),
                        'wrench_world': source_world_substeps.mean(
                            axis=0, dtype=np.float32
                        ),
                        'substeps': source_substeps,
                        'world_substeps': source_world_substeps,
                    }
                wrench_substeps = current_wrenches[wrench_source]['substeps']
                wrench_world_substeps = current_wrenches[wrench_source][
                    'world_substeps'
                ]
                episode_data['force_torque']['ee_force_substeps'].append(
                    wrench_substeps
                )
                episode_data['force_torque']['ee_force_world_substeps'].append(
                    wrench_world_substeps
                )
                for source in auxiliary_wrench_sources:
                    episode_data['force_torque'][
                        f'{source}_force_substeps'
                    ].append(current_wrenches[source]['substeps'])
                    episode_data['force_torque'][
                        f'{source}_force_world_substeps'
                    ].append(current_wrenches[source]['world_substeps'])
                previous_wrenches = {
                    source: {
                        'wrench': values['wrench'],
                        'wrench_world': values['wrench_world'],
                        'substeps': values['substeps'],
                        'world_substeps': values['world_substeps'],
                    }
                    for source, values in current_wrenches.items()
                }
                previous_control_wrench = previous_wrenches[wrench_source][
                    'wrench'
                ]
                previous_control_wrench_world = previous_wrenches[wrench_source][
                    'wrench_world'
                ]
            else:
                obs_rgbd, reward, terminated, truncated, info = rgbd_env.step(action_rgbd)
            if isinstance(obs_rgbd, dict):
                obs_rgbd = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in obs_rgbd.items()}

            num_actual_steps += 1

            step_success = _step_success(base_env, info, terminated)

            episode_data['success'].append(step_success)

            success = success or step_success

            terminated_any = _bool_any(terminated)
            truncated_any = _bool_any(truncated)

            episode_data['terminated'].append(terminated_any)
            episode_data['truncated'].append(truncated_any)

            requested_stop = bool(
                stop_condition(base_env, info, step, step_success)
                if stop_condition is not None
                else False
            )
            success_stop = bool(stop_on_success and step_success)
            terminal_stop = bool(terminated_any and not step_success)
            if requested_stop or success_stop or terminal_stop or truncated_any:
                break
        except Exception as e:
            if strict_collection_errors:
                raise RuntimeError(f"[Step {step}] Environment step failed: {e}") from e
            print(f"  [Step {step}] Environment step failed: {e}")
            import traceback
            traceback.print_exc()
            break

    for key in ['qpos', 'qvel', 'tcp_pose', 'gripper_state']:
        if len(episode_data['proprio'][key]) > 0:
            episode_data['proprio'][key] = np.array(episode_data['proprio'][key])
    if len(episode_data['actions']) > 0:
        episode_data['actions'] = np.array(episode_data['actions'])
    if len(episode_data['phase']) > 0:
        episode_data['phase'] = np.array(episode_data['phase'], dtype=np.int8)
    if len(episode_data['success']) > 0:
        episode_data['success'] = np.array(episode_data['success'], dtype=bool)
    if len(episode_data['terminated']) > 0:
        episode_data['terminated'] = np.array(episode_data['terminated'], dtype=bool)
    if len(episode_data['truncated']) > 0:
        episode_data['truncated'] = np.array(episode_data['truncated'], dtype=bool)
    for key, value in list(episode_data['force_torque'].items()):
        if len(value) > 0:
            episode_data['force_torque'][key] = np.asarray(value, dtype=np.float32)

    _validate_episode_schema(
        episode_data, control_mode, record_depth=record_depth
    )

    if episode_data['instruction'] is None:
        episode_data['instruction'] = get_task_instruction(task_name)

    camera_names = list(episode_data['rgb_images'].keys()) if episode_data['rgb_images'] else []

    robot_name = "panda"
    if hasattr(base_env, 'agent') and hasattr(base_env.agent, 'uid'):
        robot_name = base_env.agent.uid
    elif hasattr(base_env, 'agent') and hasattr(base_env.agent, 'robot') and hasattr(base_env.agent.robot, 'uid'):
        robot_name = base_env.agent.robot.uid

    meta_info = {
        "episode_id": episode_id,
        "task": task_name,
        "success": success,
        "num_steps": num_actual_steps,
        "robot": robot_name,
        "control_mode": control_mode,
        "camera_names": camera_names,
        "timestamp": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": seed,
        "obs_mode": obs_mode,
        "record_depth": bool(record_depth),
        "rgb_png_compress_level": (
            None
            if rgb_png_compress_level is None
            else int(rgb_png_compress_level)
        ),
        "strict_collection_errors": bool(strict_collection_errors),
        "target_object": target_obj_name,
        "observation_timing": "pre_action",
        "force_torque_timing": "pre_action",
        "force_torque_aggregation": (
            "previous_control_interval_physx_substep_mean"
            if average_physx_substep_wrench
            else "instantaneous_pre_action_last_completed_physx_substep"
        ),
        "force_torque_first_frame": (
            "zero_no_previous_control_interval"
            if zero_initial_wrench
            else "instantaneous_reset_state"
        ),
        "force_torque_substeps_per_control": (
            int(base_env._sim_steps_per_control)
            if average_physx_substep_wrench
            else 1
        ),
        "force_torque_raw_substeps_timing": (
            "post_action_control_interval"
            if average_physx_substep_wrench
            else None
        ),
        "force_torque_raw_substeps_hz": (
            int(base_env.sim_freq) if average_physx_substep_wrench else None
        ),
        "force_torque_source": wrench_source,
        "auxiliary_wrench_sources": list(auxiliary_wrench_sources),
        "force_torque_sensor_link": (
            "panda_hand"
            if wrench_source == WRENCH_SOURCE_INCOMING_JOINT
            else "ee_contact_links"
        ),
        "force_torque_convention": (
            incoming_joint_convention
            if wrench_source == WRENCH_SOURCE_INCOMING_JOINT
            else "external_contact_force_on_robot"
        ),
        "phase_timing": "pre_action",
        "phase_labels": {str(k): v for k, v in PHASE_LABELS.items()},
        "transition_timing": "post_action",
        "stop_on_success": bool(stop_on_success),
        "custom_stop_condition": stop_condition is not None,
    }

    return episode_data, meta_info


H5_EPISODE_SCHEMA_VERSION = "forcelab_h5_episode_v1"


def arr(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().copy()
    return np.asarray(value)


def scalar(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    return float(arr(value).reshape(-1)[0])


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


def _base_env(vector_env: Any) -> Any:
    if hasattr(vector_env, "base_env"):
        return vector_env.base_env
    if hasattr(vector_env, "_env"):
        inner = vector_env._env
        return inner.unwrapped if hasattr(inner, "unwrapped") else inner
    return vector_env.unwrapped


def atomic_json(path: Union[str, Path], obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_h5_episode(path: Union[str, Path], data: Dict[str, Any], meta: Dict[str, Any]) -> None:
    import h5py

    path = Path(path)
    tmp = path.with_suffix(".h5.tmp")
    with h5py.File(tmp, "w") as f:
        g = f.create_group("traj_0")

        def put(key: str, value: Any) -> None:
            value = np.asarray(value)
            kw: Dict[str, Any] = dict(compression="gzip", compression_opts=2, shuffle=True)
            if value.ndim == 4:
                kw["chunks"] = (1, *value.shape[1:])
            g.create_dataset(key, data=value, **kw)

        for k in ("qpos", "qvel"):
            put(f"obs/agent/{k}", data[k].astype(np.float32))
        put("obs/sensor_data/base_camera/rgb", data["rgb"])
        put("obs/extra/force_sensor_force", data["wrench"][:, :3])
        put("obs/extra/force_sensor_moment", data["wrench"][:, 3:])
        put("obs/extra/phase_id", data["phase"].astype(np.int8))
        put("actions", data["actions"].astype(np.float32))
        for k in set(data) - {"qpos", "qvel", "rgb", "phase", "actions", "wrench"}:
            put(f"audit/{k}", data[k])
        g.attrs["episode_metadata"] = json.dumps(meta)
        f.flush()
    with tmp.open("rb") as stream:
        os.fsync(stream.fileno())
    tmp.replace(path)


save_episode = save_h5_episode


def encode_preview(episode_dir: Path, fps: int = 20) -> Path:
    cameras = sorted((episode_dir / "observations" / "rgb").glob("*"))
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


def _episode_lengths(episode_dir: Path) -> Dict[str, int]:
    paths = {
        "actions": episode_dir / "actions" / "actions.npy",
        "phase": episode_dir / "phase.npy",
        "success": episode_dir / "success.npy",
        "terminated": episode_dir / "terminated.npy",
        "truncated": episode_dir / "truncated.npy",
        "qpos": episode_dir / "observations" / "states" / "qpos.npy",
        "qvel": episode_dir / "observations" / "states" / "qvel.npy",
        "tcp_pose": episode_dir / "observations" / "states" / "tcp_pose.npy",
        "gripper_state": episode_dir / "observations" / "states" / "gripper_state.npy",
        "ee_force": episode_dir / "observations" / "force_torque" / "ee_force.npy",
        "ee_force_world": episode_dir / "observations" / "force_torque" / "ee_force_world.npy",
    }
    lengths: Dict[str, int] = {}
    for name, p in paths.items():
        if not p.is_file():
            raise ValueError(f"missing required file: {p}")
        lengths[name] = len(np.load(p, mmap_mode="r"))
    return lengths


def _validate_saved_episode(
    episode_dir: Path,
    required_expert_keys: Sequence[str] = (),
) -> Dict[str, Any]:
    meta_path = episode_dir / "meta.json"
    if not meta_path.is_file():
        raise ValueError(f"missing required file: {meta_path}")
    with meta_path.open("r", encoding="utf-8") as file:
        meta = json.load(file)

    lengths = _episode_lengths(episode_dir)
    if len(set(lengths.values())) != 1:
        raise ValueError(f"saved arrays have inconsistent lengths: {lengths}")
    expected = int(meta.get("num_steps", -1))
    actual = lengths["actions"]
    if expected != actual or actual <= 0:
        raise ValueError(f"meta num_steps={expected}, saved actions={actual}")
    if not bool(meta.get("success", False)):
        raise ValueError(f"saved episode is not successful: {episode_dir}")

    expert_root = episode_dir / "observations" / "expert"
    for name in required_expert_keys:
        p = expert_root / f"{name}.npy"
        if not p.is_file():
            raise ValueError(f"missing expert trace: {p}")
        if len(np.load(p, mmap_mode="r")) != actual:
            raise ValueError(f"expert trace length mismatch: {p}")

    rgb_root = episode_dir / "observations" / "rgb"
    depth_root = episode_dir / "observations" / "depth"
    camera_names = list(meta.get("camera_names", []))
    if not camera_names:
        raise ValueError("meta has no camera_names")
    expected_depth = actual if meta.get("record_depth", True) else 0
    for camera in camera_names:
        rgb_count = len(list((rgb_root / camera).glob("*.png")))
        depth_count = len(list((depth_root / camera).glob("*.npy")))
        if rgb_count != actual or depth_count != expected_depth:
            raise ValueError(
                f"camera {camera} frame mismatch: rgb={rgb_count}, "
                f"depth={depth_count}, expected_depth={expected_depth}, T={actual}"
            )
    return meta


def save_episode_atomically(
    episodes_dir: Path,
    episode_index: int,
    episode_data: Dict[str, Any],
    meta: Dict[str, Any],
    expert_trace: Dict[str, np.ndarray],
    required_expert_keys: Sequence[str] = (),
) -> Path:
    target = episodes_dir / f"episode_{episode_index:06d}"
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")
    temp_dir = Path(tempfile.mkdtemp(prefix=".episode_tmp_", dir=episodes_dir))
    try:
        save_episode_data(temp_dir, episode_data, meta)
        expert_dir = temp_dir / "observations" / "expert"
        expert_dir.mkdir(parents=True, exist_ok=True)
        expected = len(episode_data["actions"])
        for name, value in expert_trace.items():
            if len(value) != expected:
                raise ValueError(
                    f"Expert trace {name} has {len(value)} steps, expected {expected}"
                )
            np.save(expert_dir / f"{name}.npy", value)
        _validate_saved_episode(
            temp_dir,
            required_expert_keys=tuple(required_expert_keys) or tuple(expert_trace.keys()),
        )
        os.replace(temp_dir, target)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    return target


def _save_episode_atomically(
    episodes_dir: Path,
    episode_index: int,
    episode_data: Dict[str, Any],
    meta: Dict[str, Any],
    expert_trace: Dict[str, np.ndarray],
) -> Path:
    return save_episode_atomically(
        episodes_dir=episodes_dir,
        episode_index=episode_index,
        episode_data=episode_data,
        meta=meta,
        expert_trace=expert_trace,
        required_expert_keys=("stage_id", "stamp_xy", "paper_xy", "press_force", "printed"),
    )
