from __future__ import annotations

from collections import deque
from typing import Any, Dict

import gymnasium as gym
import numpy as np
import torch

from diffusion_policy.force.data import (
    DEFAULT_AGENT_STATE_MODE,
    resolve_agent_state_keys,
)


def _is_torch(x: Any) -> bool:
    return torch.is_tensor(x)


def _concat_last(values):
    if _is_torch(values[0]):
        return torch.cat(values, dim=-1)
    return np.concatenate(values, axis=-1)


def _to_numpy(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return x


TASK_FORCE_BODY_ATTRS = (
    (
        ("can_uprighting", "canuprighting"),
        ("table_top", "can", "roll_guard_l", "roll_guard_r"),
    ),
    (
        ("cylindrical_peg_insertion", "cylindricalpeginsertion"),
        ("table_top", "peg", "receptacle", "internal_gates"),
    ),
    (
        ("occluded_grasping", "occludedgrasping"),
        ("table_top", "cube", "wall_back", "wall_front", "wall_left", "wall_right"),
    ),
    (
        ("stamping",),
        ("table_top", "stamp", "paper"),
    ),
    (
        ("usb_insertion", "usbinsertion"),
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


def _normalize_task_key(task_name: Any) -> str:
    if not task_name:
        return ""
    return str(task_name).lower().replace("-", "_")


def _infer_task_name(base_env: Any) -> str:
    for obj in (base_env, getattr(base_env, "unwrapped", None)):
        if obj is None:
            continue
        spec = getattr(obj, "spec", None)
        env_id = getattr(spec, "id", None)
        if env_id:
            return str(env_id)
        for attr in ("env_id", "id"):
            env_id = getattr(obj, attr, None)
            if env_id:
                return str(env_id)
    return type(base_env).__name__


def _task_force_body_attr_names(task_name: Any) -> tuple[str, ...] | None:
    task_key = _normalize_task_key(task_name)
    compact_key = task_key.replace("_", "")
    for patterns, attr_names in TASK_FORCE_BODY_ATTRS:
        for pattern in patterns:
            normalized_pattern = pattern.lower().replace("-", "_")
            compact_pattern = normalized_pattern.replace("_", "")
            if normalized_pattern in task_key or compact_pattern in compact_key:
                return attr_names
    return None


def _iter_query_bodies(value: Any):
    if value is None:
        return
    if hasattr(value, "pose") and hasattr(value, "_bodies"):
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


def _get_ee_links(agent: Any) -> list[Any]:
    robot = getattr(agent, "robot", agent)
    links = []
    links_map = getattr(robot, "links_map", None)
    if isinstance(links_map, dict):
        values = links_map.items()
    elif hasattr(robot, "get_links"):
        values = ((getattr(link, "name", ""), link) for link in robot.get_links())
    else:
        values = ()
    for name, link in values:
        lname = str(name).lower()
        if any(token in lname for token in ("hand", "finger", "pad", "tcp", "ee", "gripper")):
            links.append(link)
    return links


def _collect_external_bodies(base_env: Any, task_name: Any) -> list[Any]:
    attr_names = _task_force_body_attr_names(task_name)
    candidates = []
    if attr_names is not None:
        for attr_name in attr_names:
            candidates.extend(_iter_query_bodies(getattr(base_env, attr_name, None)))
    else:
        for value in vars(base_env).values():
            candidates.extend(_iter_query_bodies(value))

    robot_links = set()
    robot = getattr(getattr(base_env, "agent", None), "robot", None)
    if robot is not None and hasattr(robot, "get_links"):
        try:
            robot_links = set(robot.get_links())
        except Exception:
            robot_links = set()

    out = []
    seen = set()
    for body in candidates:
        if body in robot_links:
            continue
        marker = id(body)
        if marker in seen:
            continue
        seen.add(marker)
        out.append(body)
    return out


def _force6_from_contacts(base_env: Any, batch: int, device) -> torch.Tensor:
    agent = getattr(base_env, "agent", None)
    scene = getattr(base_env, "scene", None)
    if agent is None or scene is None:
        return torch.zeros((batch, 6), device=device, dtype=torch.float32)

    task_name = _infer_task_name(base_env)
    ee_links = _get_ee_links(agent)
    external_bodies = _collect_external_bodies(base_env, task_name)
    if not ee_links or not external_bodies:
        return torch.zeros((batch, 6), device=device, dtype=torch.float32)

    try:
        tcp_pose = getattr(agent, "tcp_pose", None)
        if tcp_pose is None and getattr(agent, "tcp", None) is not None:
            tcp_pose = agent.tcp.pose
        tcp_pos = tcp_pose.p.to(device=device, dtype=torch.float32)
        tcp_rot = tcp_pose.to_transformation_matrix()[:, :3, :3].to(device=device, dtype=torch.float32)
    except Exception:
        tcp_pos = torch.zeros((batch, 3), device=device, dtype=torch.float32)
        tcp_rot = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0).expand(batch, -1, -1)

    force_world = torch.zeros((batch, 3), device=device, dtype=torch.float32)
    moment_world = torch.zeros((batch, 3), device=device, dtype=torch.float32)
    for ee_link in ee_links:
        try:
            ee_pos = ee_link.pose.p.to(device=device, dtype=torch.float32)
        except Exception:
            continue
        if ee_pos.ndim == 1:
            ee_pos = ee_pos.reshape(1, 3).expand(batch, -1)
        for obj in external_bodies:
            if obj is ee_link:
                continue
            try:
                pair_force = scene.get_pairwise_contact_forces(ee_link, obj)
            except Exception:
                continue
            if pair_force is None:
                continue
            if not torch.is_tensor(pair_force):
                pair_force = torch.as_tensor(pair_force, device=device, dtype=torch.float32)
            pair_force = pair_force.to(device=device, dtype=torch.float32)
            if pair_force.ndim == 1:
                pair_force = pair_force.reshape(1, 3).expand(batch, -1)
            pair_force = pair_force.reshape(pair_force.shape[0], -1)
            if pair_force.shape[0] != batch or pair_force.shape[1] < 3:
                continue
            pair_force = pair_force[:, :3]
            force_world += pair_force
            moment_world += torch.linalg.cross(ee_pos[:, :3] - tcp_pos[:, :3], pair_force, dim=1)

    rot_t = tcp_rot.transpose(1, 2)
    force_tcp = torch.bmm(rot_t, force_world.unsqueeze(-1)).squeeze(-1)
    moment_tcp = torch.bmm(rot_t, moment_world.unsqueeze(-1)).squeeze(-1)
    return torch.cat([force_tcp, moment_tcp], dim=-1)


def _force6_from_incoming_joint(base_env: Any, batch: int, device) -> torch.Tensor:
    """Panda wrist transmitted wrench, shifted and rotated into the TCP frame."""
    agent = getattr(base_env, "agent", None)
    robot = getattr(agent, "robot", None)
    links_map = getattr(robot, "links_map", None)
    if agent is None or robot is None or not isinstance(links_map, dict):
        raise RuntimeError("incoming_joint requires an articulated Panda agent")
    hand_link = links_map.get("panda_hand")
    if hand_link is None or getattr(hand_link, "joint", None) is None:
        raise RuntimeError("incoming_joint requires Panda link 'panda_hand'")

    all_wrenches = robot.get_link_incoming_joint_forces().to(
        device=device, dtype=torch.float32
    )
    link_index = torch.as_tensor(
        hand_link.index, device=device, dtype=torch.long
    ).reshape(-1)
    if link_index.numel() == 1:
        wrench_joint = all_wrenches[:, link_index.item(), :]
    elif link_index.numel() == all_wrenches.shape[0]:
        env_index = torch.arange(all_wrenches.shape[0], device=device)
        wrench_joint = all_wrenches[env_index, link_index, :]
    else:
        raise RuntimeError(
            f"panda_hand index count {link_index.numel()} does not match "
            f"batch {all_wrenches.shape[0]}"
        )
    if wrench_joint.shape[0] != batch:
        raise RuntimeError(
            f"incoming_joint batch {wrench_joint.shape[0]} != observation batch {batch}"
        )

    force_joint = wrench_joint[:, :3]
    torque_joint = wrench_joint[:, 3:6]
    joint_pose = hand_link.joint.global_pose
    tcp_pose = getattr(agent, "tcp_pose", None)
    if tcp_pose is None:
        tcp_pose = agent.tcp.pose
    joint_rot_world = joint_pose.to_transformation_matrix()[:, :3, :3].to(
        device=device, dtype=torch.float32
    )
    tcp_rot_world = tcp_pose.to_transformation_matrix()[:, :3, :3].to(
        device=device, dtype=torch.float32
    )
    force_world = torch.bmm(
        joint_rot_world, force_joint.unsqueeze(-1)
    ).squeeze(-1)
    torque_world_joint = torch.bmm(
        joint_rot_world, torque_joint.unsqueeze(-1)
    ).squeeze(-1)
    joint_to_tcp = (
        joint_pose.p.to(device=device, dtype=torch.float32)
        - tcp_pose.p.to(device=device, dtype=torch.float32)
    )
    torque_world_tcp = torque_world_joint + torch.linalg.cross(
        joint_to_tcp, force_world, dim=1
    )
    world_rot_tcp = tcp_rot_world.transpose(1, 2)
    force_tcp = torch.bmm(world_rot_tcp, force_world.unsqueeze(-1)).squeeze(-1)
    torque_tcp = torch.bmm(
        world_rot_tcp, torque_world_tcp.unsqueeze(-1)
    ).squeeze(-1)
    return torch.cat([force_tcp, torque_tcp], dim=-1)


def _agent_state_from_eval_obs(
    observation: Dict[str, Any],
    base_env,
    state_keys: tuple[str, ...],
) -> torch.Tensor:
    # Some tasks expose an explicit policy proprioception hook (e.g., WeightSorting).
    # Honor it even when an outer RGB wrapper omits the raw agent dict so
    # evaluation observes the exact same proprioception as training.
    policy_sensor = getattr(base_env, "policy_proprioception", None)
    if callable(policy_sensor):
        measured = policy_sensor()
        return torch.cat([measured[key].reshape(measured[key].shape[0], -1)
                          for key in state_keys], dim=-1).float()
    agent_obs = observation.get("agent", {})
    if all(k in agent_obs for k in state_keys):
        parts = []
        for key in state_keys:
            val = agent_obs[key]
            if isinstance(val, np.ndarray):
                val = torch.from_numpy(val).to(device=base_env.device)
            val = val.to(device=base_env.device, dtype=torch.float32)
            if key == "gripper_state" and val.ndim == 1:
                val = val[:, None]
            parts.append(val.reshape(val.shape[0], -1))
        return torch.cat(parts, dim=-1)

    qpos = base_env.agent.robot.get_qpos().to(device=base_env.device).float()
    qvel = base_env.agent.robot.get_qvel().to(device=base_env.device).float()
    if state_keys == ("qpos", "qvel"):
        if qpos.ndim == 1:
            qpos = qpos.unsqueeze(0)
            qvel = qvel.unsqueeze(0)
        return torch.cat([qpos, qvel], dim=-1)
    tcp_pos = base_env.agent.tcp.pose.p.to(device=base_env.device).float()
    tcp_quat = base_env.agent.tcp.pose.q.to(device=base_env.device).float()
    if qpos.ndim == 1:
        qpos = qpos.unsqueeze(0)
        qvel = qvel.unsqueeze(0)
        tcp_pos = tcp_pos.unsqueeze(0)
        tcp_quat = tcp_quat.unsqueeze(0)
    gripper_state = torch.clamp(qpos[:, -2:].mean(dim=-1, keepdim=True) / 0.04, 0.0, 1.0)
    if state_keys == ("tcp_pose", "gripper_state"):
        return torch.cat([tcp_pos, tcp_quat, gripper_state], dim=-1)
    if state_keys == ("qpos", "qvel", "tcp_pose", "gripper_state"):
        return torch.cat([qpos, qvel, tcp_pos, tcp_quat, gripper_state], dim=-1)
    raise RuntimeError(f"Unsupported evaluation state keys: {state_keys}")


def _force6_from_eval_obs(
    observation: Dict[str, Any],
    batch: int,
    device,
    base_env=None,
    force_torque_source: str = "contact_aggregation",
) -> torch.Tensor:
    if force_torque_source == "incoming_joint":
        if base_env is None:
            raise RuntimeError("incoming_joint evaluation requires base_env")
        return _force6_from_incoming_joint(base_env, batch, device)
    if force_torque_source != "contact_aggregation":
        raise ValueError(f"Unsupported force_torque_source={force_torque_source!r}")
    extra = observation.get("extra", {})
    zeros = torch.zeros((batch, 6), device=device, dtype=torch.float32)
    if not isinstance(extra, dict):
        return _force6_from_contacts(base_env, batch, device) if base_env is not None else zeros

    def _part(name: str) -> torch.Tensor:
        val = extra.get(name)
        if val is None:
            return torch.zeros((batch, 3), device=device, dtype=torch.float32)
        if isinstance(val, np.ndarray):
            val = torch.from_numpy(val).to(device=device)
        val = val.to(device=device, dtype=torch.float32)
        if val.ndim == 1:
            if val.shape[0] != 3:
                return torch.zeros((batch, 3), device=device, dtype=torch.float32)
            val = val[None].repeat(batch, 1)
        val = val.reshape(val.shape[0], -1)
        if val.shape[1] < 3:
            return torch.zeros((batch, 3), device=device, dtype=torch.float32)
        val = val[:, :3]
        if val.shape[0] < batch:
            val = torch.cat([val, val[-1:].repeat(batch - val.shape[0], 1)], dim=0)
        if val.shape[0] > batch:
            val = val[:batch]
        return val

    force6 = torch.cat([_part("force_sensor_force"), _part("force_sensor_moment")], dim=-1)
    if bool((force6.abs().sum(dim=1) > 0).any().item()) or base_env is None:
        return force6
    return _force6_from_contacts(base_env, batch, device)


class ForceRGBObservationWrapper(gym.ObservationWrapper):
    """RGB-only ForceLab observation wrapper.

    The wrapper exposes ``state``, current ``force`` and rolling ``force_history``.
    ``FrameStack`` later adds the Diffusion Policy observation horizon dimension.
    """

    def __init__(
        self,
        env,
        force_window: int = 1,
        agent_state_mode: str = "qpos_qvel",
        force_torque_source: str = "incoming_joint",
        force_substep_mean: bool = True,
        zero_force_on_reset: bool | None = None,
    ) -> None:
        self.base_env = env.unwrapped
        self.force_window = int(force_window)
        self.agent_state_mode = agent_state_mode
        self.agent_state_keys = resolve_agent_state_keys(agent_state_mode)
        self.force_torque_source = force_torque_source
        self.force_substep_mean = bool(force_substep_mean)
        if zero_force_on_reset is None:
            zero_force_on_reset = bool(
                getattr(self.base_env, "planning_tool_mount_enabled", False)
            )
        self.zero_force_on_reset = bool(zero_force_on_reset)
        self._force_history = None
        self._pending_substep_mean_force = None
        self._zero_next_force = False
        self.last_force_substep_count = 0
        super().__init__(env)
        new_obs = self.observation(self.base_env._init_raw_obs)
        self.base_env.update_obs_space(new_obs)

    def reset(self, **kwargs):
        self._force_history = None
        self._pending_substep_mean_force = None
        self._zero_next_force = self.zero_force_on_reset
        self.last_force_substep_count = 0
        return super().reset(**kwargs)

    def step(self, action):
        if not self.force_substep_mean:
            return super().step(action)

        samples = []
        original_after_simulation_step = self.base_env._after_simulation_step

        def wrapped_after_simulation_step():
            original_after_simulation_step()
            if self.base_env.gpu_sim_enabled:
                self.base_env.scene._gpu_fetch_all()
            force = _force6_from_eval_obs(
                {},
                int(self.base_env.num_envs),
                self.base_env.device,
                self.base_env,
                force_torque_source=self.force_torque_source,
            )
            samples.append(force.detach().clone())

        self.base_env._after_simulation_step = wrapped_after_simulation_step
        try:
            observation, reward, terminated, truncated, info = self.env.step(action)
        finally:
            self.base_env._after_simulation_step = original_after_simulation_step

        expected = int(self.base_env._sim_steps_per_control)
        self.last_force_substep_count = len(samples)
        if len(samples) != expected:
            raise RuntimeError(
                "Substep-mean force sampling expected "
                f"{expected} PhysX samples, captured {len(samples)}"
            )
        self._pending_substep_mean_force = torch.stack(samples, dim=0).mean(dim=0)
        try:
            observation = self.observation(observation)
        finally:
            self._pending_substep_mean_force = None
        return observation, reward, terminated, truncated, info

    def _update_history(self, force: torch.Tensor) -> torch.Tensor:
        if self._force_history is None:
            self._force_history = deque(maxlen=self.force_window)
            for _ in range(self.force_window):
                self._force_history.append(force.clone())
        else:
            self._force_history.append(force.clone())
        return torch.stack(list(self._force_history), dim=1)

    def observation(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        sensor_data = observation["sensor_data"]
        rgb_images = []
        for cam_name in sorted(sensor_data.keys()):
            cam = sensor_data[cam_name]
            if "rgb" in cam:
                rgb_images.append(cam["rgb"])
        if not rgb_images:
            raise RuntimeError("No RGB frames found in sensor_data")
        rgb = _concat_last(rgb_images)
        state = _agent_state_from_eval_obs(
            observation, self.base_env, self.agent_state_keys
        )
        if self._zero_next_force:
            force = torch.zeros(
                (state.shape[0], 6),
                device=self.base_env.device,
                dtype=torch.float32,
            )
            self._zero_next_force = False
        elif self._pending_substep_mean_force is not None:
            force = self._pending_substep_mean_force.to(
                device=self.base_env.device, dtype=torch.float32
            )
        else:
            force = _force6_from_eval_obs(
                observation,
                state.shape[0],
                self.base_env.device,
                self.base_env,
                force_torque_source=self.force_torque_source,
            )
        force_history = self._update_history(force)
        return {
            "state": state,
            "force": force,
            "force_history": force_history,
            "rgb": rgb,
        }
