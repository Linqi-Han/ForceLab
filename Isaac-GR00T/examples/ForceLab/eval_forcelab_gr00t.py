#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import ctypes.util
import functools
import importlib
import io
import json
from numbers import Integral
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any

import msgpack
import msgpack_numpy as mnp
import numpy as np
import zmq

from task_specs import TASKS, normalize_architecture_name, normalize_task_name

REPO = Path(__file__).resolve().parents[2]
FORCELAB_ROOT = REPO.parent.resolve()
MANISKILL_ROOT = FORCELAB_ROOT / "ManiSkill"
DIFFUSION_POLICY_ROOT = MANISKILL_ROOT / "examples/baselines/diffusion_policy"
DATA_ROOT = REPO / "datasets/forcelab_gr00t"
DEFAULT_OUTPUT = REPO / "eval_results/forcelab"
EXPECTED_FORCE_METADATA = {
    "force_torque_source": "incoming_joint",
    "force_torque_timing": "pre_action",
    "force_torque_aggregation": "previous_control_interval_physx_substep_mean",
}


def as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _resolve_vulkan_library() -> Path:
    explicit = os.environ.get("GR00T_VULKAN_LIBRARY")
    if explicit:
        return Path(explicit)
    for candidate in (
        "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
        "/usr/lib64/libvulkan.so.1",
        "/usr/lib/libvulkan.so.1",
    ):
        if Path(candidate).is_file():
            return Path(candidate)
    found = ctypes.util.find_library("vulkan")
    return Path(found) if found else Path("/usr/lib/x86_64-linux-gnu/libvulkan.so.1")


def configure_headless_nvidia_runtime() -> dict[str, str]:
    for key in ("__EGL_VENDOR_LIBRARY_DIRS", "VK_DRIVER_FILES", "VK_LAYER_PATH"):
        os.environ.pop(key, None)
    lib_paths = f"{os.environ.get('LD_LIBRARY_PATH', '')}:{os.environ.get('LD_PRELOAD', '')}"
    if any(token in lib_paths for token in ("mesa", "osmesa", "OSMesa")):
        raise RuntimeError("Remove software-rendering library paths before evaluation")
    egl_vendor = Path(os.environ.get("GR00T_NVIDIA_EGL_VENDOR", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"))
    vk_icd = Path(os.environ.get("GR00T_NVIDIA_VULKAN_ICD", "/usr/share/vulkan/icd.d/nvidia_icd.json"))
    vk_lib = _resolve_vulkan_library()
    for path in (egl_vendor, vk_icd, vk_lib):
        if not path.is_file():
            raise FileNotFoundError(f"Required NVIDIA headless graphics file is missing: {path}")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    gpu = visible if visible.isdigit() else "0"
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    os.environ["MUJOCO_EGL_DEVICE_ID"] = gpu
    os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(egl_vendor)
    os.environ["VK_ICD_FILENAMES"] = str(vk_icd)
    os.environ["SAPIEN_VULKAN_LIBRARY_PATH"] = str(vk_lib)
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    xdg = Path(f"/tmp/xdg-runtime-{os.getuid()}")
    xdg.mkdir(parents=True, exist_ok=True, mode=0o700)
    xdg.chmod(0o700)
    os.environ["XDG_RUNTIME_DIR"] = str(xdg)
    assets = FORCELAB_ROOT / "mani_skill_assets"
    if assets.is_dir():
        os.environ.setdefault("MS_ASSET_DIR", str(assets))
    return {
        "CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"],
        "MUJOCO_EGL_DEVICE_ID": os.environ["MUJOCO_EGL_DEVICE_ID"],
        "MUJOCO_GL": os.environ["MUJOCO_GL"],
        "PYOPENGL_PLATFORM": os.environ["PYOPENGL_PLATFORM"],
        "__EGL_VENDOR_LIBRARY_FILENAMES": os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"],
        "VK_ICD_FILENAMES": os.environ["VK_ICD_FILENAMES"],
        "SAPIEN_VULKAN_LIBRARY_PATH": os.environ["SAPIEN_VULKAN_LIBRARY_PATH"],
    }


def validate_rgb(value: object, name: str) -> dict[str, object]:
    array = np.asarray(value)
    if array.ndim == 4 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 3 or array.shape[-1] not in (3, 4):
        raise ValueError(f"{name}: invalid shape {array.shape}")
    if array.dtype != np.uint8:
        raise ValueError(f"{name}: invalid dtype {array.dtype}")
    rgb = array[..., :3]
    if not np.isfinite(rgb).all() or int(rgb.max()) == int(rgb.min()):
        raise ValueError(f"{name}: blank or invalid frame min={rgb.min()} max={rgb.max()}")
    return {
        "shape": list(rgb.shape),
        "dtype": str(rgb.dtype),
        "min": int(rgb.min()),
        "max": int(rgb.max()),
        "mean": float(rgb.mean()),
    }


def load_training_prompt(dataset_name: str, training_data_root: Path) -> str:
    tasks_path = training_data_root.expanduser().resolve() / dataset_name / "meta/tasks.jsonl"
    if not tasks_path.is_file():
        raise FileNotFoundError(f"Missing {tasks_path}")
    for line in tasks_path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record.get("task_index") == 0 and isinstance(record.get("task"), str):
            return record["task"]
    raise ValueError(f"{tasks_path} does not contain task_index=0 with a string task prompt.")


def history_contract(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or {}
    result = {
        "video_delta_indices": list(config.get("video_delta_indices", [0])),
        "state_delta_indices": list(config.get("state_delta_indices", [0])),
        "state_history_length": config.get("state_history_length", 1),
    }
    for key in ("video_delta_indices", "state_delta_indices"):
        offsets = result[key]
        if not offsets or any(type(i) is not int for i in offsets) or offsets != list(range(1 - len(offsets), 1)):
            raise ValueError(f"Expected consecutive causal {key} ending at zero, got {offsets}")
    if result["state_history_length"] != len(result["state_delta_indices"]):
        raise ValueError("Model state_history_length differs from processor offsets")
    return result


class ObservationHistoryBuffer:
    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = history_contract(config)
        self.rgb: deque[np.ndarray] = deque(maxlen=len(self.config["video_delta_indices"]))
        self.state: deque[np.ndarray] = deque(maxlen=len(self.config["state_delta_indices"]))

    def reset(self, rgb: Any, state: Any) -> None:
        self.rgb.clear()
        self.state.clear()
        for _ in range(max(self.rgb.maxlen, self.state.maxlen)):
            self.append(rgb, state)

    def append(self, rgb: Any, state: Any) -> None:
        rgb_arr, state_arr = np.asarray(rgb), np.asarray(state, dtype=np.float32)
        if rgb_arr.ndim != 4 or rgb_arr.dtype != np.uint8 or rgb_arr.shape[-1] != 3:
            raise ValueError(f"Expected batched uint8 RGB, got {rgb_arr.shape}, {rgb_arr.dtype}")
        if state_arr.shape != (len(rgb_arr), 18) or not np.isfinite(state_arr).all():
            raise ValueError(f"Expected finite batched 18-D proprioceptive state, got {state_arr.shape}")
        if self.rgb and self.rgb[-1].shape != rgb_arr.shape:
            raise ValueError("Observation history batch changed without reset")
        self.rgb.append(rgb_arr.copy())
        self.state.append(state_arr.copy())

    def apply(self, observation: dict[str, Any]) -> dict[str, Any]:
        if len(self.rgb) != self.rgb.maxlen or len(self.state) != self.state.maxlen:
            raise RuntimeError("Observation history must be reset before inference")
        state = np.stack(self.state, axis=1)
        observation["video"]["base_camera"] = np.stack(self.rgb, axis=1)
        observation["state"]["joint_position"] = state[..., :9]
        observation["state"]["joint_velocity"] = state[..., 9:]
        return observation


def force_policy_array(force: Any) -> np.ndarray:
    wrench = np.asarray(force, dtype=np.float32)
    while wrench.ndim > 1 and wrench.shape[0] == 1:
        wrench = wrench[0]
    if wrench.shape != (6,):
        raise ValueError(f"Expected one current 6-D wrench, got {wrench.shape}")
    if not np.isfinite(wrench).all():
        raise ValueError("Force observation contains NaN or infinity")
    return wrench[None, None]


class ForceHistoryBuffer:
    def __init__(self, history_length: int, history_stride: int = 1) -> None:
        self.history_length = _positive_integer(history_length, "force_history_length")
        self.history_stride = _positive_integer(history_stride, "force_history_stride")
        self.capacity = 1 + (self.history_length - 1) * self.history_stride
        self._observations: deque[np.ndarray] = deque(maxlen=self.capacity)

    def reset(self, force: Any) -> None:
        current = force_policy_array(force)[0, 0].copy()
        self._observations.clear()
        self._observations.extend(current.copy() for _ in range(self.capacity))

    def append(self, force: Any) -> None:
        if not self._observations:
            raise RuntimeError("Force history must be reset with the episode's first observation")
        self._observations.append(force_policy_array(force)[0, 0].copy())

    def as_array(self) -> np.ndarray:
        if not self._observations:
            raise RuntimeError("Force history has not been initialized for this episode")
        history = np.stack(self._observations, axis=0)[:: self.history_stride]
        return history[None]


def validate_force_server_config(config: Any) -> dict[str, Any]:
    if not isinstance(config, dict) or config.get("use_force_tokens") is not True:
        raise ValueError("--use-force-tokens requires a force-enabled policy server checkpoint")
    if config.get("force_dim") != 6 or config.get("force_state_key") != "wrench":
        raise ValueError(f"Policy server force contract does not match wrench[6]: {config}")
    normalized: dict[str, Any] = {
        "use_force_tokens": True,
        "force_dim": _positive_integer(config["force_dim"], "force_dim"),
        "force_state_key": "wrench",
    }
    defaults = {
        "force_history_length": 1,
        "force_history_stride": 1,
        "force_num_tokens": 1,
        "force_latent_dim": config.get("force_hidden_dim", 256),
    }
    for name, default in defaults.items():
        normalized[name] = _positive_integer(config.get(name, default), name)
    encoder = config.get("force_encoder_type", "mlp")
    if not isinstance(encoder, str) or encoder not in ("mlp", "temporal_conv", "transformer"):
        raise ValueError(f"Unsupported force_encoder_type: {encoder!r}")
    architecture = config.get("force_fusion_architecture", "prefix")
    if architecture not in ("prefix", "moe"):
        raise ValueError(f"Unsupported force fusion architecture: {architecture!r}")
    if "force_fusion_architecture" in config:
        normalized["force_fusion_architecture"] = architecture
    if architecture == "moe":
        for name, default in (
            ("force_moe_num_experts", 4),
            ("force_moe_attention_heads", 4),
            ("force_moe_fusion_width", 256),
            ("force_moe_expert_hidden_dim", 256),
        ):
            normalized[name] = _positive_integer(config.get(name, default), name)
        if normalized["force_moe_fusion_width"] % normalized["force_moe_attention_heads"]:
            raise ValueError("MoE fusion width must be divisible by attention heads")
        routing = config.get("force_moe_routing", "top-1")
        if routing not in ("top-1", "soft"):
            raise ValueError(f"Unsupported force MoE routing: {routing!r}")
        normalized["force_moe_routing"] = routing
    normalized["force_encoder_type"] = encoder
    if "observation_history" in config:
        normalized["observation_history"] = history_contract(config["observation_history"])
    return normalized


def validate_evaluation_architecture(config: dict[str, Any], expected: str | None) -> None:
    if expected is None:
        return
    exp_norm = normalize_architecture_name(expected)
    actual = (
        ("multi_step_moe" if config.get("force_fusion_architecture", "prefix") == "moe" else "force")
        if config.get("use_force_tokens", False)
        else "no_force"
    )
    if actual != exp_norm:
        raise ValueError(f"Evaluation architecture mismatch: requested {exp_norm}, server {actual}")


def validate_force_evaluation_contract(dataset: Path, task: str) -> dict[str, Any]:
    path = Path(dataset) / "force_view_manifest.json"
    if task not in TASKS:
        raise ValueError(f"Unknown ForceLab task: {task}")
    if not path.is_file():
        raise ValueError(f"Missing force_view_manifest.json for {task}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    valid_field_pairs = (
        ["obs/extra/force_sensor_force", "obs/extra/force_sensor_moment"],
        ["obs/extra/raw_wrist_force_sensor_force", "obs/extra/raw_wrist_force_sensor_moment"],
    )
    expected_fields = manifest.get("force_h5_fields")
    if manifest.get("task") != task or expected_fields not in valid_field_pairs:
        raise ValueError(f"Force view task/source mismatch in {path}")
    metadata = manifest.get("source_force_metadata", {})
    for key, expected in EXPECTED_FORCE_METADATA.items():
        actual = metadata.get(key)
        if key == "force_torque_timing":
            if actual in ("pre_action", "pre_action_causal"):
                continue
            if actual is None and metadata.get("force_torque_aggregation") == "previous_control_interval_physx_substep_mean":
                continue
            raise ValueError(f"{path}: expected {key} in ('pre_action', 'pre_action_causal'), got {actual!r}")
        if actual != expected:
            raise ValueError(f"{path}: expected {key}={expected!r}, got {actual!r}")
    if manifest.get("force_dim") != 6 or manifest.get("force_delta_indices") != [0]:
        raise ValueError("Force dataset view must map one raw 6-D wrench per observation")
    modality = json.loads((Path(dataset) / "meta/modality.json").read_text(encoding="utf-8"))
    if modality.get("state", {}).get("wrench") != {
        "original_key": "observation.wrench",
        "start": 0,
        "end": 6,
    }:
        raise ValueError("Force view is missing the independent observation.wrench mapping")
    return {
        "enabled": True,
        "wrench_source": "incoming_joint",
        "runtime_frame": "TCP; torque shifted to the TCP origin",
        "sampling": "pre_action_previous_control_interval_physx_substep_mean",
        "training_h5_fields": expected_fields,
        "source_metadata_checked": True,
    }


def import_eval_runtime():
    graphics = configure_headless_nvidia_runtime()
    for path in (FORCELAB_ROOT, MANISKILL_ROOT, DIFFUSION_POLICY_ROOT):
        if not path.is_dir():
            raise FileNotFoundError(f"Required ForceLab path does not exist: {path}")
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import gymnasium as gym
    import torch
    from diffusion_policy.force.data import DEFAULT_AGENT_STATE_MODE, resolve_agent_state_keys
    from diffusion_policy.force.wrappers import _agent_state_from_eval_obs, _concat_last, _force6_from_eval_obs

    class ForceRGBObservationWrapper(gym.ObservationWrapper):
        def __init__(
            self,
            env,
            force_window: int = 1,
            agent_state_mode: str = DEFAULT_AGENT_STATE_MODE,
            force_torque_source: str = "incoming_joint",
            force_substep_mean: bool = True,
            zero_force_on_reset: bool = True,
        ) -> None:
            self.base_env = env.unwrapped
            self.force_window = int(force_window)
            self.agent_state_mode = agent_state_mode
            self.agent_state_keys = resolve_agent_state_keys(agent_state_mode)
            self.force_torque_source = force_torque_source
            self.force_substep_mean = bool(force_substep_mean)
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
                raise RuntimeError(f"Expected {expected} PhysX substeps, captured {len(samples)}")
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

        def observation(self, observation: dict[str, Any]) -> dict[str, Any]:
            sensor_data = observation["sensor_data"]
            rgb_images = [
                sensor_data[cam]["rgb"] for cam in sorted(sensor_data.keys()) if "rgb" in sensor_data[cam]
            ]
            if not rgb_images:
                raise RuntimeError("No RGB frames found in sensor_data")
            rgb = _concat_last(rgb_images)
            state = _agent_state_from_eval_obs(observation, self.base_env, self.agent_state_keys)
            if self._zero_next_force:
                force = torch.zeros((state.shape[0], 6), device=self.base_env.device, dtype=torch.float32)
                self._zero_next_force = False
            elif self._pending_substep_mean_force is not None:
                force = self._pending_substep_mean_force.to(device=self.base_env.device, dtype=torch.float32)
            else:
                force = _force6_from_eval_obs(
                    observation,
                    state.shape[0],
                    self.base_env.device,
                    self.base_env,
                    force_torque_source=self.force_torque_source,
                )
            return {
                "state": state,
                "force": force,
                "force_history": self._update_history(force),
                "rgb": rgb,
            }

    return gym, torch, ForceRGBObservationWrapper, graphics


def environment_runtime_info(env: Any) -> dict[str, str]:
    unwrapped = getattr(env, "unwrapped", env)
    backend = getattr(unwrapped, "backend", None)
    if backend is None:
        raise RuntimeError("ManiSkill environment does not expose backend runtime information")
    return {
        "sim_backend": str(backend.sim_backend),
        "sim_device": str(backend.sim_device),
        "render_backend": str(backend.render_backend),
        "render_device": str(backend.render_device),
        "torch_device": str(unwrapped.device),
    }


class Serializer:
    @staticmethod
    def _encode(obj: Any, chain: Any = None) -> Any:
        if isinstance(obj, np.ndarray) and obj.dtype.kind == "O":
            raise TypeError("object-dtype arrays are forbidden")
        return mnp.encode(obj, chain=chain)

    @staticmethod
    def _decode(obj: Any, chain: Any = None) -> Any:
        if isinstance(obj, dict):
            nd_value = obj.get(b"nd", obj.get("nd"))
            kind_value = obj.get(b"kind", obj.get("kind"))
            if nd_value and kind_value in (b"O", "O"):
                raise ValueError("object-dtype array payload is forbidden")
            marker = obj.get("__ndarray_class__", obj.get(b"__ndarray_class__"))
            if marker:
                payload = obj.get("as_npy", obj.get(b"as_npy"))
                return np.load(io.BytesIO(payload), allow_pickle=False)
        return mnp.decode(obj, chain=chain)

    @classmethod
    def dumps(cls, value: Any) -> bytes:
        return msgpack.packb(value, default=functools.partial(cls._encode, chain=lambda obj: obj))

    @classmethod
    def loads(cls, value: bytes) -> Any:
        return msgpack.unpackb(
            value,
            object_hook=functools.partial(cls._decode, chain=lambda obj: obj),
            raw=False,
        )


class PolicyClient:
    def __init__(self, host: str, port: int, timeout_ms: int) -> None:
        self.context = zmq.Context()
        self.host = host
        self.port = port
        self.timeout_ms = timeout_ms
        self._connect()

    def _connect(self) -> None:
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.connect(f"tcp://{self.host}:{self.port}")

    def call(self, endpoint: str, data: dict[str, Any] | None = None) -> Any:
        request: dict[str, Any] = {"endpoint": endpoint}
        if data is not None:
            request["data"] = data
        try:
            self.socket.send(Serializer.dumps(request))
            response = Serializer.loads(self.socket.recv())
        except zmq.error.Again:
            self.socket.close(linger=0)
            self._connect()
            raise
        if isinstance(response, dict) and "error" in response:
            raise RuntimeError(f"policy server: {response['error']}")
        return response

    def ping(self) -> bool:
        try:
            response = self.call("ping")
            return isinstance(response, dict) and response.get("status") == "ok"
        except (RuntimeError, zmq.error.ZMQError):
            return False

    def reset(self) -> None:
        self.call("reset", {"options": None})

    def get_action(self, observation: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        response = self.call("get_action", {"observation": observation, "options": None})
        if not isinstance(response, list | tuple) or len(response) != 2:
            raise TypeError(f"invalid policy response: {type(response)}")
        return response[0], response[1]

    def close(self) -> None:
        self.socket.close(linger=0)
        self.context.term()


def batched_observation(
    observation: dict[str, Any],
    prompt: str,
    histories: list[ForceHistoryBuffer] | None = None,
    observation_history: ObservationHistoryBuffer | None = None,
) -> dict[str, Any]:
    rgb = as_numpy(observation["rgb"])
    state = as_numpy(observation["state"]).astype(np.float32)
    if rgb.ndim != 4 or rgb.shape[1:] != (224, 224, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"Invalid batched RGB: {rgb.shape}, {rgb.dtype}")
    n = len(rgb)
    if state.shape != (n, 18) or not np.isfinite(state).all():
        raise ValueError(f"Invalid batched 18-D proprioceptive state: {state.shape}")
    result: dict[str, Any] = {
        "video": {"base_camera": rgb[:, None]},
        "state": {"joint_position": state[:, None, :9], "joint_velocity": state[:, None, 9:]},
        "language": {"annotation.human.task_description": [[prompt] for _ in range(n)]},
    }
    if histories is not None:
        if len(histories) != n:
            raise ValueError("Force history/environment batch mismatch")
        result["state"]["wrench"] = np.concatenate([h.as_array() for h in histories], axis=0)
    return observation_history.apply(result) if observation_history is not None else result


def decode_batch(action: dict[str, Any], n: int, horizon: int) -> np.ndarray:
    if set(action) != {"eef_delta", "gripper"}:
        raise ValueError(f"Unexpected action keys: {set(action)}")
    eef, grip = np.asarray(action["eef_delta"]), np.asarray(action["gripper"])
    if eef.ndim != 3 or eef.shape[0] != n or eef.shape[2] != 6 or grip.shape != (*eef.shape[:2], 1):
        raise ValueError(f"Invalid action batch: {eef.shape}, {grip.shape}")
    actions = np.concatenate([eef, grip], axis=-1).astype(np.float32)
    if not np.isfinite(actions).all() or horizon < 1 or horizon > actions.shape[1]:
        raise ValueError("Non-finite action or invalid execution horizon")
    return actions[:, :horizon]


def array_n(value: Any, n: int, dtype: Any) -> np.ndarray:
    raw = as_numpy(value)
    if not np.isfinite(raw).all():
        raise ValueError("Non-finite per-environment metric or terminal flag")
    result = raw.astype(dtype).reshape(-1)
    if result.size == 1:
        result = np.repeat(result, n)
    if result.shape != (n,):
        raise ValueError(f"Expected {n} per-environment values, got {result.shape}")
    return result


def batch_seeds(run_seed: int, episodes_per_seed: int, start: int, n: int, *, seed_bases: bool = False) -> list[int]:
    origin = run_seed if seed_bases else run_seed * episodes_per_seed
    return [origin + i for i in range(start, start + n)]


def summarize(values: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for key, entries in sorted(values.items()):
        array = np.asarray(entries, dtype=np.float64)
        result[key] = {
            "mean": float(array.mean()),
            "std": float(array.std()),
            "min": float(array.min()),
            "max": float(array.max()),
        }
    return result


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=normalize_task_name, choices=TASKS, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--timeout-ms", type=int, default=120000)
    parser.add_argument("--run-seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--environment-seed-bases", action="store_true")
    parser.add_argument("--episodes-per-seed", type=int, default=20)
    parser.add_argument("--execution-horizon", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--sim-backend", choices=("physx_cuda", "physx_cpu"), default="physx_cuda")
    parser.add_argument("--render-backend", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--observation-history-length", type=int, default=None)
    parser.add_argument("--render-check-only", action="store_true")
    parser.add_argument("--max-episode-steps", type=int, default=None)
    parser.add_argument("--ping-only", action="store_true")
    parser.add_argument("--use-force-tokens", action="store_true")
    parser.add_argument("--architecture", type=normalize_architecture_name, choices=("no_force", "multi_step_moe"), default=None)
    args = parser.parse_args(argv)
    if args.architecture is not None:
        if args.architecture == "no_force" and args.use_force_tokens:
            parser.error("no_force cannot enable force tokens")
        args.use_force_tokens = args.architecture != "no_force"
        args.output_dir = args.output_dir / args.architecture
        if (args.output_dir / f"{args.task}.json").exists():
            parser.error("Evaluation result already exists; choose a new --output-dir")
    if args.task == "weight_sorting" and args.num_envs != 1:
        parser.error("WeightSorting evaluation requires num_envs=1")
    if args.episodes_per_seed <= 0 or args.execution_horizon <= 0 or args.num_envs <= 0:
        parser.error("episode count, num-envs, and execution horizon must be positive")
    if args.episodes_per_seed % args.num_envs:
        parser.error("episodes-per-seed must be divisible by num-envs")
    return args


def evaluate(args: argparse.Namespace) -> None:
    if args.ping_only:
        client = PolicyClient(args.host, args.port, args.timeout_ms)
        try:
            if not client.ping():
                raise RuntimeError("policy server did not answer ping")
            print("POLICY SERVER OK", flush=True)
        finally:
            client.close()
        return

    spec = TASKS[args.task]
    dataset_name = str(spec["dataset"])
    max_steps = int(args.max_episode_steps or spec["max_episode_steps"])
    if max_steps < 1:
        raise ValueError("max episode steps must be positive")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / f"{args.task}.json"
    if report_path.exists() and not args.render_check_only:
        raise FileExistsError(f"Refusing to overwrite completed report: {report_path}")

    contract: dict[str, Any] = {"enabled": False}
    client = env = None
    counts = dict(
        requested=len(args.run_seeds) * args.episodes_per_seed,
        completed=0,
        success=0,
        failed=0,
        abnormal=0,
        timeout=0,
    )
    records: list[dict[str, Any]] = []
    metrics: dict[str, list[float]] = defaultdict(list)
    predicted_horizon: int | None = None
    observation_config = history_contract()
    started = time.perf_counter()
    try:
        if args.use_force_tokens:
            contract = validate_force_evaluation_contract(args.data_root / dataset_name, args.task)
        if not args.render_check_only:
            client = PolicyClient(args.host, args.port, args.timeout_ms)
            if not client.ping():
                raise RuntimeError("Policy server did not answer ping")
            saved_config = client.call("get_force_config")
            validate_evaluation_architecture(saved_config, args.architecture)
            if args.use_force_tokens:
                force_cfg = validate_force_server_config(saved_config)
                observation_config = history_contract(force_cfg.get("observation_history"))
                contract["saved_model_config"] = force_cfg
                contract["history_offsets_control_steps"] = list(
                    range(
                        -(force_cfg["force_history_length"] - 1) * force_cfg["force_history_stride"],
                        1,
                        force_cfg["force_history_stride"],
                    )
                )
            else:
                force_cfg = None
                observation_config = history_contract(saved_config.get("observation_history"))
        else:
            force_cfg = None
        if args.observation_history_length is not None:
            if args.observation_history_length < 1:
                raise ValueError("observation_history_length must be positive")
            if args.render_check_only:
                offsets = list(range(1 - args.observation_history_length, 1))
                observation_config = history_contract(
                    dict(
                        video_delta_indices=offsets,
                        state_delta_indices=offsets,
                        state_history_length=args.observation_history_length,
                    )
                )
            elif any(
                len(observation_config[k]) != args.observation_history_length
                for k in ("video_delta_indices", "state_delta_indices")
            ):
                raise ValueError("Requested observation history differs from checkpoint")

        prompt = load_training_prompt(dataset_name, args.data_root)
        gym, torch, force_wrapper, graphics = import_eval_runtime()
        importlib.import_module(str(spec["registration_module"]))
        base = gym.make(
            str(spec["env_id"]),
            num_envs=args.num_envs,
            reconfiguration_freq=1,
            enhanced_determinism=True,
            control_mode="pd_ee_delta_pose",
            reward_mode="sparse",
            obs_mode="rgb",
            sim_backend=args.sim_backend,
            render_backend=args.render_backend,
            max_episode_steps=max_steps,
        )
        env = force_wrapper(
            base,
            force_window=1,
            agent_state_mode="qpos_qvel",
            force_torque_source="incoming_joint",
            force_substep_mean=True,
            zero_force_on_reset=True,
        )
        runtime = environment_runtime_info(base)
        if runtime.get("sim_backend") != args.sim_backend:
            raise RuntimeError(f"Requested sim_backend={args.sim_backend!r}, got {runtime.get('sim_backend')!r}")
        print(
            "VECTOR_ENVIRONMENT",
            json.dumps(dict(runtime=runtime, graphics=graphics, num_envs=args.num_envs, enhanced_determinism=True)),
            flush=True,
        )
        n = args.num_envs
        for run_seed in args.run_seeds:
            for start in range(0, args.episodes_per_seed, n):
                seeds = batch_seeds(
                    run_seed,
                    args.episodes_per_seed,
                    start,
                    n,
                    seed_bases=args.environment_seed_bases,
                )
                if client is not None:
                    client.reset()
                obs, _ = env.reset(seed=seeds)
                frames = [validate_rgb(frame, f"reset.env{i}") for i, frame in enumerate(as_numpy(obs["rgb"]))]
                observation_history = ObservationHistoryBuffer(observation_config)
                observation_history.reset(as_numpy(obs["rgb"]), as_numpy(obs["state"]))
                batched_observation(obs, prompt, observation_history=observation_history)
                if not np.isfinite(as_numpy(obs["force"])).all():
                    raise ValueError("Non-finite reset force")
                if args.render_check_only:
                    obs, _, _, _, _ = env.step(torch.zeros((n, 7), device=base.unwrapped.device))
                    frames_step = [validate_rgb(frame, f"step.env{i}") for i, frame in enumerate(as_numpy(obs["rgb"]))]
                    observation_history.append(as_numpy(obs["rgb"]), as_numpy(obs["state"]))
                    packed = batched_observation(obs, prompt, observation_history=observation_history)
                    if not np.isfinite(as_numpy(obs["force"])).all():
                        raise ValueError("Non-finite substep-mean force")
                    result = dict(
                        task=args.task,
                        num_envs=n,
                        graphics=graphics,
                        runtime=runtime,
                        environment_seeds=seeds,
                        reset_rgb=frames,
                        step_rgb=frames_step,
                        force_substeps=env.last_force_substep_count,
                        observation_history=observation_config,
                        video_input_shape=list(packed["video"]["base_camera"].shape),
                        state_input_shape=list(packed["state"]["joint_position"].shape),
                    )
                    (output / "VECTOR_PREFLIGHT.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                    (output / "VECTOR_PREFLIGHT.SUCCESS").write_text("ok\n", encoding="utf-8")
                    print("VECTOR_PREFLIGHT_OK", args.task, n, flush=True)
                    return

                histories = None
                if args.use_force_tokens and force_cfg is not None:
                    histories = [
                        ForceHistoryBuffer(force_cfg["force_history_length"], force_cfg["force_history_stride"])
                        for _ in range(n)
                    ]
                    for history, force in zip(histories, as_numpy(obs["force"])):
                        history.reset(force)

                done = np.zeros(n, bool)
                success_once, fail_once = np.zeros(n, bool), np.zeros(n, bool)
                returns, lengths = np.zeros(n), np.zeros(n, int)
                queue, infer_times = None, []
                batch_start = time.perf_counter()
                for step in range(max_steps):
                    if queue is None or queue.shape[1] == 0:
                        infer_start = time.perf_counter()
                        actions, _ = client.get_action(batched_observation(obs, prompt, histories, observation_history))
                        returned_horizon = np.asarray(actions["eef_delta"]).shape[1]
                        if predicted_horizon is not None and returned_horizon != predicted_horizon:
                            raise ValueError("Policy changed prediction horizon during evaluation")
                        predicted_horizon = returned_horizon
                        infer_times.append((time.perf_counter() - infer_start) * 1000)
                        queue = decode_batch(actions, n, args.execution_horizon)
                    action, queue = queue[:, 0].copy(), queue[:, 1:]
                    action[done] = 0
                    obs, reward, terminated, truncated, info = env.step(
                        torch.as_tensor(action, device=base.unwrapped.device)
                    )
                    force_now = as_numpy(obs["force"])
                    state_now = as_numpy(obs["state"])
                    observation_history.append(as_numpy(obs["rgb"]), state_now)
                    if (
                        force_now.shape != (n, 6)
                        or state_now.shape != (n, 18)
                        or not np.isfinite(force_now).all()
                        or not np.isfinite(state_now).all()
                    ):
                        raise ValueError("Invalid vector force/state after physics step")
                    if histories is not None:
                        for history, force in zip(histories, force_now):
                            history.append(force)
                    active = ~done
                    current_success = array_n(info.get("success", False), n, bool)
                    lengths[active] += 1
                    returns[active] += array_n(reward, n, float)[active]
                    success_once |= current_success & active
                    fail_once |= array_n(info.get("fail", False), n, bool) & active
                    term, trunc = array_n(terminated, n, bool), array_n(truncated, n, bool)
                    if step == max_steps - 1:
                        trunc |= active
                    newly_done = active & trunc
                    if newly_done.any():
                        for i in np.flatnonzero(newly_done):
                            merged = {
                                "success_once": float(success_once[i]),
                                "success_at_end": float(current_success[i]),
                                "fail_once": float(fail_once[i]),
                                "episode_len": int(lengths[i]),
                                "return": float(returns[i]),
                                "reward": float(returns[i] / lengths[i]),
                            }
                            for key, value in merged.items():
                                metrics[key].append(value)
                            records.append(
                                dict(
                                    run_seed=run_seed,
                                    episode_index=start + int(i),
                                    environment_seed=seeds[i],
                                    vector_slot=int(i),
                                    success=bool(success_once[i]),
                                    terminated=bool(term[i]),
                                    truncated=bool(trunc[i]),
                                    elapsed_seconds=time.perf_counter() - batch_start,
                                    policy_infer_ms_mean=float(np.mean(infer_times)),
                                    metrics=merged,
                                )
                            )
                            counts["completed"] += 1
                            counts["success" if success_once[i] else "failed"] += 1
                        done |= newly_done
                        print("VECTOR_EPISODES", json.dumps(counts), flush=True)
                    if done.all():
                        break
                if not done.all():
                    raise RuntimeError("Vector batch did not finish all episodes")

        records.sort(key=lambda r: (r["run_seed"], r["episode_index"]))
        if (
            counts["completed"] != counts["requested"]
            or len({r["environment_seed"] for r in records}) != counts["requested"]
        ):
            raise RuntimeError("Incomplete or duplicate vector episode accounting")
        report = dict(
            task=args.task,
            dataset=dataset_name,
            env_id=str(spec["env_id"]),
            prompt=prompt,
            run_seeds=args.run_seeds,
            environment_seed_mode="base" if args.environment_seed_bases else "group_index",
            episodes_per_seed=args.episodes_per_seed,
            num_envs=n,
            execution_horizon=args.execution_horizon,
            action_horizon=predicted_horizon,
            max_episode_steps=max_steps,
            agent_state_mode="qpos_qvel",
            state_dim=18,
            force_torque_source="incoming_joint",
            force_sampling="causal_physx_substep_mean",
            policy_force_contract=contract,
            observation_history=observation_config,
            environment_runtime=runtime,
            enhanced_determinism=True,
            episode_counts=counts,
            episode_records=records,
            success_rate=counts["success"] / counts["requested"],
            success_at_end_rate=sum(r["metrics"]["success_at_end"] for r in records) / counts["requested"],
            metrics=summarize(metrics),
            wall_seconds=time.perf_counter() - started,
        )
        temp = report_path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temp.replace(report_path)
        print("VECTOR_EVALUATION_COMPLETE", report_path, counts, flush=True)
    except BaseException as exc:
        counts["abnormal"] += 1
        if isinstance(exc, zmq.error.Again):
            counts["timeout"] += 1
        (output / "VECTOR_EVAL.FAILED").write_text(traceback.format_exc(), encoding="utf-8")
        (output / "failure.json").write_text(
            json.dumps(dict(episode_counts=counts, episode_records=records), indent=2) + "\n",
            encoding="utf-8",
        )
        raise
    finally:
        if env is not None:
            env.close()
        if client is not None:
            client.close()


if __name__ == "__main__":
    evaluate(parse_args())
