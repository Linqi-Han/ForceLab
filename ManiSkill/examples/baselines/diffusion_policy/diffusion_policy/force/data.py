from __future__ import annotations

import atexit
try:
    import fcntl
except ImportError:
    fcntl = None
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Dict, List, Literal, Optional, Sequence
import uuid

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


# Support both full 26-D and 18-D (qpos + qvel) Panda proprioceptive state layouts.
AGENT_STATE_MODES = {
    "legacy_full": ("qpos", "qvel", "tcp_pose", "gripper_state"),
    "qpos_qvel_tcp_gripper": ("qpos", "qvel", "tcp_pose", "gripper_state"),
    "tcp_gripper": ("tcp_pose", "gripper_state"),
    "qpos_qvel": ("qpos", "qvel"),
}
DEFAULT_AGENT_STATE_MODE = "qpos_qvel"
AGENT_STATE_KEYS = AGENT_STATE_MODES[DEFAULT_AGENT_STATE_MODE]
FORCE_KEYS = ("force_sensor_force", "force_sensor_moment")
FORCE_H5_INPUT_FIELDS = {
    "policy": FORCE_KEYS,
    "raw_wrist": (
        "raw_wrist_force_sensor_force",
        "raw_wrist_force_sensor_moment",
    ),
}
PHASE_NAMES = {0: "free_space", 1: "pre_contact", 2: "contact"}
FORCE_INPUT_TRANSFORMS = ("full6", "force_xyz", "fz_norm")
SHARED_CACHE_SCHEMA = 2
SHARED_CACHE_LEASE_PREFIX = ".lease-"


def _shared_cache_has_users(directory: Path) -> bool:
    """Check leases while the cache's outer lock is held.

    An inherited lease descriptor remains locked until every forked data-loader
    worker closes it, so a parent exiting early cannot remove mapped files.
    """
    for lease in directory.glob(f"{SHARED_CACHE_LEASE_PREFIX}*"):
        try:
            with lease.open("rb") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return True
        except OSError:
            # An unreadable lease must never be mistaken for an inactive user.
            return True
    return False


def _release_shared_cpu_cache(
    directory: Path,
    lock_path: Path,
    lease_fd: int,
    identity: Dict[str, Any],
    owner_pid: int,
) -> None:
    """Remove only this version's cache after its last process exits normally."""
    if os.getpid() != owner_pid:
        return  # Forked workers inherited the descriptor, but not ownership.
    try:
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            os.close(lease_fd)
            if not directory.is_dir() or directory.is_symlink():
                return
            digest = hashlib.sha256(
                json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()[:24]
            if directory.name != digest or lock_path != directory.parent / f"{digest}.lock":
                return
            complete = directory / "complete.json"
            if not complete.is_file() or json.loads(complete.read_text()) != identity:
                return
            if identity.get("schema") != SHARED_CACHE_SCHEMA:
                return
            if _shared_cache_has_users(directory):
                return
            shutil.rmtree(directory)
            print(f"[ForceRGBH5Dataset] Removed unused shared CPU cache {directory}", flush=True)
    except Exception as exc:
        # Cleanup must never turn a completed training run into a failure.
        print(f"[ForceRGBH5Dataset] Shared cache cleanup skipped: {exc!r}", flush=True)


def transform_force_history_torch(
    force_history: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Apply a shape-preserving transform to ``[..., time, wrench6]``."""
    if mode not in FORCE_INPUT_TRANSFORMS:
        raise ValueError(
            f"unsupported force input transform {mode!r}; "
            f"expected one of {FORCE_INPUT_TRANSFORMS}"
        )
    if force_history.shape[-1] != 6:
        raise ValueError(
            "force history must end in six wrench channels, got "
            f"{tuple(force_history.shape)}"
        )
    if mode == "full6":
        return force_history
    if mode == "force_xyz":
        transformed = force_history.clone()
        transformed[..., 3:] = 0
        return transformed

    median_fz = force_history[..., 2].median(dim=-1, keepdim=True).values
    median_force_norm = torch.linalg.vector_norm(
        force_history[..., :3], dim=-1
    ).median(dim=-1, keepdim=True).values
    transformed = torch.zeros_like(force_history)
    transformed[..., 0] = median_fz.expand_as(force_history[..., 0])
    transformed[..., 1] = median_force_norm.expand_as(force_history[..., 1])
    return transformed


def normalize_sim_backend(sim_backend: str) -> str:
    backend = (sim_backend or "").strip().lower()
    if backend in {"cpu", "physx_cpu"}:
        return "physx_cpu"
    if backend in {"gpu", "cuda", "physx_cuda"}:
        return "physx_cuda"
    return sim_backend


def sorted_traj_keys(h5file: h5py.File) -> List[str]:
    return sorted(
        [k for k in h5file.keys() if k.startswith("traj_")],
        key=lambda k: int(k.split("_")[-1]),
    )


def resolve_agent_state_keys(agent_state_mode: str) -> tuple[str, ...]:
    try:
        return AGENT_STATE_MODES[agent_state_mode]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported agent_state_mode={agent_state_mode!r}; "
            f"expected one of {tuple(AGENT_STATE_MODES)}"
        ) from exc


def build_state_from_agent_np(
    agent: Dict[str, Any],
    state_keys: Sequence[str] = AGENT_STATE_KEYS,
) -> np.ndarray:
    missing = [k for k in state_keys if k not in agent]
    if missing:
        raise KeyError(f"obs/agent missing required fields: {missing}")
    parts = []
    for key in state_keys:
        arr = np.asarray(agent[key], dtype=np.float32)
        if key == "gripper_state" and arr.ndim == 1:
            arr = arr[:, None]
        parts.append(arr.reshape(arr.shape[0], -1))
    lengths = [p.shape[0] for p in parts]
    if len(set(lengths)) != 1:
        raise ValueError(f"agent state lengths are inconsistent: {lengths}")
    return np.concatenate(parts, axis=-1).astype(np.float32)


def extract_force6_np(obs: Dict[str, Any], steps: int) -> np.ndarray:
    extra = obs.get("extra", {}) if isinstance(obs, dict) else {}
    if not isinstance(extra, dict):
        return np.zeros((steps, 6), dtype=np.float32)

    def _force_part(name: str) -> np.ndarray:
        arr = extra.get(name)
        if arr is None:
            return np.zeros((steps, 3), dtype=np.float32)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 1:
            if arr.shape[0] != 3:
                return np.zeros((steps, 3), dtype=np.float32)
            arr = np.repeat(arr[None], steps, axis=0)
        arr = arr.reshape(arr.shape[0], -1)
        if arr.shape[1] < 3:
            return np.zeros((steps, 3), dtype=np.float32)
        arr = arr[:, :3]
        if arr.shape[0] == steps + 1:
            arr = arr[:-1]
        if arr.shape[0] < steps:
            arr = np.concatenate([arr, np.repeat(arr[-1:], steps - arr.shape[0], axis=0)], axis=0)
        if arr.shape[0] > steps:
            arr = arr[:steps]
        return arr.astype(np.float32)

    return np.concatenate(
        [_force_part("force_sensor_force"), _force_part("force_sensor_moment")],
        axis=-1,
    ).astype(np.float32)


def compute_phase_id_from_force_np(
    force: np.ndarray,
    contact_threshold: float,
    pre_contact_window: int,
) -> np.ndarray:
    """Fallback phase labels: 0 free-space, 1 pre-contact, 2 contact."""
    force = np.asarray(force, dtype=np.float32)
    if force.ndim == 1:
        force = force[:, None]
    force_norm = np.linalg.norm(force[:, :3], axis=-1)
    contact = force_norm >= float(contact_threshold)
    phase = np.zeros(force.shape[0], dtype=np.int8)
    phase[contact] = 2
    onsets = np.flatnonzero(contact & np.concatenate([[True], ~contact[:-1]]))
    for onset in onsets:
        start = max(0, int(onset) - int(pre_contact_window))
        phase[start:onset] = np.maximum(phase[start:onset], 1)
    return phase.astype(np.int8)


def build_rgb_obs_np(obs: Dict[str, Any]) -> np.ndarray:
    sensor_data = obs["sensor_data"]
    rgb_list = []
    for cam_name in sorted(sensor_data.keys()):
        cam = sensor_data[cam_name]
        if "rgb" in cam:
            rgb_list.append(np.asarray(cam["rgb"]))
    if not rgb_list:
        raise RuntimeError("No RGB frames found in obs/sensor_data")
    return np.transpose(np.concatenate(rgb_list, axis=-1), (0, 3, 1, 2))


def build_force_history_np(force: np.ndarray, indices: np.ndarray, force_window: int) -> np.ndarray:
    histories = []
    max_idx = force.shape[0] - 1
    offsets = np.arange(-(force_window - 1), 1, dtype=np.int64)
    for idx in indices:
        hist_idx = np.clip(idx + offsets, 0, max_idx)
        histories.append(force[hist_idx])
    return np.stack(histories, axis=0).astype(np.float32)


def pad_sequence_np(values: np.ndarray, start: int, length: int) -> np.ndarray:
    indices = np.clip(np.arange(start, start + length, dtype=np.int64), 0, values.shape[0] - 1)
    return values[indices]


class ForceRGBH5Dataset(Dataset):
    def __init__(
        self,
        data_path: str,
        obs_horizon: int,
        pred_horizon: int,
        control_mode: str,
        force_window: int,
        num_traj: Optional[int] = None,
        include_current_force: bool = True,
        include_force_history: bool = True,
        include_phase_labels: bool = False,
        require_phase_id: bool = False,
        phase_contact_threshold: float = 1.0,
        phase_pre_contact_window: int = 4,
        cache_device: str = "none",
        agent_state_mode: str = DEFAULT_AGENT_STATE_MODE,
        force_h5_input: Literal["policy", "raw_wrist"] = "policy",
        force_input_transform: str = "full6",
        use_recovery_sample_weight: bool = False,
    ) -> None:
        self.data_path = str(data_path)
        self.obs_horizon = int(obs_horizon)
        self.pred_horizon = int(pred_horizon)
        self.force_window = int(force_window)
        self.agent_state_mode = agent_state_mode
        self.agent_state_keys = resolve_agent_state_keys(agent_state_mode)
        if force_h5_input not in FORCE_H5_INPUT_FIELDS:
            raise ValueError(
                "force_h5_input must be one of "
                f"{tuple(FORCE_H5_INPUT_FIELDS)}"
            )
        self.force_h5_input = force_h5_input
        self.force_h5_fields = FORCE_H5_INPUT_FIELDS[force_h5_input]
        if force_input_transform not in FORCE_INPUT_TRANSFORMS:
            raise ValueError(
                f"force_input_transform must be one of {FORCE_INPUT_TRANSFORMS}"
            )
        self.force_input_transform = force_input_transform
        self.use_recovery_sample_weight = bool(use_recovery_sample_weight)
        self.include_current_force = bool(include_current_force)
        self.include_force_history = bool(include_force_history)
        self.include_phase_labels = bool(include_phase_labels)
        self.require_phase_id = bool(require_phase_id)
        self.phase_contact_threshold = float(phase_contact_threshold)
        self.phase_pre_contact_window = int(phase_pre_contact_window)
        self.include_any_force = (
            self.include_current_force
            or self.include_force_history
            or self.include_phase_labels
        )
        self.cache_device = (cache_device or "none").strip().lower()
        if self.cache_device not in {"none", "cpu", "cuda"}:
            raise ValueError("cache_device must be one of: none, cpu, cuda")
        if self.cache_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("cache_device='cuda' requested but CUDA is not available")
        self._cache_torch_device = (
            torch.device(self.cache_device) if self.cache_device != "none" else None
        )
        self._h5_file: Optional[h5py.File] = None
        self.trajectories: Optional[List[Dict[str, torch.Tensor]]] = None

        with h5py.File(self.data_path, "r") as h5file:
            traj_keys = sorted_traj_keys(h5file)
            if num_traj is not None:
                if num_traj > len(traj_keys):
                    raise ValueError(f"num_traj={num_traj} > available trajectories={len(traj_keys)}")
                traj_keys = traj_keys[:num_traj]
            if not traj_keys:
                raise ValueError(f"No traj_* groups found in {self.data_path}")

            action_dim = int(h5file[traj_keys[0]]["actions"].shape[1])
            self.action_dim = action_dim
            self.pad_absolute_action_with_last = control_mode == "pd_joint_pos"
            if "delta_pos" in control_mode or control_mode == "base_pd_joint_vel_arm_pd_joint_vel":
                self.pad_action_arm = np.zeros((action_dim - 1,), dtype=np.float32)
            elif self.pad_absolute_action_with_last:
                # A zero arm command is a neutral no-op for delta controllers,
                # but not for an absolute joint-position controller.  At the
                # padded end of a sequence, hold the final complete command.
                self.pad_action_arm = None
            else:
                raise NotImplementedError(f"Control mode {control_mode} is not supported")

            self.traj_keys = traj_keys
            self.action_lengths: List[int] = []
            self.obs_lengths: List[int] = []
            self.action_loss_masks: List[np.ndarray] = []
            self.recovery_sample_weights: List[np.ndarray] = []
            self.slices: List[tuple[int, int]] = []
            self.slice_phases: List[int] = []
            self.slice_action_loss_weights: List[float] = []
            total_transitions = 0
            trajectories_with_action_loss_mask = 0
            trajectories_with_recovery_sample_weight = 0
            masked_action_steps = 0
            recovery_weighted_action_steps = 0
            fully_masked_windows_filtered = 0
            pad_before = self.obs_horizon - 1
            pad_after = self.pred_horizon - self.obs_horizon

            for traj_idx, key in enumerate(self.traj_keys):
                traj = h5file[key]
                extra = traj["obs"].get("extra")
                missing_force_fields = [
                    field
                    for field in self.force_h5_fields
                    if extra is None or field not in extra
                ]
                if missing_force_fields:
                    raise KeyError(
                        f"{key}: force_h5_input={self.force_h5_input!r} requires "
                        f"obs/extra fields {self.force_h5_fields}, missing "
                        f"{missing_force_fields}"
                    )
                action_len = int(traj["actions"].shape[0])
                obs_len = int(traj["obs"]["agent"]["qpos"].shape[0])
                if obs_len not in (action_len, action_len + 1):
                    raise ValueError(
                        f"{key}: obs length {obs_len} must equal action length {action_len} or {action_len + 1}"
                    )
                self.action_lengths.append(action_len)
                self.obs_lengths.append(obs_len)
                if "action_loss_mask" in traj:
                    action_loss_mask = np.asarray(traj["action_loss_mask"][()]).reshape(-1)
                    if action_loss_mask.shape[0] != action_len:
                        raise ValueError(
                            f"{key}: action_loss_mask length {action_loss_mask.shape[0]} "
                            f"must equal action length {action_len}"
                        )
                    if not np.isin(action_loss_mask, (0, 1)).all():
                        raise ValueError(f"{key}: action_loss_mask must contain only 0/1 values")
                    action_loss_mask = action_loss_mask.astype(bool)
                    trajectories_with_action_loss_mask += 1
                    masked_action_steps += int((~action_loss_mask).sum())
                else:
                    action_loss_mask = np.ones(action_len, dtype=bool)
                self.action_loss_masks.append(action_loss_mask)
                if self.use_recovery_sample_weight and "recovery_sample_weight" in traj:
                    recovery_sample_weight = np.asarray(
                        traj["recovery_sample_weight"][()], dtype=np.float32
                    ).reshape(-1)
                    if recovery_sample_weight.shape[0] != action_len:
                        raise ValueError(
                            f"{key}: recovery_sample_weight length "
                            f"{recovery_sample_weight.shape[0]} must equal action length {action_len}"
                        )
                    if not np.isfinite(recovery_sample_weight).all() or (
                        recovery_sample_weight <= 0
                    ).any():
                        raise ValueError(
                            f"{key}: recovery_sample_weight must be finite and positive"
                        )
                    trajectories_with_recovery_sample_weight += 1
                    recovery_weighted_action_steps += int(
                        (recovery_sample_weight > 1.0).sum()
                    )
                else:
                    recovery_sample_weight = np.ones(action_len, dtype=np.float32)
                self.recovery_sample_weights.append(recovery_sample_weight)
                total_transitions += action_len
                phase = self._read_or_build_phase_np(traj["obs"], obs_len)
                for start in range(-pad_before, action_len - self.pred_horizon + pad_after + 1):
                    action_start = start + self.obs_horizon - 1
                    action_end = action_start + self.pred_horizon
                    # Boundary padding remains a valid target by the baseline
                    # contract.  Skip only windows whose complete PH consists
                    # of real H5 actions explicitly marked unsupervised.
                    has_boundary_padding = action_start < 0 or action_end > action_len
                    real_start = max(0, action_start)
                    real_end = min(action_len, action_end)
                    if (
                        not has_boundary_padding
                        and real_start < real_end
                        and not action_loss_mask[real_start:real_end].any()
                    ):
                        fully_masked_windows_filtered += 1
                        continue
                    self.slices.append((traj_idx, start))
                    label_idx = int(np.clip(start + self.obs_horizon - 1, 0, phase.shape[0] - 1))
                    self.slice_phases.append(int(phase[label_idx]))
                    self.slice_action_loss_weights.append(1.0)

        print(
            f"[ForceRGBH5Dataset] Indexed {len(self.traj_keys)} trajectories, "
            f"{total_transitions} transitions, {len(self.slices)} training windows"
        )
        print(
            "[ForceRGBH5Dataset] fully masked windows filtered: "
            f"{fully_masked_windows_filtered}"
        )
        print(
            "[ForceRGBH5Dataset] action_loss_mask: "
            f"present={trajectories_with_action_loss_mask}/{len(self.traj_keys)} trajectories, "
            f"fallback_all_valid={len(self.traj_keys) - trajectories_with_action_loss_mask}, "
            f"masked_steps={masked_action_steps}"
        )
        print(
            "[ForceRGBH5Dataset] recovery_sample_weight: "
            f"enabled={self.use_recovery_sample_weight}, "
            f"present={trajectories_with_recovery_sample_weight}/{len(self.traj_keys)}, "
            f"weighted_steps={recovery_weighted_action_steps}"
        )
        phase_arr = np.asarray(self.slice_phases, dtype=np.int64)
        phase_counts = {
            PHASE_NAMES.get(int(pid), str(int(pid))): int((phase_arr == pid).sum())
            for pid in sorted(set(self.slice_phases))
        }
        print(f"[ForceRGBH5Dataset] window phase counts: {phase_counts}")
        print(
            "[ForceRGBH5Dataset] fields: "
            f"current_force={self.include_current_force}, "
            f"force_history={self.include_force_history}, "
            f"phase_labels={self.include_phase_labels}, "
            f"agent_state_mode={self.agent_state_mode}, "
            f"cache_device={self.cache_device}"
        )
        print(
            "[ForceRGBH5Dataset] force input config: "
            f"h5_input={self.force_h5_input}, "
            f"h5_fields={self.force_h5_fields}, "
            f"transform={self.force_input_transform}"
        )
        if self.cache_device != "none":
            self._load_cache()

    def _file(self) -> h5py.File:
        if self._h5_file is None:
            self._h5_file = h5py.File(self.data_path, "r")
        return self._h5_file

    def _to_cache_tensor(self, array: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(np.ascontiguousarray(array))
        if self._cache_torch_device is not None:
            tensor = tensor.to(self._cache_torch_device)
        return tensor

    def _load_cache(self) -> None:
        default_cache_dir = (
            f"/dev/shm/forcelab_dataset_cache_{os.getuid()}"
            if hasattr(os, "getuid")
            else ""
        )
        if (
            fcntl is not None
            and self.cache_device == "cpu"
            and os.environ.get(
                "FORCELAB_SHARED_DATASET_CACHE", default_cache_dir
            ).strip().lower()
            not in {"", "0", "false", "off", "none"}
        ):
            try:
                self._load_shared_cpu_cache()
                return
            except Exception as exc:
                print(
                    "[ForceRGBH5Dataset] Shared CPU cache unavailable; "
                    f"falling back to private HDF5 cache: {exc!r}",
                    flush=True,
                )

        self._load_private_cache()

    def _load_private_cache(self) -> None:
        trajectories: List[Dict[str, torch.Tensor]] = []
        with h5py.File(self.data_path, "r") as h5file:
            for traj_idx, key in enumerate(self.traj_keys):
                traj = h5file[key]
                obs_group = traj["obs"]
                item: Dict[str, torch.Tensor] = {
                    "actions": self._to_cache_tensor(
                        np.asarray(traj["actions"], dtype=np.float32)
                    ),
                    "action_loss_mask": self._to_cache_tensor(
                        self.action_loss_masks[traj_idx]
                    ),
                    "recovery_sample_weight": self._to_cache_tensor(
                        self.recovery_sample_weights[traj_idx]
                    ),
                    "state": self._to_cache_tensor(
                        build_state_from_agent_np(
                            {
                                state_key: obs_group["agent"][state_key][()]
                                for state_key in self.agent_state_keys
                            },
                            state_keys=self.agent_state_keys,
                        )
                    ),
                    "rgb": self._to_cache_tensor(
                        build_rgb_obs_np(
                            {
                                "sensor_data": {
                                    cam_name: {"rgb": cam_group["rgb"][()]}
                                    for cam_name, cam_group in obs_group["sensor_data"].items()
                                    if "rgb" in cam_group
                                }
                            }
                        )
                    ),
                }
                if self.include_any_force:
                    item["force"] = self._to_cache_tensor(
                        extract_force6_np(
                            {
                                "extra": {
                                    canonical_key: obs_group["extra"][source_key][()]
                                    for canonical_key, source_key in zip(
                                        FORCE_KEYS, self.force_h5_fields
                                    )
                                }
                            },
                            steps=self.obs_lengths[traj_idx],
                        )
                    )
                if self.include_phase_labels:
                    item["phase_id"] = self._to_cache_tensor(
                        self._read_or_build_phase_np(obs_group, self.obs_lengths[traj_idx])
                    )
                trajectories.append(item)
        self.trajectories = trajectories
        print(
            f"[ForceRGBH5Dataset] Cached {len(trajectories)} trajectories on "
            f"{self.cache_device}"
        )

    def _shared_cache_identity(self) -> Dict[str, Any]:
        source = Path(self.data_path).resolve()
        stat = source.stat()
        validation_digest = None
        for candidate in (
            source.with_suffix(".validation.json"),
            source.parent / "validation.json",
        ):
            if candidate.is_file():
                try:
                    validation = json.loads(candidate.read_text())
                    validation_digest = validation.get("sha256") or validation.get("h5_sha256")
                except (OSError, ValueError, TypeError):
                    pass
                if validation_digest:
                    break
        return {
            "schema": SHARED_CACHE_SCHEMA,
            "source": str(source),
            "source_size": stat.st_size,
            "source_mtime_ns": stat.st_mtime_ns,
            "source_sha256": validation_digest,
            "traj_keys": self.traj_keys,
            "agent_state_keys": list(self.agent_state_keys),
            "force_h5_fields": list(self.force_h5_fields),
            "phase_contact_threshold": self.phase_contact_threshold,
            "phase_pre_contact_window": self.phase_pre_contact_window,
        }

    @staticmethod
    def _atomic_save_npy(path: Path, value: np.ndarray) -> None:
        temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
        with temporary.open("wb") as handle:
            np.save(handle, np.ascontiguousarray(value), allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)

    def _shared_cache_required_bytes(self) -> int:
        required = 0
        with h5py.File(self.data_path, "r") as h5file:
            for traj_idx, key in enumerate(self.traj_keys):
                traj = h5file[key]
                required += int(np.prod(traj["actions"].shape)) * np.dtype(np.float32).itemsize
                obs = traj["obs"]
                required += sum(
                    int(np.prod(obs["agent"][name].shape)) * np.dtype(np.float32).itemsize
                    for name in self.agent_state_keys
                )
                required += sum(
                    int(np.prod(camera["rgb"].shape)) * camera["rgb"].dtype.itemsize
                    for camera in obs["sensor_data"].values()
                    if "rgb" in camera
                )
                required += self.obs_lengths[traj_idx] * (6 * 4 + 1)
        # NPY headers and filesystem metadata are small; keep a conservative
        # margin so a shared-cache build cannot exhaust tmpfs.
        return int(required * 1.02) + (2 << 30)

    def _shared_cache_paths_complete(self, directory: Path) -> bool:
        if not (directory / "complete.json").is_file():
            return False
        expected = ("actions", "state", "rgb", "force", "phase_id")
        return all(
            (directory / f"traj_{index:06d}_{field}.npy").is_file()
            for index in range(len(self.traj_keys))
            for field in expected
        )

    def _build_shared_cpu_cache(
        self, directory: Path, identity: Dict[str, Any]
    ) -> None:
        required = self._shared_cache_required_bytes()
        free = shutil.disk_usage(directory).free
        if free < required:
            raise OSError(
                f"shared cache needs about {required / (1 << 30):.1f} GiB, "
                f"but only {free / (1 << 30):.1f} GiB is free"
            )
        with h5py.File(self.data_path, "r") as h5file:
            for traj_idx, key in enumerate(self.traj_keys):
                traj = h5file[key]
                obs_group = traj["obs"]
                values = {
                    "actions": np.asarray(traj["actions"], dtype=np.float32),
                    "state": build_state_from_agent_np(
                        {
                            state_key: obs_group["agent"][state_key][()]
                            for state_key in self.agent_state_keys
                        },
                        state_keys=self.agent_state_keys,
                    ),
                    "rgb": build_rgb_obs_np(
                        {
                            "sensor_data": {
                                cam_name: {"rgb": cam_group["rgb"][()]}
                                for cam_name, cam_group in obs_group["sensor_data"].items()
                                if "rgb" in cam_group
                            }
                        }
                    ),
                    "force": extract_force6_np(
                        {
                            "extra": {
                                canonical_key: obs_group["extra"][source_key][()]
                                for canonical_key, source_key in zip(
                                    FORCE_KEYS, self.force_h5_fields
                                )
                            }
                        },
                        steps=self.obs_lengths[traj_idx],
                    ),
                    "phase_id": self._read_or_build_phase_np(
                        obs_group, self.obs_lengths[traj_idx]
                    ),
                }
                for field, value in values.items():
                    self._atomic_save_npy(
                        directory / f"traj_{traj_idx:06d}_{field}.npy", value
                    )
        complete = directory / "complete.json"
        temporary = complete.with_name(f".{complete.name}.tmp-{os.getpid()}")
        temporary.write_text(json.dumps(identity, sort_keys=True) + "\n")
        os.replace(temporary, complete)

    def _load_shared_cpu_cache(self) -> None:
        if fcntl is None:
            raise RuntimeError("Shared CPU cache requires POSIX fcntl locking")
        default_cache_dir = (
            f"/dev/shm/forcelab_dataset_cache_{os.getuid()}"
            if hasattr(os, "getuid")
            else "/dev/shm/forcelab_dataset_cache"
        )
        configured = os.environ.get(
            "FORCELAB_SHARED_DATASET_CACHE", default_cache_dir
        )
        root = Path(configured).resolve()
        root.mkdir(parents=True, exist_ok=True)
        identity = self._shared_cache_identity()
        digest = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:24]
        directory = root / digest
        lock_path = root / f"{digest}.lock"
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            directory.mkdir(parents=True, exist_ok=True)
            complete = directory / "complete.json"
            valid = False
            if complete.is_file():
                try:
                    stored_identity = json.loads(complete.read_text())
                except (OSError, ValueError, TypeError) as exc:
                    raise RuntimeError(f"Unreadable shared cache identity: {complete}") from exc
                if stored_identity != identity:
                    raise RuntimeError(f"Shared cache identity differs: {directory}")
                valid = self._shared_cache_paths_complete(directory)
            if not valid:
                if _shared_cache_has_users(directory):
                    raise RuntimeError(f"Incomplete shared cache is still in use: {directory}")
                # An interrupted build can leave many large files behind.
                # The outer lock and absence of active leases make rebuilding safe.
                shutil.rmtree(directory)
                directory.mkdir()
                print(
                    f"[ForceRGBH5Dataset] Building shared CPU cache {directory}",
                    flush=True,
                )
                try:
                    self._build_shared_cpu_cache(directory, identity)
                except BaseException:
                    shutil.rmtree(directory)
                    raise
            lease_path = directory / (
                f"{SHARED_CACHE_LEASE_PREFIX}{os.getpid()}-{uuid.uuid4().hex}"
            )
            lease_fd = os.open(
                lease_path, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_CLOEXEC, 0o600
            )
            try:
                fcntl.flock(lease_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BaseException:
                os.close(lease_fd)
                lease_path.unlink()
                raise

        try:
            trajectories: List[Dict[str, torch.Tensor]] = []
            for traj_idx in range(len(self.traj_keys)):
                def mapped(field: str) -> torch.Tensor:
                    # Copy-on-write mapping shares clean pages among readers.
                    array = np.load(
                        directory / f"traj_{traj_idx:06d}_{field}.npy",
                        mmap_mode="c",
                        allow_pickle=False,
                    )
                    return torch.from_numpy(array)

                item: Dict[str, torch.Tensor] = {
                    "actions": mapped("actions"),
                    "action_loss_mask": self._to_cache_tensor(
                        self.action_loss_masks[traj_idx]
                    ),
                    "recovery_sample_weight": self._to_cache_tensor(
                        self.recovery_sample_weights[traj_idx]
                    ),
                    "state": mapped("state"),
                    "rgb": mapped("rgb"),
                }
                if self.include_any_force:
                    item["force"] = mapped("force")
                if self.include_phase_labels:
                    item["phase_id"] = mapped("phase_id")
                trajectories.append(item)
            self.trajectories = trajectories
            atexit.register(
                _release_shared_cpu_cache,
                directory,
                lock_path,
                lease_fd,
                identity,
                os.getpid(),
            )
        except BaseException:
            _release_shared_cpu_cache(
                directory, lock_path, lease_fd, identity, os.getpid()
            )
            raise
        print(
            f"[ForceRGBH5Dataset] Reused lossless shared CPU cache {directory} "
            f"for {len(trajectories)} trajectories",
            flush=True,
        )

    @staticmethod
    def _read_indices(ds: h5py.Dataset, indices: np.ndarray) -> np.ndarray:
        indices = np.asarray(indices, dtype=np.int64)
        lo = int(indices.min())
        hi = int(indices.max())
        block = ds[lo : hi + 1]
        return block[indices - lo]

    def _read_obs(
        self,
        obs_group: h5py.Group,
        indices: np.ndarray,
        include_force: bool,
    ) -> Dict[str, Any]:
        obs: Dict[str, Any] = {"agent": {}, "sensor_data": {}, "extra": {}}
        for key in self.agent_state_keys:
            obs["agent"][key] = self._read_indices(obs_group["agent"][key], indices)
        if include_force:
            for canonical_key, source_key in zip(FORCE_KEYS, self.force_h5_fields):
                obs["extra"][canonical_key] = self._read_indices(
                    obs_group["extra"][source_key], indices
                )
        for cam_name, cam_group in obs_group["sensor_data"].items():
            if "rgb" in cam_group:
                obs["sensor_data"][cam_name] = {"rgb": self._read_indices(cam_group["rgb"], indices)}
        return obs

    def _read_force(self, obs_group: h5py.Group, indices: np.ndarray) -> np.ndarray:
        obs: Dict[str, Any] = {"extra": {}}
        for canonical_key, source_key in zip(FORCE_KEYS, self.force_h5_fields):
            obs["extra"][canonical_key] = self._read_indices(
                obs_group["extra"][source_key], indices
            )
        return extract_force6_np(obs, steps=len(indices))

    def _read_or_build_phase_np(self, obs_group: h5py.Group, steps: int) -> np.ndarray:
        if "extra" in obs_group and "phase_id" in obs_group["extra"]:
            phase = np.asarray(obs_group["extra"]["phase_id"][()], dtype=np.int8).reshape(-1)
            if phase.shape[0] == steps + 1:
                phase = phase[:-1]
            if phase.shape[0] < steps:
                phase = np.concatenate([phase, np.repeat(phase[-1:], steps - phase.shape[0])])
            if phase.shape[0] > steps:
                phase = phase[:steps]
            return phase.astype(np.int8)
        if self.require_phase_id:
            raise KeyError(
                "phase_id is required for this dataset run but was not found at obs/extra/phase_id"
            )
        force = self._read_force(obs_group, np.arange(0, steps, dtype=np.int64))
        return compute_phase_id_from_force_np(
            force,
            contact_threshold=self.phase_contact_threshold,
            pre_contact_window=self.phase_pre_contact_window,
        )

    def force_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return dataset-level 6D wrench mean/std for force-token normalization."""
        if self.trajectories is not None:
            forces = [traj["force"].detach().float().cpu() for traj in self.trajectories if "force" in traj]
            if not forces:
                raise RuntimeError("force_stats() requires cached force tensors; force was not loaded")
            if self.force_input_transform == "fz_norm":
                transformed = []
                for force in forces:
                    histories = build_force_history_np(
                        force.numpy(), np.arange(force.shape[0]), self.force_window
                    )
                    transformed.append(
                        transform_force_history_torch(
                            torch.from_numpy(histories), self.force_input_transform
                        ).reshape(-1, 6)
                    )
                all_force = torch.cat(transformed, dim=0)
            else:
                all_force = transform_force_history_torch(
                    torch.cat(forces, dim=0), self.force_input_transform
                )
            return all_force.mean(dim=0), all_force.std(dim=0).clamp_min(1e-6)

        chunks = []
        with h5py.File(self.data_path, "r") as h5file:
            for traj_idx, key in enumerate(self.traj_keys):
                force = self._read_force(
                    h5file[key]["obs"],
                    np.arange(0, self.obs_lengths[traj_idx], dtype=np.int64),
                )
                force_tensor = torch.from_numpy(force).float()
                if self.force_input_transform == "fz_norm":
                    histories = build_force_history_np(
                        force, np.arange(force.shape[0]), self.force_window
                    )
                    force_tensor = transform_force_history_torch(
                        torch.from_numpy(histories), self.force_input_transform
                    ).reshape(-1, 6)
                else:
                    force_tensor = transform_force_history_torch(
                        force_tensor, self.force_input_transform
                    )
                chunks.append(force_tensor)
        if not chunks:
            raise RuntimeError("force_stats() found no trajectories")
        all_force = torch.cat(chunks, dim=0)
        return all_force.mean(dim=0), all_force.std(dim=0).clamp_min(1e-6)

    @staticmethod
    def _take(values: torch.Tensor, indices: np.ndarray) -> torch.Tensor:
        index_tensor = torch.as_tensor(indices, device=values.device, dtype=torch.long)
        return values.index_select(0, index_tensor)

    def _pad_actions_cached(
        self,
        actions_src: torch.Tensor,
        action_len: int,
        act_start: int,
        act_end: int,
    ) -> torch.Tensor:
        real_start = max(0, act_start)
        real_end = min(action_len, act_end)
        action_parts = []
        if act_start < 0:
            action_parts.append(actions_src[0:1].repeat(-act_start, 1))
        if real_start < real_end:
            action_parts.append(actions_src[real_start:real_end])
        if act_end > action_len:
            if self.pad_absolute_action_with_last:
                pad_action = actions_src[action_len - 1]
            else:
                pad_action = torch.cat(
                    [
                        torch.zeros_like(actions_src[0, :-1]),
                        actions_src[action_len - 1, -1:],
                    ],
                    dim=0,
                )
            action_parts.append(pad_action[None].repeat(act_end - action_len, 1))
        return torch.cat(action_parts, dim=0)

    @staticmethod
    def _pad_action_loss_mask_cached(
        mask_src: torch.Tensor,
        action_len: int,
        act_start: int,
        act_end: int,
    ) -> torch.Tensor:
        """Align a per-action mask with a padded prediction horizon.

        Synthetic sequence-boundary padding stays valid to preserve the
        baseline dataset behavior. Only real H5 actions explicitly marked
        false are excluded from the diffusion action loss.
        """
        mask = torch.ones(
            (act_end - act_start,),
            dtype=torch.bool,
            device=mask_src.device,
        )
        real_start = max(0, act_start)
        real_end = min(action_len, act_end)
        if real_start < real_end:
            output_start = real_start - act_start
            mask[output_start : output_start + (real_end - real_start)] = mask_src[
                real_start:real_end
            ].bool()
        return mask

    @staticmethod
    def _pad_action_loss_mask_np(
        mask_src: np.ndarray,
        action_len: int,
        act_start: int,
        act_end: int,
    ) -> np.ndarray:
        mask = np.ones((act_end - act_start,), dtype=bool)
        real_start = max(0, act_start)
        real_end = min(action_len, act_end)
        if real_start < real_end:
            output_start = real_start - act_start
            mask[output_start : output_start + (real_end - real_start)] = mask_src[
                real_start:real_end
            ]
        return mask

    @staticmethod
    def _pad_action_loss_weight_cached(
        weight_src: torch.Tensor,
        action_len: int,
        act_start: int,
        act_end: int,
    ) -> torch.Tensor:
        weight = torch.ones(
            (act_end - act_start,), dtype=torch.float32, device=weight_src.device
        )
        real_start = max(0, act_start)
        real_end = min(action_len, act_end)
        if real_start < real_end:
            output_start = real_start - act_start
            weight[output_start : output_start + (real_end - real_start)] = weight_src[
                real_start:real_end
            ].float()
        return weight

    @staticmethod
    def _pad_action_loss_weight_np(
        weight_src: np.ndarray,
        action_len: int,
        act_start: int,
        act_end: int,
    ) -> np.ndarray:
        weight = np.ones((act_end - act_start,), dtype=np.float32)
        real_start = max(0, act_start)
        real_end = min(action_len, act_end)
        if real_start < real_end:
            output_start = real_start - act_start
            weight[output_start : output_start + (real_end - real_start)] = weight_src[
                real_start:real_end
            ]
        return weight

    def _force_history_cached(
        self,
        force: torch.Tensor,
        obs_indices: np.ndarray,
    ) -> torch.Tensor:
        idx = torch.as_tensor(obs_indices, device=force.device, dtype=torch.long)
        offsets = torch.arange(
            -(self.force_window - 1),
            1,
            device=force.device,
            dtype=torch.long,
        )
        hist_idx = torch.clamp(idx[:, None] + offsets[None, :], 0, force.shape[0] - 1)
        return force[hist_idx]

    def _getitem_cached(self, index: int) -> Dict[str, Any]:
        assert self.trajectories is not None
        traj_idx, start = self.slices[index]
        traj = self.trajectories[traj_idx]
        action_len = self.action_lengths[traj_idx]
        obs_len = self.obs_lengths[traj_idx]

        obs_indices = np.clip(
            np.arange(start, start + self.obs_horizon, dtype=np.int64),
            0,
            obs_len - 1,
        )
        observations: Dict[str, torch.Tensor] = {
            "state": self._take(traj["state"], obs_indices),
            "rgb": self._take(traj["rgb"], obs_indices),
        }
        if self.include_current_force:
            observations["force"] = self._take(traj["force"], obs_indices)
        if self.include_force_history:
            observations["force_history"] = self._force_history_cached(
                traj["force"], obs_indices
            )

        act_start = start + self.obs_horizon - 1
        act_end = act_start + self.pred_horizon
        actions = self._pad_actions_cached(traj["actions"], action_len, act_start, act_end)
        action_loss_mask = self._pad_action_loss_mask_cached(
            traj["action_loss_mask"], action_len, act_start, act_end
        )
        action_loss_weight = self._pad_action_loss_weight_cached(
            traj["recovery_sample_weight"], action_len, act_start, act_end
        ) * self.slice_action_loss_weights[index]
        if actions.shape[0] != self.pred_horizon:
            raise AssertionError(f"actions shape {actions.shape} does not match pred_horizon={self.pred_horizon}")
        if action_loss_mask.shape[0] != self.pred_horizon:
            raise AssertionError(
                "action_loss_mask shape "
                f"{action_loss_mask.shape} does not match pred_horizon={self.pred_horizon}"
            )

        sample: Dict[str, Any] = {
            "observations": observations,
            "actions": actions,
            "action_loss_mask": action_loss_mask,
            "action_loss_weight": action_loss_weight,
        }
        if self.include_phase_labels:
            phase_idx = int(np.clip(start + self.obs_horizon - 1, 0, traj["phase_id"].shape[0] - 1))
            sample["phase_id"] = traj["phase_id"][phase_idx].long()
        return sample

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if self.trajectories is not None:
            return self._getitem_cached(index)

        traj_idx, start = self.slices[index]
        traj = self._file()[self.traj_keys[traj_idx]]
        action_len = self.action_lengths[traj_idx]
        obs_len = self.obs_lengths[traj_idx]

        obs_indices = np.clip(
            np.arange(start, start + self.obs_horizon, dtype=np.int64),
            0,
            obs_len - 1,
        )
        raw_obs = self._read_obs(
            traj["obs"],
            obs_indices,
            include_force=self.include_current_force,
        )
        state = build_state_from_agent_np(
            raw_obs["agent"], state_keys=self.agent_state_keys
        )
        rgb = build_rgb_obs_np(raw_obs)

        observations = {
            "state": torch.from_numpy(state),
            "rgb": torch.from_numpy(rgb),
        }
        if self.include_current_force:
            observations["force"] = torch.from_numpy(
                extract_force6_np(raw_obs, steps=self.obs_horizon)
            )

        full_force = None
        if self.include_force_history:
            full_force = self._read_force(traj["obs"], np.arange(0, obs_len, dtype=np.int64))
        if self.include_force_history:
            assert full_force is not None
            observations["force_history"] = torch.from_numpy(
                build_force_history_np(full_force, obs_indices, self.force_window)
            )

        act_start = start + self.obs_horizon - 1
        act_end = act_start + self.pred_horizon
        real_start = max(0, act_start)
        real_end = min(action_len, act_end)
        action_parts = []
        if act_start < 0:
            first_action = traj["actions"][0][()].astype(np.float32)
            action_parts.append(np.repeat(first_action[None], -act_start, axis=0))
        if real_start < real_end:
            action_parts.append(traj["actions"][real_start:real_end].astype(np.float32))
        if act_end > action_len:
            last_action = traj["actions"][action_len - 1][()].astype(np.float32)
            if self.pad_absolute_action_with_last:
                pad_action = last_action
            else:
                last_gripper = last_action[-1]
                assert self.pad_action_arm is not None
                pad_action = np.concatenate(
                    [self.pad_action_arm, np.array([last_gripper], dtype=np.float32)]
                )
            action_parts.append(np.repeat(pad_action[None], act_end - action_len, axis=0))
        actions = np.concatenate(action_parts, axis=0).astype(np.float32)
        action_loss_mask = self._pad_action_loss_mask_np(
            self.action_loss_masks[traj_idx], action_len, act_start, act_end
        )
        action_loss_weight = self._pad_action_loss_weight_np(
            self.recovery_sample_weights[traj_idx], action_len, act_start, act_end
        ) * self.slice_action_loss_weights[index]

        if actions.shape[0] != self.pred_horizon:
            raise AssertionError(f"actions shape {actions.shape} does not match pred_horizon={self.pred_horizon}")
        if action_loss_mask.shape[0] != self.pred_horizon:
            raise AssertionError(
                "action_loss_mask shape "
                f"{action_loss_mask.shape} does not match pred_horizon={self.pred_horizon}"
            )

        sample: Dict[str, Any] = {
            "observations": observations,
            "actions": torch.from_numpy(actions),
            "action_loss_mask": torch.from_numpy(action_loss_mask),
            "action_loss_weight": torch.from_numpy(action_loss_weight),
        }
        if self.include_phase_labels:
            phase = self._read_or_build_phase_np(traj["obs"], obs_len)
            phase_idx = int(np.clip(start + self.obs_horizon - 1, 0, phase.shape[0] - 1))
            sample["phase_id"] = torch.tensor(int(phase[phase_idx]), dtype=torch.long)
        return sample

    def __len__(self) -> int:
        return len(self.slices)
