from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_DC_DIR = _Path(__file__).resolve().parent
_REPO_ROOT = _DC_DIR.parents[1]
_UTILS_DIR = _DC_DIR / "utils"
for _p in (_REPO_ROOT, _REPO_ROOT / "ManiSkill", _UTILS_DIR):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))


import os
import json
import argparse
import h5py
import numpy as np
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from PIL import Image
from concurrent.futures import ThreadPoolExecutor


MAX_IO_WORKERS = min(32, max(4, (os.cpu_count() or 8) * 2))
H5_COMPRESSION = "lzf"


def _find_repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "ManiSkill").is_dir() and (parent / "task_force").is_dir():
            return parent
    raise FileNotFoundError("Unable to locate repository root from script path")


REPO_ROOT = _find_repo_root()
DEFAULT_DATASET_ROOT = REPO_ROOT / "task_force" / "datasets"
DEFAULT_OUTPUT_DIR = DEFAULT_DATASET_ROOT / "h5"
FALLBACK_CONTROL_MODE = "pd_ee_delta_pose"
DEFAULT_PHASE_LABELS = {
    "0": "free_space",
    "1": "pre_contact",
    "2": "contact",
}
AGENT_STATE_MODES = {
    "tcp_gripper": ("tcp_pose", "gripper_state"),
    "qpos_qvel": ("qpos", "qvel"),
    "qpos_qvel_tcp_gripper": ("qpos", "qvel", "tcp_pose", "gripper_state"),
}
AGENT_STATE_DIMS = {
    "tcp_gripper": 8,
    "qpos_qvel": 18,
    "qpos_qvel_tcp_gripper": 26,
}
EXPERT_TRAINING_ANNOTATIONS = {
    "action_loss_mask": np.bool_,
    "recovery_sample_weight": np.float32,
    "scenario_id": np.int8,
    "disturbance_active": np.bool_,
    "recovery_active": np.bool_,
    "stage_id": np.int8,
}


def _stack_files(file_paths, loader):
    if not file_paths:
        return None

    with ThreadPoolExecutor(max_workers=min(MAX_IO_WORKERS, len(file_paths))) as executor:
        frames = list(executor.map(loader, file_paths))
    return np.stack(frames, axis=0)


def _create_dataset(group, name, data, dtype):
    return group.create_dataset(name, data=data, dtype=dtype, compression=H5_COMPRESSION)


def load_rgb_frames(camera_dir):
    png_files = sorted(camera_dir.glob("*.png"))

    def _load_png(png_file):
        with Image.open(png_file) as img:
            return np.asarray(img, dtype=np.uint8)

    return _stack_files(png_files, _load_png)


def extract_agent_state(proprio_data, agent_state_mode="tcp_gripper"):
    if agent_state_mode not in AGENT_STATE_MODES:
        raise ValueError(f"Unsupported agent_state_mode: {agent_state_mode}")
    required_keys = AGENT_STATE_MODES[agent_state_mode]
    if isinstance(proprio_data, dict):
        missing = [key for key in required_keys if key not in proprio_data]
        if missing:
            raise ValueError(
                f"Proprioceptive dictionary missing {missing}, required for {agent_state_mode} state"
            )
        agent_dict = {}
        for key in required_keys:
            value = proprio_data[key].astype(np.float32)
            if key == "gripper_state" and value.ndim == 1:
                value = value[:, None]
            agent_dict[key] = value
        return agent_dict

    if proprio_data.shape[1] < 18:
        raise ValueError(f"states.npy dimension too small ({proprio_data.shape[1]}), expected at least 18 dimensions")
    if agent_state_mode == "qpos_qvel":
        return {
            "qpos": proprio_data[:, :9].astype(np.float32),
            "qvel": proprio_data[:, 9:18].astype(np.float32),
        }
    if proprio_data.shape[1] < 25:
        raise ValueError(
            f"states.npy dimension too small ({proprio_data.shape[1]}), cannot extract tcp_pose"
        )
    tcp_gripper = {
        "tcp_pose": proprio_data[:, 18:25].astype(np.float32),
        "gripper_state": np.zeros((proprio_data.shape[0], 1), dtype=np.float32),
    }
    if proprio_data.shape[1] >= 26:
        tcp_gripper["gripper_state"] = proprio_data[:, 25:26].astype(np.float32)
    if agent_state_mode == "tcp_gripper":
        return tcp_gripper
    if proprio_data.shape[1] < 26:
        raise ValueError(
            f"states.npy dimension too small ({proprio_data.shape[1]}), "
            "cannot build 26-D proprioceptive state"
        )
    return {
        "qpos": proprio_data[:, :9].astype(np.float32),
        "qvel": proprio_data[:, 9:18].astype(np.float32),
        **tcp_gripper,
    }


def read_proprio_data(episode_dir):
    observations_dir = episode_dir / "observations"
    candidate_dirs = [
        observations_dir / "proprio",
        observations_dir / "states",
    ]

    for proprio_dir in candidate_dirs:
        if not proprio_dir.exists():
            continue

        qpos_path = proprio_dir / "qpos.npy"
        qvel_path = proprio_dir / "qvel.npy"
        tcp_pose_path = proprio_dir / "tcp_pose.npy"
        gripper_state_path = proprio_dir / "gripper_state.npy"

        if qpos_path.exists() and qvel_path.exists():
            proprio = {
                "qpos": np.load(qpos_path),
                "qvel": np.load(qvel_path),
            }
            if tcp_pose_path.exists():
                proprio["tcp_pose"] = np.load(tcp_pose_path)
            if gripper_state_path.exists():
                proprio["gripper_state"] = np.load(gripper_state_path)
            return proprio

        states_path = proprio_dir / "states.npy"
        if states_path.exists():
            return np.load(states_path)

    return None


def read_camera_data(episode_dir):
    camera_dict = {}
    observations_dir = episode_dir / "observations"

    if not observations_dir.exists():
        return camera_dict

    rgb_dir = observations_dir / "rgb"

    if not rgb_dir.exists():
        return camera_dict

    for camera_dir in rgb_dir.iterdir():
        if not camera_dir.is_dir():
            continue

        camera_name = camera_dir.name

        rgb_frames = load_rgb_frames(camera_dir)

        if rgb_frames is not None:
            camera_dict[camera_name] = {
                "rgb": rgb_frames.astype(np.uint8),
            }

    return camera_dict


def read_force_data(episode_dir):
    force_dir = episode_dir / "observations" / "force_torque"
    if not force_dir.exists():
        return {}

    ee_force_path = force_dir / "ee_force.npy"
    force_dict = {}

    if ee_force_path.exists():
        ee_force = np.load(ee_force_path).astype(np.float32)
        if ee_force.ndim == 1:
            ee_force = ee_force[None, :]
        if ee_force.shape[-1] >= 6:
            force_dict["force_sensor_force"] = ee_force[..., :3]
            force_dict["force_sensor_moment"] = ee_force[..., 3:6]

    return force_dict


def read_phase_data(episode_dir):
    for candidate in (
        episode_dir / "phase.npy",
        episode_dir / "observations" / "phase.npy",
    ):
        if candidate.exists():
            phase = np.load(candidate).astype(np.int8)
            return phase.reshape(-1)
    return None


def read_expert_training_annotations(episode_dir):
    expert_dir = episode_dir / "observations" / "expert"
    annotations = {}
    for name, dtype in EXPERT_TRAINING_ANNOTATIONS.items():
        path = expert_dir / f"{name}.npy"
        if path.is_file():
            annotations[name] = np.asarray(np.load(path), dtype=dtype).reshape(-1)
    return annotations


def count_phase_values(phase):
    if phase is None:
        return {}
    values, counts = np.unique(phase.astype(np.int64), return_counts=True)
    return {str(int(value)): int(count) for value, count in zip(values, counts)}


def read_dataset_summary(dataset_dir):
    summary_path = dataset_dir / "dataset_summary.json"
    if not summary_path.exists():
        return {}

    with open(summary_path, "r") as f:
        return json.load(f)


def build_output_paths(dataset_dir, output_dir, output_h5=None, output_json=None):
    if output_h5 or output_json:
        h5_path = Path(output_h5) if output_h5 else Path(output_json).with_suffix(".h5")
        json_path = Path(output_json) if output_json else Path(output_h5).with_suffix(".json")
        return h5_path, json_path

    task_name = dataset_dir.name
    output_path = Path(output_dir) / task_name
    return (
        output_path / "trajectory_rgb.h5",
        output_path / "trajectory_rgb.json",
    )


def convert_dataset_to_h5_rgb(
    input_dir,
    output_h5,
    output_json,
    env_id="OccludedGrasping",
    control_mode="pd_joint_delta_pos",
    phase_labels=None,
    phase_timing=None,
    agent_state_mode="tcp_gripper",
    force_torque_source=None,
    force_torque_metadata=None,
    source_dataset_metadata=None,
    include_failures=False,
):
    input_path = Path(input_dir)
    episodes_dir = input_path / "episodes"

    if not episodes_dir.exists():
        print(f"Error: episodes directory not found: {episodes_dir}")
        return False

    episode_dirs = sorted(
        [d for d in episodes_dir.iterdir() if d.is_dir() and d.name.startswith("episode_") and not d.name.endswith(".tmp")]
    )

    if len(episode_dirs) == 0:
        print(f"Error: no episode directories found")
        return False

    print(f"Found {len(episode_dirs)} episodes")

    with h5py.File(output_h5, 'w') as h5file:
        episodes_list = []
        skipped_episodes = 0
        annotation_trajectory_counts = {
            name: 0 for name in EXPERT_TRAINING_ANNOTATIONS
        }
        masked_action_steps = 0
        recovery_weighted_steps = 0

        for episode_dir in tqdm(episode_dirs, desc="Converting episodes to RGB H5"):
            meta_path = episode_dir / "meta.json"
            if not meta_path.exists():
                continue

            with open(meta_path, 'r') as f:
                meta = json.load(f)

            original_episode_id = meta.get("episode_id", episode_dir.name)
            episode_success = meta.get("success", False)

            if not episode_success and not include_failures:
                skipped_episodes += 1
                continue

            proprio_data = read_proprio_data(episode_dir)
            if proprio_data is None:
                skipped_episodes += 1
                continue

            actions_path = episode_dir / "actions" / "actions.npy"
            if not actions_path.exists():
                skipped_episodes += 1
                continue

            actions = np.load(actions_path)

            camera_data = read_camera_data(episode_dir)
            force_data = read_force_data(episode_dir)
            phase_data = read_phase_data(episode_dir)
            expert_annotations = read_expert_training_annotations(episode_dir)
            for name, value in expert_annotations.items():
                if len(value) != len(actions):
                    raise ValueError(
                        f"{episode_dir}: expert annotation {name} has "
                        f"{len(value)} steps, actions has {len(actions)}"
                    )

            if len(camera_data) == 0:
                skipped_episodes += 1
                continue

            if isinstance(proprio_data, dict):
                T = len(proprio_data["qpos"])
                for value in proprio_data.values():
                    if len(value) != T:
                        T = min(T, len(value))
            else:
                T = len(proprio_data)

            for camera_name, cam_dict in camera_data.items():
                if len(cam_dict["rgb"]) != T:
                    T = min(T, len(cam_dict["rgb"]))
            for value in force_data.values():
                if len(value) != T:
                    T = min(T, len(value))
            if phase_data is not None and len(phase_data) != T:
                T = min(T, len(phase_data))
            for value in expert_annotations.values():
                if len(value) != T:
                    T = min(T, len(value))

            if len(actions) != T:
                T = min(T, len(actions))

            if T <= 0:
                skipped_episodes += 1
                continue

            if isinstance(proprio_data, dict):
                for key in list(proprio_data.keys()):
                    proprio_data[key] = proprio_data[key][:T]
            else:
                proprio_data = proprio_data[:T]
            actions = actions[:T]

            for camera_name in camera_data.keys():
                camera_data[camera_name]["rgb"] = camera_data[camera_name]["rgb"][:T]
            for key in list(force_data.keys()):
                force_data[key] = force_data[key][:T]
            if phase_data is not None:
                phase_data = phase_data[:T]
            for key in list(expert_annotations.keys()):
                expert_annotations[key] = expert_annotations[key][:T]

            contiguous_episode_id = len(episodes_list)
            traj_group = h5file.create_group(f"traj_{contiguous_episode_id}")
            obs_group = traj_group.create_group("obs")

            agent_dict = extract_agent_state(proprio_data, agent_state_mode)
            agent_group = obs_group.create_group("agent")
            for key, value in agent_dict.items():
                _create_dataset(agent_group, key, value, np.float32)

            extra_group = obs_group.create_group("extra")
            for key, value in force_data.items():
                _create_dataset(extra_group, key, value, np.float32)
            if phase_data is not None:
                _create_dataset(extra_group, "phase_id", phase_data, np.int8)

            sensor_data_group = obs_group.create_group("sensor_data")
            for camera_name, cam_dict in camera_data.items():
                camera_group = sensor_data_group.create_group(camera_name)
                _create_dataset(camera_group, "rgb", cam_dict["rgb"], np.uint8)

            _create_dataset(traj_group, "actions", actions, np.float32)
            for name, value in expert_annotations.items():
                _create_dataset(
                    traj_group,
                    name,
                    value,
                    EXPERT_TRAINING_ANNOTATIONS[name],
                )
                annotation_trajectory_counts[name] += 1
            if "action_loss_mask" in expert_annotations:
                masked_action_steps += int(
                    np.count_nonzero(~expert_annotations["action_loss_mask"])
                )
            if "recovery_sample_weight" in expert_annotations:
                recovery_weighted_steps += int(
                    np.count_nonzero(
                        expert_annotations["recovery_sample_weight"] > 1.0
                    )
                )

            episodes_list.append({
                "episode_id": contiguous_episode_id,
                "original_episode_id": original_episode_id,
                "success": bool(episode_success),
                "num_steps": T,
                "num_cameras": len(camera_data),
                "camera_names": list(camera_data.keys()),
                "has_phase_id": phase_data is not None,
                "phase_counts": count_phase_values(phase_data),
            })

        print(f"Converted {len(episodes_list)} episodes, skipped failed episodes: {skipped_episodes}")

    metadata = {
        "generated_by": "convert_to_h5.py",
        "timestamp": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "num_episodes": len(episodes_list),
        "format_version": "1.0",
        "has_phase_id": any(ep.get("has_phase_id", False) for ep in episodes_list),
        "phase_timing": phase_timing,
        "phase_labels": phase_labels or DEFAULT_PHASE_LABELS,
        "agent_state_mode": agent_state_mode,
        "agent_state_keys": list(AGENT_STATE_MODES[agent_state_mode]),
        "agent_state_dim": AGENT_STATE_DIMS[agent_state_mode],
        "include_failures": bool(include_failures),
        "expert_training_annotations": {
            "trajectory_counts": annotation_trajectory_counts,
            "masked_action_steps": masked_action_steps,
            "recovery_weighted_steps": recovery_weighted_steps,
            "action_loss_mask_semantics": (
                "false actions are excluded from diffusion action loss"
            ),
        },
    }
    if source_dataset_metadata:
        collection_parameters = source_dataset_metadata.get(
            "collection_parameters", {}
        )
        collection_parameters = collection_parameters.get(
            "shared", collection_parameters
        )
        metadata["camera_preset"] = collection_parameters.get("camera_preset")
        metadata["camera_config"] = collection_parameters.get("camera_config")
        metadata["collection_profile"] = collection_parameters.get(
            "collection_profile"
        )
        metadata["collector_version"] = source_dataset_metadata.get(
            "collector_version"
        )
        if source_dataset_metadata.get("action_semantics") is not None:
            metadata["action_semantics"] = source_dataset_metadata["action_semantics"]
    if force_torque_source is not None:
        metadata["force_torque_source"] = force_torque_source
    if force_torque_metadata:
        for key, value in force_torque_metadata.items():
            if value is not None:
                metadata[key] = value
    if "force_torque_timing" not in metadata and metadata.get("force_torque_source") is not None:
        metadata["force_torque_timing"] = "pre_action"

    json_data = {
        "env_info": {
            "env_id": env_id,
            "env_kwargs": {
                "control_mode": control_mode,
                "obs_mode": "rgb",
            }
        },
        "episodes": episodes_list,
        "metadata": metadata,
    }

    with open(output_json, 'w') as f:
        json.dump(json_data, f, indent=2)

    print(f"\nConversion complete:")
    print(f"  H5 file: {output_h5}")
    print(f"  JSON file: {output_json}")
    print(f"  Total episodes: {len(episodes_list)}")

    total_steps = sum(ep.get("num_steps", 0) for ep in episodes_list)
    print(f"  Total steps: {total_steps}")
    if episodes_list:
        print(f"  Mean steps: {total_steps / len(episodes_list):.2f}")
        avg_cameras = np.mean([ep.get("num_cameras", 0) for ep in episodes_list])
        print(f"  Mean cameras: {avg_cameras:.2f}")
        camera_names = set()
        for ep in episodes_list:
            camera_names.update(ep.get("camera_names", []))
        print(f"  Camera names: {sorted(camera_names)}")

    return True


def verify_h5_file_rgb(h5_path, json_path, sample_episodes=2):
    print(f"\nValidating H5 schema...")

    with h5py.File(h5_path, 'r') as h5file:
        print(f"  Trajectories in H5: {len(h5file.keys())}")

        traj_keys = list(h5file.keys())[:sample_episodes]
        for key in traj_keys:
            traj = h5file[key]
            print(f"\n  Trajectory: {key}")

            if "obs" in traj:
                obs = traj["obs"]
                print(f"    obs subgroups: {list(obs.keys())}")

                if "agent" in obs:
                    agent = obs["agent"]
                    print(f"      agent keys: {list(agent.keys())}")
                    for k in agent.keys():
                        print(f"        {k}: {agent[k].shape} (dtype: {agent[k].dtype})")

                if "extra" in obs:
                    extra = obs["extra"]
                    if len(extra.keys()) > 0:
                        print(f"      extra keys: {list(extra.keys())}")
                        for k in extra.keys():
                            print(f"        {k}: {extra[k].shape} (dtype: {extra[k].dtype})")
                    else:
                        print(f"      extra: (empty)")

                if "sensor_data" in obs:
                    sensor_data = obs["sensor_data"]
                    print(f"      sensor_data cameras: {list(sensor_data.keys())}")
                    for camera_name in list(sensor_data.keys())[:1]:
                        camera = sensor_data[camera_name]
                        print(f"        {camera_name}:")
                        for k in camera.keys():
                            print(f"          {k}: {camera[k].shape} (dtype: {camera[k].dtype})")

            if "actions" in traj:
                actions = traj["actions"]
                print(f"    actions: {actions.shape} (dtype: {actions.dtype})")

    with open(json_path, 'r') as f:
        json_data = json.load(f)
        print(f"\n  JSON metadata:")
        print(f"    env_id: {json_data['env_info']['env_id']}")
        print(f"    obs_mode: {json_data['env_info']['env_kwargs'].get('obs_mode', 'unknown')}")
        print(f"    control_mode: {json_data['env_info']['env_kwargs']['control_mode']}")
        print(f"  JSON episodes: {len(json_data['episodes'])}")

        if json_data['episodes']:
            first_ep = json_data['episodes'][0]
            print(f"\n  Sample episode info:")
            print(f"    episode_id: {first_ep['episode_id']}")
            print(f"    num_steps: {first_ep['num_steps']}")
            print(f"    num_cameras: {first_ep.get('num_cameras', 'unknown')}")
            print(f"    camera_names: {first_ep.get('camera_names', [])}")
            print(f"    has_phase_id: {first_ep.get('has_phase_id', False)}")
            print(f"    phase_counts: {first_ep.get('phase_counts', {})}")


def _natural_shard_key(p: Path):
    import re
    nums = re.findall(r"\d+", p.stem)
    return (int(nums[-1]) if nums else 0, p.name)

def merge_h5_shards(
    input_dir: Path,
    output_h5: Path,
    output_json: Path | None = None,
    *,
    env_id: str | None = None,
    control_mode: str = "pd_ee_delta_pose",
    overwrite: bool = False,
) -> bool:
    input_dir = Path(input_dir)
    output_h5 = Path(output_h5)
    output_json = Path(output_json) if output_json is not None else output_h5.with_suffix(".json")
    shards = [p for p in sorted(input_dir.glob("episode_*.h5"), key=_natural_shard_key) if not p.name.endswith((".tmp.h5", ".h5.tmp"))]
    if not shards:
        raise FileNotFoundError(f"No episode_*.h5 shards found in {input_dir}")
    if (output_h5.exists() or output_json.exists()) and not overwrite:
        raise FileExistsError(f"Output already exists ({output_h5}); pass overwrite=True to replace")
    summary = read_dataset_summary(input_dir)
    resolved_env_id = env_id or summary.get("env_id")
    resolved_task_key = None
    try:
        from task_force.registry import resolve_task
        for candidate in (resolved_env_id, input_dir.name, output_h5.parent.name):
            if candidate:
                try:
                    spec = resolve_task(candidate)
                    resolved_env_id = spec["env_id"]
                    resolved_task_key = spec["task_key"]
                    break
                except Exception:
                    pass
    except Exception:
        pass
    if not resolved_env_id:
        first_sidecar = shards[0].with_suffix(".json")
        if first_sidecar.is_file():
            resolved_env_id = json.loads(first_sidecar.read_text(encoding="utf-8")).get("env_info", {}).get("env_id")
    if not resolved_env_id:
        with h5py.File(shards[0], "r") as src:
            first_traj = next((k for k in src.keys() if k.startswith("traj_")), None)
            if first_traj is not None:
                for attr_key in ("episode_metadata", "metadata_json"):
                    if attr_key in src[first_traj].attrs:
                        raw_attr = src[first_traj].attrs[attr_key]
                        if isinstance(raw_attr, bytes):
                            raw_attr = raw_attr.decode("utf-8")
                        try:
                            ep_meta = json.loads(raw_attr)
                            resolved_env_id = ep_meta.get("env_id") or ep_meta.get("task")
                        except Exception:
                            pass
                        if resolved_env_id:
                            break
    if resolved_env_id and not resolved_task_key:
        try:
            from task_force.registry import resolve_task
            spec = resolve_task(resolved_env_id)
            resolved_env_id = spec["env_id"]
            resolved_task_key = spec["task_key"]
        except Exception:
            pass
    if not resolved_env_id:
        raise ValueError(
            f"Unable to determine env_id for shards in {input_dir}; pass --env_id explicitly"
        )
    output_h5.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_h5 = output_h5.with_suffix(output_h5.suffix + f".tmp-{os.getpid()}")
    tmp_json = output_json.with_suffix(output_json.suffix + f".tmp-{os.getpid()}")
    episodes_meta = []
    out_idx = 0
    with h5py.File(tmp_h5, "w") as dst:
        for shard_path in shards:
            with h5py.File(shard_path, "r") as src:
                traj_names = sorted([k for k in src.keys() if k.startswith("traj_")], key=lambda s: int(s.split("_")[1]))
                if not traj_names:
                    raise ValueError(f"Shard {shard_path} contains no traj_* groups")
                for tname in traj_names:
                    grp = src[tname]
                    dst_name = f"traj_{out_idx}"
                    src.copy(grp, dst, name=dst_name)
                    act_len = int(grp["actions"].shape[0])
                    ep_meta = {}
                    for attr_key in ("episode_metadata", "metadata_json"):
                        if attr_key in grp.attrs:
                            raw_attr = grp.attrs[attr_key]
                            if isinstance(raw_attr, bytes):
                                raw_attr = raw_attr.decode("utf-8")
                            try:
                                ep_meta = json.loads(raw_attr)
                            except Exception:
                                ep_meta = {}
                            break
                    ep_seed = ep_meta.get("seed", ep_meta.get("episode_seed", out_idx))
                    has_phase = "obs/extra/phase_id" in grp
                    phase_counts = {}
                    if has_phase:
                        pids = np.asarray(grp["obs/extra/phase_id"][()])[:act_len].reshape(-1)
                        for pv in (0, 1, 2):
                            phase_counts[str(pv)] = int((pids == pv).sum())
                    episodes_meta.append({
                        "episode_id": out_idx,
                        "episode_seed": int(ep_seed) if isinstance(ep_seed, (int, np.integer)) else out_idx,
                        "control_mode": control_mode,
                        "elapsed_steps": act_len,
                        "num_steps": act_len,
                        "success": True,
                        "num_cameras": 1,
                        "camera_names": ["base_camera"],
                        "has_phase_id": has_phase,
                        "phase_counts": phase_counts,
                        "source_shard": shard_path.name,
                    })
                    out_idx += 1
        dst.flush()
    with open(tmp_h5, "rb") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp_h5, output_h5)
    doc = {
        "env_info": {
            "env_id": resolved_env_id,
            "env_kwargs": {
                "control_mode": control_mode,
                "obs_mode": "rgb",
                "sim_backend": "physx_cuda",
            },
        },
        "episodes": episodes_meta,
        "metadata": {
            "task_key": resolved_task_key or input_dir.name,
            "env_id": resolved_env_id,
            "num_episodes": out_idx,
            "agent_state_mode": "qpos_qvel",
            "agent_state_dim": 18,
            "force_torque_source": summary.get("force_torque_source", "incoming_joint"),
            "force_torque_timing": summary.get("force_torque_timing", "pre_action_causal"),
            "force_torque_aggregation": summary.get(
                "force_torque_aggregation",
                "previous_control_interval_physx_substep_mean",
            ),
            "force_torque_first_frame": summary.get("force_torque_first_frame", "zero"),
            "force_substep_mean": True,
            "policy_force_baseline_compensated": False,
            "phase_labels": DEFAULT_PHASE_LABELS,
            **(
                {"action_semantics": summary["action_semantics"]}
                if summary.get("action_semantics") is not None
                else {}
            ),
        },
    }
    tmp_json.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_json, output_json)
    print(f"Merged {len(shards)} H5 shards ({out_idx} trajectories) -> {output_h5}")
    return True

def main():
    parser = argparse.ArgumentParser(description='Convert raw task episode shards into RGB policy training H5 format.')
    parser.add_argument('--input_dir', type=str, required=True,
                       help='Input task directory containing episodes/')
    parser.add_argument('--output_dir', type=str, default=str(DEFAULT_OUTPUT_DIR),
                       help='Output root directory for {task_name}/trajectory_rgb.{h5,json}')
    parser.add_argument('--output_h5', type=str, default=None,
                       help='Output H5 file path')
    parser.add_argument('--output_json', type=str, default=None,
                       help='Output JSON metadata file path')
    parser.add_argument('--env_id', type=str, default=None,
                       help='Gym env_id (defaults to dataset_summary.json)')
    parser.add_argument('--control_mode', type=str, default=None,
                       help='Control mode (defaults to dataset_summary.json)')
    parser.add_argument('--overwrite', action='store_true',
                       help='Overwrite existing H5/JSON output files')
    parser.add_argument('--verify', action='store_true',
                       help='Validate H5 schema after conversion')
    parser.add_argument(
        '--include-failures',
        action='store_true',
        help='Include unsuccessful trajectories (default converts successful trajectories only)',
    )
    parser.add_argument(
        '--agent_state_mode',
        choices=tuple(AGENT_STATE_MODES),
        default='qpos_qvel',
        help=(
            'Proprioceptive state mode (qpos_qvel=18D, tcp_gripper=8D, '
            'qpos_qvel_tcp_gripper=26D)'
        ),
    )

    args = parser.parse_args()

    print("=" * 80)
    print("Convert ForceLab raw episodes to RGB H5")
    print("=" * 80)
    print(f"Input dir: {args.input_dir}")
    print(f"Output dir: {args.output_dir}")
    if args.output_h5:
        print(f"Output H5: {args.output_h5}")
    if args.output_json:
        print(f"Output JSON: {args.output_json}")
    print(f"Env ID: {args.env_id or 'auto from dataset_summary.json'}")
    print(f"Control mode: {args.control_mode or 'auto from dataset_summary.json'}")
    print(f"State mode: {args.agent_state_mode}")
    print(f"Include failed: {args.include_failures}")
    print("Output indexing: contiguous traj_0..traj_{N-1}")
    print("=" * 80)

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"Error: input directory does not exist: {input_dir}")
        return

    if not (input_dir / "episodes").exists():
        shard_candidates = [p for p in input_dir.glob("episode_*.h5") if not p.name.endswith((".tmp.h5", ".h5.tmp"))]
        if shard_candidates:
            output_h5, output_json = build_output_paths(input_dir, args.output_dir, output_h5=args.output_h5, output_json=args.output_json)
            if (output_h5.exists() or output_json.exists()) and not args.overwrite:
                print(f"Skipping existing merged H5: {output_h5} (pass --overwrite to replace)")
                return
            ok = merge_h5_shards(input_dir, output_h5, output_json, env_id=args.env_id, control_mode=args.control_mode or FALLBACK_CONTROL_MODE, overwrite=args.overwrite)
            if ok and args.verify:
                verify_h5_file_rgb(output_h5, output_json)
            return
        print(f"Error: input task directory must contain episodes/ or episode_*.h5 shards: {input_dir}")
        return

    summary = read_dataset_summary(input_dir)
    env_id = args.env_id or summary.get("env_id")
    if not env_id:
        try:
            from task_force.registry import resolve_task

            env_id = resolve_task(input_dir.name)["env_id"]
        except Exception as exc:
            raise ValueError(
                f"Unable to determine env_id for {input_dir}; pass --env_id explicitly"
            ) from exc
    control_mode = args.control_mode or summary.get("control_mode", FALLBACK_CONTROL_MODE)
    phase_labels = summary.get("phase_labels", DEFAULT_PHASE_LABELS)
    phase_timing = summary.get("phase_timing")
    force_torque_source = summary.get("force_torque_source", summary.get("wrench_source"))
    force_torque_metadata = {
        key: summary.get(key)
        for key in (
            "force_torque_timing",
            "force_torque_aggregation",
            "force_torque_first_frame",
            "force_torque_substeps_per_control",
            "force_torque_raw_substeps_hz",
            "force_torque_raw_substeps_timing",
        )
    }
    output_h5, output_json = build_output_paths(
        input_dir,
        args.output_dir,
        output_h5=args.output_h5,
        output_json=args.output_json,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    output_h5.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    if (output_h5.exists() or output_json.exists()) and not args.overwrite:
        print(f"\nSkipping existing converted task: {input_dir.name}")
        print(f"  Existing H5: {output_h5}")
        print(f"  Existing JSON: {output_json}")
        print("  Pass --overwrite to replace")
        return

    print(f"\nConverting task: {input_dir.name}")
    print(f"  Input dir: {input_dir}")
    print(f"  Output H5: {output_h5}")
    print(f"  Output JSON: {output_json}")
    print(f"  Env ID: {env_id}")
    print(f"  Control mode: {control_mode}")
    print(f"  Phase labels: {phase_labels}")
    print(f"  Phase timing: {phase_timing}")
    print(f"  State mode: {args.agent_state_mode}")
    print(f"  Wrench source: {force_torque_source}")

    success = convert_dataset_to_h5_rgb(
        input_dir,
        output_h5,
        output_json,
        env_id=env_id,
        control_mode=control_mode,
        phase_labels=phase_labels,
        phase_timing=phase_timing,
        agent_state_mode=args.agent_state_mode,
        force_torque_source=force_torque_source,
        force_torque_metadata=force_torque_metadata,
        source_dataset_metadata=summary,
        include_failures=args.include_failures,
    )

    if success and args.verify:
        verify_h5_file_rgb(output_h5, output_json)

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
