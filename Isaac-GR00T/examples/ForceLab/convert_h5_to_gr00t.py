#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from task_specs import TASKS, normalize_task_name

WORKSPACE = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE = WORKSPACE / "data/h5_datasets"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "datasets/forcelab_gr00t"
FPS = 20
CHUNK_SIZE = 1000
TRAJECTORY_RE = re.compile(r"traj_(\d+)$")
WRENCH_COLUMN = "observation.wrench"
WRENCH_MAPPING = {"original_key": WRENCH_COLUMN, "start": 0, "end": 6}
REQUIRED_METADATA = ("info.json", "modality.json", "episodes.jsonl", "tasks.jsonl")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force-view-root", type=Path, default=None)
    parser.add_argument("--tasks", nargs="+", type=normalize_task_name, choices=TASKS, default=list(TASKS))
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--prepare-force-view", action="store_true")
    parser.add_argument("--source-dataset", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def append_jsonl(path: Path, value: Any) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")


def fixed_list(array: np.ndarray, width: int) -> pa.FixedSizeListArray:
    array = np.asarray(array, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != width:
        raise ValueError(f"expected [T,{width}], got {array.shape}")
    return pa.FixedSizeListArray.from_arrays(pa.array(array.reshape(-1)), width)


def encode_video(rgb: np.ndarray, output: Path, crf: int) -> None:
    if rgb.ndim != 4 or rgb.shape[1:] != (224, 224, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"invalid RGB tensor {rgb.shape} {rgb.dtype}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".partial.mp4")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        "224x224",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    try:
        process.stdin.write(np.ascontiguousarray(rgb).tobytes())
        process.stdin.close()
        returncode = process.wait()
    except BaseException:
        process.kill()
        process.wait()
        raise
    if returncode != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {returncode}: {output}")
    temporary.replace(output)


def trajectory_names(handle: h5py.File) -> list[str]:
    names = [name for name in handle if TRAJECTORY_RE.fullmatch(name)]
    names.sort(key=lambda name: int(TRAJECTORY_RE.fullmatch(name).group(1)))
    return names


def episode_steps(metadata: dict[str, Any], task: str, name: str) -> int:
    available = {key: int(metadata[key]) for key in ("num_steps", "steps", "elapsed_steps") if key in metadata}
    if not available:
        raise KeyError(f"{task}/{name}: JSON episode missing num_steps/steps/elapsed_steps")
    if len(set(available.values())) != 1:
        raise ValueError(f"{task}/{name}: conflicting JSON step counts {available}")
    return next(iter(available.values()))


def required(group: h5py.Group, key: str, width: int | None = None) -> np.ndarray:
    if key not in group:
        raise KeyError(f"{group.name} missing {key}")
    value = np.asarray(group[key])
    if width is not None and (value.ndim != 2 or value.shape[1] != width):
        raise ValueError(f"{group.name}/{key} expected [T,{width}], got {value.shape}")
    return value


def select_wrench(group: h5py.Group) -> np.ndarray:
    force_key = "obs/extra/force_sensor_force"
    moment_key = "obs/extra/force_sensor_moment"
    if force_key not in group and "obs/extra/raw_wrist_force_sensor_force" in group:
        force_key = "obs/extra/raw_wrist_force_sensor_force"
        moment_key = "obs/extra/raw_wrist_force_sensor_moment"
    return np.concatenate((required(group, force_key, 3), required(group, moment_key, 3)), axis=1)


def info_document(total_episodes: int, total_frames: int) -> dict[str, Any]:
    state_names = [f"panda_joint_{i + 1}.pos" for i in range(7)] + [
        "panda_finger_left.pos",
        "panda_finger_right.pos",
    ]
    state_names += [name.replace(".pos", ".vel") for name in state_names]
    action_names = ["delta_x", "delta_y", "delta_z", "delta_rx", "delta_ry", "delta_rz", "gripper"]
    return {
        "codebase_version": "v2.1",
        "robot_type": "franka_panda",
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": 1,
        "total_videos": total_episodes,
        "total_chunks": math.ceil(total_episodes / CHUNK_SIZE),
        "chunks_size": CHUNK_SIZE,
        "fps": FPS,
        "splits": {"train": f"0:{total_episodes}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [18], "names": state_names},
            "action": {"dtype": "float32", "shape": [7], "names": action_names},
            "observation.wrench": {
                "dtype": "float32",
                "shape": [6],
                "names": ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"],
            },
            "observation.images.base_camera": {
                "dtype": "video",
                "shape": [224, 224, 3],
                "names": ["height", "width", "channels"],
                "info": {
                    "video.height": 224,
                    "video.width": 224,
                    "video.codec": "h264",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "video.fps": FPS,
                    "video.channels": 3,
                    "has_audio": False,
                },
            },
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }


def modality_document() -> dict[str, Any]:
    return {
        "state": {
            "joint_position": {"start": 0, "end": 9},
            "joint_velocity": {"start": 9, "end": 18},
        },
        "action": {
            "eef_delta": {"start": 0, "end": 6},
            "gripper": {"start": 6, "end": 7},
        },
        "video": {
            "base_camera": {"original_key": "observation.images.base_camera"},
        },
        "annotation": {
            "human.task_description": {"original_key": "task_index"},
        },
    }


def convert_task(task: str, spec: dict[str, Any], args: argparse.Namespace) -> Path:
    import h5py

    source_dir = args.source_root / spec["dataset"]
    h5_path = source_dir / "trajectory_rgb.h5"
    json_path = source_dir / "trajectory_rgb.json"
    if not h5_path.is_file() or not json_path.is_file():
        raise FileNotFoundError(source_dir)
    source_meta = json.loads(json_path.read_text(encoding="utf-8"))
    actual_env_id = source_meta.get("env_info", {}).get("env_id")
    if actual_env_id != spec["env_id"]:
        raise ValueError(f"{task}: expected env_id={spec['env_id']}, got {actual_env_id}")
    source_action_semantics = source_meta.get("metadata", {}).get("action_semantics")
    if task == "weight_sorting" and source_action_semantics != (
        "normalized_delta_of_persistent_tcp_reference_plus_gripper"
    ):
        raise ValueError(
            f"WeightSorting requires persistent-reference actions; got {source_action_semantics!r}"
        )

    final_dir = args.output_root / spec["dataset"]
    partial_dir = args.output_root / f".{spec['dataset']}.partial"
    if final_dir.exists():
        if not args.overwrite:
            if (final_dir / "CONVERSION.SUCCESS").is_file():
                print(f"SKIP complete task={task} output={final_dir}", flush=True)
                return final_dir
            raise FileExistsError(final_dir)
        shutil.rmtree(final_dir)
    if partial_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"partial output exists: {partial_dir}")
        shutil.rmtree(partial_dir)

    (partial_dir / "meta").mkdir(parents=True)
    episodes_path = partial_dir / "meta/episodes.jsonl"
    tasks_path = partial_dir / "meta/tasks.jsonl"
    tasks_path.write_text(
        json.dumps({"task_index": 0, "task": spec["prompt"]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_json(partial_dir / "meta/modality.json", modality_document())

    total_frames = 0
    with h5py.File(h5_path, "r") as handle:
        names = trajectory_names(handle)
        declared = source_meta.get("episodes")
        if not isinstance(declared, list) or len(names) != len(declared):
            raise ValueError(f"{task}: H5/JSON episode count mismatch")
        if args.max_episodes is not None:
            names = names[: args.max_episodes]
        for output_episode, name in enumerate(names):
            group = handle[name]
            actions = required(group, "actions", 7).astype(np.float32, copy=False)
            qpos = required(group, "obs/agent/qpos", 9).astype(np.float32, copy=False)
            qvel = required(group, "obs/agent/qvel", 9).astype(np.float32, copy=False)
            rgb = required(group, "obs/sensor_data/base_camera/rgb")
            wrench = select_wrench(group).astype(np.float32, copy=False)
            length = len(actions)
            observation_lengths = {len(qpos), len(qvel), len(rgb), len(wrench)}
            if len(observation_lengths) != 1 or next(iter(observation_lengths)) not in (length, length + 1):
                raise ValueError(f"{task}/{name}: time length mismatch actions={length} observations={observation_lengths}")
            qpos, qvel, rgb, wrench = (value[:length] for value in (qpos, qvel, rgb, wrench))
            source_index = int(TRAJECTORY_RE.fullmatch(name).group(1))
            if task == "occluded_grasping":
                if declared[source_index].get("episode_id") != source_index:
                    raise ValueError(f"{task}/{name}: JSON episode_id mismatch")
                for field in ("action_loss_mask", "recovery_sample_weight"):
                    if field not in group or len(group[field]) != length:
                        raise ValueError(f"{task}/{name}: missing or misaligned {field}")
            declared_steps = episode_steps(declared[source_index], task, name)
            if length != declared_steps:
                raise ValueError(f"{task}/{name}: length {length} != JSON {declared_steps}")

            chunk = output_episode // CHUNK_SIZE
            data_path = partial_dir / f"data/chunk-{chunk:03d}/episode_{output_episode:06d}.parquet"
            video_path = partial_dir / (
                f"videos/chunk-{chunk:03d}/observation.images.base_camera/episode_{output_episode:06d}.mp4"
            )
            data_path.parent.mkdir(parents=True, exist_ok=True)
            state = np.concatenate((qpos, qvel), axis=1, dtype=np.float32)
            columns: dict[str, Any] = {
                "observation.state": fixed_list(state, 18),
                "action": fixed_list(actions, 7),
                "observation.wrench": fixed_list(wrench, 6),
                "timestamp": pa.array(np.arange(length, dtype=np.float32) / FPS),
                "frame_index": pa.array(np.arange(length, dtype=np.int64)),
                "episode_index": pa.array(np.full(length, output_episode, dtype=np.int64)),
                "index": pa.array(np.arange(total_frames, total_frames + length, dtype=np.int64)),
                "task_index": pa.array(np.zeros(length, dtype=np.int64)),
                "annotation.human.task_description": pa.array(np.zeros(length, dtype=np.int64)),
                "next.reward": pa.array(np.zeros(length, dtype=np.float32)),
                "next.done": pa.array(np.arange(length) == length - 1),
            }
            if "action_loss_mask" in group:
                columns["action_loss_mask"] = pa.array(np.asarray(group["action_loss_mask"], dtype=np.bool_))
            if "recovery_sample_weight" in group:
                columns["recovery_sample_weight"] = pa.array(
                    np.asarray(group["recovery_sample_weight"], dtype=np.float32)
                )
            pq.write_table(pa.table(columns), data_path, compression="zstd")
            encode_video(rgb, video_path, args.crf)
            append_jsonl(
                episodes_path,
                {"episode_index": output_episode, "tasks": [spec["prompt"]], "length": length},
            )
            total_frames += length
            print(
                f"CONVERT task={task} episode={output_episode + 1}/{len(names)} frames={length} total={total_frames}",
                flush=True,
            )

    write_json(partial_dir / "meta/info.json", info_document(len(names), total_frames))
    manifest = {
        "schema_version": 1,
        "task": task,
        "dataset": spec["dataset"],
        "env_id": spec["env_id"],
        "prompt": spec["prompt"],
        "source_h5": str(h5_path.resolve()),
        "source_h5_bytes": h5_path.stat().st_size,
        "source_json": str(json_path.resolve()),
        "source_json_sha256": hashlib.sha256(json_path.read_bytes()).hexdigest(),
        "episodes": len(names),
        "frames": total_frames,
        "fps": FPS,
        "state": "qpos9+qvel9",
        "state_dim": 18,
        "action": "pd_ee_delta_pose",
        "source_action_semantics": source_action_semantics,
        "action_dim": 7,
        "training_uses_wrench": False,
        "preserved_wrench_column": WRENCH_COLUMN,
        "video": {"camera": "base_camera", "codec": "h264", "crf": args.crf},
    }
    write_json(partial_dir / "conversion_manifest.json", manifest)
    (partial_dir / "CONVERSION.SUCCESS").write_text("ok\n", encoding="utf-8")
    partial_dir.replace(final_dir)
    print(
        f"DONE task={task} output={final_dir} episodes={len(names)} frames={total_frames}",
        flush=True,
    )
    return final_dir


def prepare_force_dataset_view(source: Path, output: Path, overwrite: bool = False) -> Path:
    source = Path(source).resolve(strict=True)
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        if not overwrite:
            if (output / "FORCE_VIEW.SUCCESS").is_file():
                print(f"SKIP complete force view output={output}", flush=True)
                return output.resolve()
            raise FileExistsError(f"Refusing to overwrite output: {output}")
        if output.is_symlink() or output.is_file():
            output.unlink()
        else:
            shutil.rmtree(output)
    output = output.resolve()
    if output == source or output.is_relative_to(source):
        raise ValueError("The force view must be outside the source dataset")
    for name in REQUIRED_METADATA:
        if not (source / "meta" / name).is_file():
            raise FileNotFoundError(source / "meta" / name)
    for name in ("data", "videos"):
        if not (source / name).is_dir():
            raise FileNotFoundError(source / name)

    info = read_json(source / "meta/info.json")
    feature = info.get("features", {}).get(WRENCH_COLUMN, {})
    if feature.get("shape") != [6] or feature.get("dtype") not in ("float32", "float64"):
        raise ValueError(f"Expected float wrench feature with shape [6], got {feature}")
    modality = read_json(source / "meta/modality.json")
    state = modality.get("state")
    if not isinstance(state, dict) or not {"joint_position", "joint_velocity"} <= state.keys():
        raise ValueError("Expected 18-D proprioceptive state joint_position and joint_velocity")
    existing = state.get("wrench")
    if existing is not None and existing != WRENCH_MAPPING:
        raise ValueError(f"Existing wrench mapping disagrees with the force contract: {existing}")

    parquets = sorted((source / "data").glob("chunk-*/episode_*.parquet"))
    if not parquets:
        raise ValueError(f"No converted episode Parquet files in {source / 'data'}")
    if len(parquets) != info.get("total_episodes"):
        raise ValueError("Parquet episode count differs from meta/info.json")
    for parquet in parquets:
        schema = pq.read_schema(parquet)
        if WRENCH_COLUMN not in schema.names:
            raise ValueError(f"Missing {WRENCH_COLUMN}: {parquet}")
        dtype = schema.field(WRENCH_COLUMN).type
        if not (pa.types.is_fixed_size_list(dtype) and dtype.list_size == 6):
            raise ValueError(f"Expected a fixed-size 6-D wrench, got {dtype}: {parquet}")
        if not pa.types.is_floating(dtype.value_type):
            raise ValueError(f"Expected floating-point wrench values, got {dtype}: {parquet}")

    source_manifest_path = source / "conversion_manifest.json"
    source_manifest = read_json(source_manifest_path) if source_manifest_path.is_file() else {}
    source_json = source_manifest.get("source_json")
    source_force_metadata = {}
    if source_json and Path(source_json).is_file():
        metadata = read_json(Path(source_json)).get("metadata", {})
        source_force_metadata = {
            key: value
            for key, value in metadata.items()
            if key.startswith(("force_torque_", "policy_force_"))
            or key in ("collector_version", "observation_timing")
        }
    task = source_manifest.get("task")
    manifest = {
        "schema_version": 1,
        "source_dataset": str(source),
        "task": task,
        "env_id": source_manifest.get("env_id"),
        "linked_directories": ["data", "videos"],
        "source_modality_sha256": hashlib.sha256((source / "meta/modality.json").read_bytes()).hexdigest(),
        "force_column": WRENCH_COLUMN,
        "force_state_key": "wrench",
        "force_dim": 6,
        "force_delta_indices": [0],
        "state_dim_excluding_force": 18,
        "force_h5_fields": ["obs/extra/force_sensor_force", "obs/extra/force_sensor_moment"] if task else None,
        "source_force_metadata": source_force_metadata,
        "statistics": "Not copied; regenerate with gr00t.data.stats in this view",
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=False, exist_ok=False)
    try:
        (output / "meta").mkdir()
        for name in REQUIRED_METADATA:
            if name != "modality.json":
                shutil.copy2(source / "meta" / name, output / "meta" / name)
        state["wrench"] = dict(WRENCH_MAPPING)
        write_json(output / "meta/modality.json", modality)
        for name in ("data", "videos"):
            (output / name).symlink_to(source / name, target_is_directory=True)
        if source_manifest:
            write_json(output / "source_conversion_manifest.json", source_manifest)
        write_json(output / "force_view_manifest.json", manifest)
        (output / "FORCE_VIEW.SUCCESS").write_text("ok\n", encoding="utf-8")
    except Exception as exc:
        (output / "FORCE_VIEW.FAILED").write_text(type(exc).__name__ + "\n", encoding="utf-8")
        raise
    print(f"FORCE VIEW READY: {output}", flush=True)
    return output


def main() -> None:
    args = parse_args()
    if args.prepare_force_view:
        if args.source_dataset is None or args.output_dir is None:
            raise ValueError("--prepare-force-view requires --source-dataset and --output-dir")
        prepare_force_dataset_view(args.source_dataset, args.output_dir, overwrite=args.overwrite)
        return
    if args.max_episodes is not None and args.max_episodes <= 0:
        raise ValueError("--max-episodes must be positive")
    args.source_root = args.source_root.resolve()
    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    if args.force_view_root is not None:
        args.force_view_root = args.force_view_root.resolve()
        args.force_view_root.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        converted = convert_task(task, TASKS[task], args)
        if args.force_view_root is not None:
            prepare_force_dataset_view(
                converted,
                args.force_view_root / TASKS[task]["dataset"],
                overwrite=args.overwrite,
            )


if __name__ == "__main__":
    main()
