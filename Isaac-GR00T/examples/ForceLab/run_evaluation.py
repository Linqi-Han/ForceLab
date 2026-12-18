#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import ctypes.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback

from task_specs import DEFAULT_EXECUTION_HORIZONS, TASKS, normalize_architecture_name, normalize_task_name

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = Path(__file__).resolve().parent
ACTIVE: list[subprocess.Popen] = []


def stop_all() -> None:
    for proc in reversed(ACTIVE):
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def interrupted(number, frame) -> None:
    raise SystemExit(128 + number)


def gpu_env(base_env: dict[str, str], gpu: int) -> dict[str, str]:
    env = base_env.copy()
    for key in ("__EGL_VENDOR_LIBRARY_DIRS", "VK_LAYER_PATH", "VK_DRIVER_FILES"):
        env.pop(key, None)
    lib_paths = f"{env.get('LD_LIBRARY_PATH', '')}:{env.get('LD_PRELOAD', '')}"
    if any(token in lib_paths for token in ("mesa", "osmesa", "OSMesa")):
        raise RuntimeError("Remove software-rendering library paths before evaluation")
    egl_vendor = Path(env.get("GR00T_NVIDIA_EGL_VENDOR", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"))
    vk_icd = Path(env.get("GR00T_NVIDIA_VULKAN_ICD", "/usr/share/vulkan/icd.d/nvidia_icd.json"))
    vk_explicit = env.get("GR00T_VULKAN_LIBRARY")
    if vk_explicit:
        vk_lib = Path(vk_explicit)
    else:
        vk_lib = next(
            (Path(c) for c in ("/usr/lib/x86_64-linux-gnu/libvulkan.so.1", "/usr/lib64/libvulkan.so.1", "/usr/lib/libvulkan.so.1") if Path(c).is_file()),
            Path(ctypes.util.find_library("vulkan") or "/usr/lib/x86_64-linux-gnu/libvulkan.so.1"),
        )
    for path in (egl_vendor, vk_icd, vk_lib):
        if not path.is_file():
            raise FileNotFoundError(f"Required NVIDIA headless graphics file is missing: {path}")
    xdg = Path(f"/tmp/xdg-runtime-{os.getuid()}")
    xdg.mkdir(parents=True, exist_ok=True, mode=0o700)
    xdg.chmod(0o700)
    env.update(
        CUDA_VISIBLE_DEVICES=str(gpu),
        MUJOCO_EGL_DEVICE_ID=str(gpu),
        __EGL_VENDOR_LIBRARY_FILENAMES=str(egl_vendor),
        VK_ICD_FILENAMES=str(vk_icd),
        SAPIEN_VULKAN_LIBRARY_PATH=str(vk_lib),
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        XDG_RUNTIME_DIR=str(xdg),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        NO_ALBUMENTATIONS_UPDATE="1",
    )
    return env


def validate_checkpoint(checkpoint: Path) -> tuple[dict, int]:
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    trainer = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
    step = int(trainer["global_step"])
    if checkpoint.name != f"checkpoint-{step}":
        raise RuntimeError(f"Checkpoint directory {checkpoint.name!r} does not match global_step={step}")
    index = checkpoint / "model.safetensors.index.json"
    weights = (
        sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
        if index.is_file()
        else ["model.safetensors"]
    )
    if not weights:
        raise RuntimeError(f"No model weight shards declared in {checkpoint}")
    for filename in weights:
        shard = checkpoint / filename
        if not shard.is_file() or shard.stat().st_size <= 0:
            raise FileNotFoundError(f"Missing or empty checkpoint weight shard: {shard}")
    return config, step


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--task", type=normalize_task_name, choices=TASKS, required=True)
    p.add_argument("--architecture", type=normalize_architecture_name, choices=["no_force", "multi_step_moe"], required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    default_train_py = REPO / ".venv-train/bin/python"
    default_eval_py = REPO / ".venv-eval/bin/python"
    p.add_argument("--train-python", type=Path, default=default_train_py if default_train_py.exists() else Path(sys.executable))
    p.add_argument("--eval-python", type=Path, default=default_eval_py if default_eval_py.exists() else Path(sys.executable))
    p.add_argument("--inference-gpu", type=int, default=0)
    p.add_argument("--render-gpu", type=int, default=0)
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--execution-horizon", type=int, default=None)
    p.add_argument("--observation-history-length", type=int, default=None)
    p.add_argument("--run-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--episodes-per-seed", type=int, default=20)
    p.add_argument("--num-envs", type=int, default=None)
    p.add_argument("--max-episode-steps", type=int, default=None)
    a = p.parse_args(argv)
    if a.execution_horizon is None:
        a.execution_horizon = DEFAULT_EXECUTION_HORIZONS[a.task]
    if a.num_envs is None:
        a.num_envs = 10 if a.task == "occluded_grasping" else (1 if a.task == "weight_sorting" else 20)
    if min(a.num_envs, a.episodes_per_seed, a.execution_horizon) < 1 or a.episodes_per_seed % a.num_envs:
        p.error("Positive counts required; episodes-per-seed must divide by num-envs")
    if a.task == "weight_sorting" and a.num_envs != 1:
        p.error("WeightSorting evaluation requires num-envs=1")
    if len(set(a.run_seeds)) != len(a.run_seeds):
        p.error("run-seeds must be unique")
    for key in ("train_python", "eval_python"):
        setattr(a, key, getattr(a, key).expanduser().absolute())
    for key in ("checkpoint", "data_root", "output_dir"):
        setattr(a, key, getattr(a, key).expanduser().resolve())
    return a


def main(a: argparse.Namespace) -> None:
    config, step = validate_checkpoint(a.checkpoint)
    actual = (
        "no_force"
        if not config.get("use_force_tokens")
        else ("multi_step_moe" if config.get("force_fusion_architecture") == "moe" else "force")
    )
    if a.architecture != actual:
        raise ValueError(f"Checkpoint architecture is {actual}, requested {a.architecture}")
    history = int(config.get("state_history_length", 1))
    if a.observation_history_length is not None and a.observation_history_length != history:
        raise ValueError("Requested observation history differs from checkpoint")
    if not 1 <= a.execution_horizon <= int(config["action_horizon"]):
        raise ValueError("Execution horizon exceeds checkpoint action horizon")
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", a.port)) == 0:
            raise RuntimeError(f"Policy port {a.port} is already occupied")
    if not (a.data_root / TASKS[a.task]["dataset"] / "meta/tasks.jsonl").is_file():
        raise FileNotFoundError("Matching converted training dataset/prompt is required")

    a.output_dir.mkdir(parents=True, exist_ok=False)
    (a.output_dir / "manager.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
    (a.output_dir / "launch.json").write_text(
        json.dumps({**vars(a), "checkpoint_step": step}, default=str, indent=2) + "\n",
        encoding="utf-8",
    )
    base_env = os.environ.copy()
    base_env["PYTHONPATH"] = str(REPO) + os.pathsep + base_env.get("PYTHONPATH", "")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)

    def launch(command: list, name: str, gpu: int | None = None) -> subprocess.Popen:
        argv = list(map(str, command))
        proc_env = gpu_env(base_env, gpu) if gpu is not None else base_env
        log = a.output_dir / f"{name}.log"
        (a.output_dir / f"{name}.argv.json").write_text(json.dumps(argv, indent=2) + "\n", encoding="utf-8")
        with log.open("w", encoding="utf-8") as stream:
            proc = subprocess.Popen(
                argv,
                cwd=REPO,
                env=proc_env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        ACTIVE.append(proc)
        (a.output_dir / f"{name}.pid").write_text(f"{proc.pid}\n", encoding="utf-8")
        return proc

    def wait(proc: subprocess.Popen, name: str) -> None:
        while proc.poll() is None:
            print(name, "pid=", proc.pid, "log_bytes=", (a.output_dir / f"{name}.log").stat().st_size, flush=True)
            time.sleep(10)
        (a.output_dir / f"{name}.exitcode").write_text(f"{proc.returncode}\n", encoding="utf-8")
        if proc.returncode:
            raise RuntimeError(f"{name} exited {proc.returncode}; inspect its log")

    code = 1
    try:
        preflight_name = f"preflight_gpu{a.render_gpu}"
        wait(
            launch(
                [
                    a.eval_python,
                    EXAMPLES / "eval_forcelab_gr00t.py",
                    "--task",
                    a.task,
                    "--render-check-only",
                    "--num-envs",
                    a.num_envs,
                    "--episodes-per-seed",
                    a.episodes_per_seed,
                    "--run-seeds",
                    a.run_seeds[0],
                    "--observation-history-length",
                    history,
                    "--data-root",
                    a.data_root,
                    "--output-dir",
                    a.output_dir / preflight_name,
                ],
                preflight_name,
                a.render_gpu,
            ),
            preflight_name,
        )
        if not (a.output_dir / preflight_name / "VECTOR_PREFLIGHT.SUCCESS").is_file():
            raise RuntimeError("Preflight produced no verified result")

        server = launch(
            [
                a.train_python,
                REPO / "gr00t/eval/run_gr00t_server.py",
                "--model-path",
                a.checkpoint,
                "--embodiment-tag",
                "NEW_EMBODIMENT",
                "--device",
                "cuda:0",
                "--host",
                "127.0.0.1",
                "--port",
                a.port,
            ],
            "server",
            a.inference_gpu,
        )
        for _ in range(120):
            if server.poll() is not None:
                raise RuntimeError("Policy server exited; inspect server.log")
            ping = subprocess.run(
                [
                    str(a.eval_python),
                    str(EXAMPLES / "eval_forcelab_gr00t.py"),
                    "--task",
                    a.task,
                    "--ping-only",
                    "--port",
                    str(a.port),
                    "--timeout-ms",
                    "2000",
                ],
                cwd=REPO,
                env=base_env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if ping.returncode == 0:
                break
            time.sleep(5)
        else:
            raise RuntimeError("Policy server did not become ready")

        command = [
            a.eval_python,
            EXAMPLES / "eval_forcelab_gr00t.py",
            "--task",
            a.task,
            "--architecture",
            a.architecture,
            "--port",
            a.port,
            "--data-root",
            a.data_root,
            "--output-dir",
            a.output_dir,
            "--run-seeds",
            *a.run_seeds,
            "--episodes-per-seed",
            a.episodes_per_seed,
            "--num-envs",
            a.num_envs,
            "--execution-horizon",
            a.execution_horizon,
            "--observation-history-length",
            history,
        ]
        if a.max_episode_steps is not None:
            command += ["--max-episode-steps", a.max_episode_steps]
        wait(launch(command, "episodes", a.render_gpu), "episodes")

        report = json.loads((a.output_dir / a.architecture / f"{a.task}.json").read_text(encoding="utf-8"))
        counts = report["episode_counts"]
        expected = len(a.run_seeds) * a.episodes_per_seed
        seen = {(r["run_seed"], r["episode_index"]) for r in report["episode_records"]}
        expected_ids = {(seed, i) for seed in a.run_seeds for i in range(a.episodes_per_seed)}
        if (
            counts["requested"] != expected
            or counts["completed"] != expected
            or counts["success"] + counts["failed"] != expected
            or counts["abnormal"]
            or counts["timeout"]
            or seen != expected_ids
            or len(report["episode_records"]) != expected
        ):
            raise RuntimeError(f"Incomplete evaluation: {counts}")
        if report["observation_history"]["state_history_length"] != history:
            raise RuntimeError("Evaluated observation history differs from checkpoint")
        (a.output_dir / "EVAL.SUCCESS").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
        print("EVAL_VERIFIED", json.dumps(counts), flush=True)
        code = 0
    except BaseException:
        (a.output_dir / "EVAL.FAILED").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        stop_all()
        (a.output_dir / "evaluation.exitcode").write_text(f"{code}\n", encoding="utf-8")


if __name__ == "__main__":
    main(parse_args())
