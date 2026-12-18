#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time
import traceback

from task_specs import TASKS as TASK_SPECS, normalize_architecture_name, normalize_task_name

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = Path(__file__).resolve().parent
TASKS = {name: spec["dataset"] for name, spec in TASK_SPECS.items()}
DEFAULT_TASKS = list(TASK_SPECS)
ACTIVE = None


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--force-data-root", type=Path, required=True)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", type=normalize_task_name, choices=TASKS, default=DEFAULT_TASKS)
    p.add_argument(
        "--variants",
        nargs="+",
        type=normalize_architecture_name,
        choices=["no_force", "multi_step_moe"],
        default=["no_force", "multi_step_moe"],
    )
    p.add_argument("--gpus", default="0")
    p.add_argument("--global-batch-size", type=int, default=32)
    p.add_argument("--max-steps", type=int, default=30000)
    p.add_argument("--save-steps", type=int, default=30000)
    p.add_argument("--save-total-limit", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--observation-history-length", type=int, default=2)
    p.add_argument("--action-horizon", type=int, default=10)
    p.add_argument("--use-task-hyperparams", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--task-source-root", action="append", default=[], metavar="TASK=PATH")
    p.add_argument("--use-action-lora", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-action-loss-mask", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--use-recovery-sample-weight", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--force-history-length", type=int, default=4)
    p.add_argument("--force-history-stride", type=int, default=1)
    p.add_argument("--force-num-tokens", type=int, default=1)
    p.add_argument("--force-latent-dim", type=int, default=256)
    p.add_argument("--force-moe-num-experts", type=int, default=4)
    p.add_argument("--force-moe-attention-heads", type=int, default=4)
    p.add_argument("--force-moe-fusion-width", type=int, default=256)
    p.add_argument("--force-moe-expert-hidden-dim", type=int, default=256)
    p.add_argument("--force-moe-routing", choices=["top-1", "soft"], default="top-1")
    p.add_argument("--force-encoder-type", choices=["mlp", "temporal_conv", "transformer"], default="transformer")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if "occluded_grasping" in a.tasks:
        raw_args = sys.argv[1:] if argv is None else argv
        if "--no-use-action-loss-mask" in raw_args or "--no-use-recovery-sample-weight" in raw_args:
            p.error("occluded_grasping requires use_action_loss_mask and use_recovery_sample_weight")
    gpu_ids = a.gpus.split(",")
    if not all(x.isdigit() for x in gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
        p.error("--gpus requires unique physical GPU indices, e.g. 0,1")
    if (
        min(
            a.max_steps,
            a.save_steps,
            a.global_batch_size,
            a.observation_history_length,
            a.action_horizon if a.action_horizon is not None else 1,
            a.force_history_length,
            a.force_history_stride,
            a.force_num_tokens,
            a.force_latent_dim,
            a.force_moe_num_experts,
            a.force_moe_attention_heads,
            a.force_moe_fusion_width,
            a.force_moe_expert_hidden_dim,
            a.save_total_limit if a.save_total_limit is not None else 1,
        )
        < 1
    ):
        p.error("Step, batch and force dimensions must be positive")
    if a.max_steps % a.save_steps or a.global_batch_size % len(gpu_ids):
        p.error("max-steps must divide by save-steps; global batch must divide by GPU count")
    if a.force_moe_fusion_width % a.force_moe_attention_heads:
        p.error("--force-moe-fusion-width must be divisible by --force-moe-attention-heads")
    for key in ("source_root", "data_root", "force_data_root", "model_path", "output_root"):
        if getattr(a, key) is not None:
            setattr(a, key, getattr(a, key).resolve())
    roots = {}
    for item in a.task_source_root:
        raw_task, separator, value = item.partition("=")
        task = normalize_task_name(raw_task) if separator and raw_task else ""
        if not separator or task not in TASKS or not value or task in roots:
            p.error("--task-source-root requires a unique known TASK=PATH")
        roots[task] = Path(value).expanduser().resolve()
    a.task_source_root = roots
    return a


def _load_task_hyperparams():
    cfg_path = REPO.parent / "configs/gr00t_configs.json"
    if cfg_path.is_file():
        return json.loads(cfg_path.read_text(encoding="utf-8")).get("tasks", {})
    return None


_DEFAULT_MOE_TASK_HYPERPARAMS = {
    "can_uprighting": {"force_history_length": 16, "force_latent_dim": 128, "force_moe_num_experts": 4, "force_moe_attention_heads": 4, "force_moe_fusion_width": 256, "force_moe_expert_hidden_dim": 256},
    "occluded_grasping": {"force_history_length": 32, "force_latent_dim": 256, "force_moe_num_experts": 4, "force_moe_attention_heads": 4, "force_moe_fusion_width": 256, "force_moe_expert_hidden_dim": 256, "use_action_loss_mask": True, "use_recovery_sample_weight": True},
    "stamping": {"force_history_length": 16, "force_latent_dim": 128, "force_moe_num_experts": 4, "force_moe_attention_heads": 4, "force_moe_fusion_width": 256, "force_moe_expert_hidden_dim": 256},
    "weight_sorting": {"force_history_length": 80, "force_latent_dim": 128, "force_moe_num_experts": 2, "force_moe_attention_heads": 4, "force_moe_fusion_width": 256, "force_moe_expert_hidden_dim": 512},
    "cylindrical_peg_insertion": {"force_history_length": 32, "force_latent_dim": 256, "force_moe_num_experts": 8, "force_moe_attention_heads": 8, "force_moe_fusion_width": 256, "force_moe_expert_hidden_dim": 512},
    "usb_insertion": {"force_history_length": 96, "force_latent_dim": 256, "force_moe_num_experts": 4, "force_moe_attention_heads": 4, "force_moe_fusion_width": 256, "force_moe_expert_hidden_dim": 256},
    "planar_erasing": {"force_history_length": 8, "force_latent_dim": 256, "force_moe_num_experts": 4, "force_moe_attention_heads": 4, "force_moe_fusion_width": 384, "force_moe_expert_hidden_dim": 768},
    "curved_surface_erasing": {"force_history_length": 12, "force_latent_dim": 384, "force_moe_num_experts": 6, "force_moe_attention_heads": 4, "force_moe_fusion_width": 256, "force_moe_expert_hidden_dim": 256},
}


MOE_TASK_HYPERPARAMS = _load_task_hyperparams() or _DEFAULT_MOE_TASK_HYPERPARAMS


def _resolve_task_arg(a, task, key):
    if task == "occluded_grasping" and key in ("use_action_loss_mask", "use_recovery_sample_weight"):
        return True
    if getattr(a, "use_task_hyperparams", False) and task in MOE_TASK_HYPERPARAMS:
        if key in MOE_TASK_HYPERPARAMS[task]:
            return MOE_TASK_HYPERPARAMS[task][key]
    return getattr(a, key)


def train_command(a, task, variant):
    force = variant == "multi_step_moe"
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={len(a.gpus.split(','))}",
        str(REPO / "gr00t/experiment/launch_finetune.py"),
        "--base-model-path",
        str(a.model_path),
        "--dataset-path",
        str((a.force_data_root if force else a.data_root) / TASKS[task]),
        "--embodiment-tag",
        "NEW_EMBODIMENT",
        "--modality-config-path",
        str(EXAMPLES / ("forcelab_force_config.py" if force else "forcelab_config.py")),
        "--num-gpus",
        str(len(a.gpus.split(","))),
        "--output-dir",
        str(a.output_root / task / variant),
        "--max-steps",
        str(a.max_steps),
        "--save-steps",
        str(a.save_steps),
        "--save-total-limit",
        str(a.save_total_limit),
        "--save-only-model",
        "--global-batch-size",
        str(a.global_batch_size),
        "--learning-rate",
        str(a.learning_rate),
        "--warmup-ratio",
        "0.05",
        "--weight-decay",
        "1e-5",
        "--dataloader-num-workers",
        "4",
        "--shard-size",
        "1024",
        "--num-shards-per-epoch",
        "100000",
        "--episode-sampling-rate",
        "0.1",
        "--state-dropout-prob",
        "0.0",
        "--backbone-from-config",
        "--use-force-tokens" if force else "--no-use-force-tokens",
        "--force-dim",
        "6",
        "--observation-history-length",
        str(a.observation_history_length),
    ]
    if a.action_horizon is not None:
        command += ["--action-horizon", str(a.action_horizon)]
    if variant == "multi_step_moe":
        command += [
            "--force-fusion-architecture",
            "moe",
            "--force-moe-num-experts",
            str(_resolve_task_arg(a, task, "force_moe_num_experts")),
            "--force-moe-attention-heads",
            str(_resolve_task_arg(a, task, "force_moe_attention_heads")),
            "--force-moe-fusion-width",
            str(_resolve_task_arg(a, task, "force_moe_fusion_width")),
            "--force-moe-expert-hidden-dim",
            str(_resolve_task_arg(a, task, "force_moe_expert_hidden_dim")),
            "--force-moe-routing",
            a.force_moe_routing,
        ]
    for name in ("use_action_lora", "use_action_loss_mask", "use_recovery_sample_weight"):
        val = _resolve_task_arg(a, task, name) if name != "use_action_lora" else getattr(a, name)
        command.append("--" + ("" if val else "no-") + name.replace("_", "-"))
    if variant == "multi_step_moe":
        for name in (
            "force_history_length",
            "force_history_stride",
            "force_num_tokens",
            "force_latent_dim",
            "force_encoder_type",
        ):
            command += ["--" + name.replace("_", "-"), str(_resolve_task_arg(a, task, name))]
    if a.use_action_lora:
        command += [
            "--action-lora-rank",
            "16",
            "--action-lora-alpha",
            "32",
            "--action-lora-dropout",
            "0",
        ]
    return command


def run(command, log, env):
    global ACTIVE
    log.parent.mkdir(parents=True, exist_ok=True)
    print("RUN", shlex.join(map(str, command)), flush=True)
    with log.open("a") as stream:
        ACTIVE = subprocess.Popen(
            list(map(str, command)),
            cwd=REPO,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        log.with_suffix(".pid").write_text(str(ACTIVE.pid) + "\n")
        while ACTIVE.poll() is None:
            try:
                ACTIVE.wait(timeout=30)
            except subprocess.TimeoutExpired:
                print(
                    "MONITOR", time.strftime("%FT%T%z"), ACTIVE.pid, log.stat().st_size, flush=True
                )
            if shutil.disk_usage(log.parent).free < 12 * 1024**3:
                raise RuntimeError("Disk safety stop: less than 12 GiB free")
        code = ACTIVE.returncode
        ACTIVE = None
    log.with_suffix(".exitcode").write_text(str(code) + "\n")
    if code:
        raise RuntimeError(f"Command failed ({code}); inspect {log}")


def main(a):
    if a.dry_run:
        for task in a.tasks:
            for variant in a.variants:
                print(shlex.join(train_command(a, task, variant)))
        return
    if not (a.model_path / "config.json").is_file():
        raise FileNotFoundError("Download the complete GR00T N1.7 base checkpoint first")
    a.output_root.mkdir(parents=True, exist_ok=False)
    lock = (a.output_root / "queue.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (a.output_root / "manager.pid").write_text(str(os.getpid()) + "\n")
    (a.output_root / "launch.json").write_text(json.dumps(vars(a), default=str, indent=2) + "\n")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
    env.update(
        CUDA_VISIBLE_DEVICES=a.gpus,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
        NO_ALBUMENTATIONS_UPDATE="1",
        TOKENIZERS_PARALLELISM="false",
        WANDB_MODE="disabled",
    )
    code = 1
    try:
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        for row in rows.splitlines():
            gpu, used = row.split(",")
            if gpu.strip() in a.gpus.split(",") and int(used) > 1024:
                raise RuntimeError(f"Selected GPU {gpu} is already occupied ({used} MiB)")
        subprocess.run(["nvidia-smi"], check=True)
        for task in a.tasks:
            source = a.data_root / TASKS[task]
            if not (source / "CONVERSION.SUCCESS").is_file():
                source_root = a.task_source_root.get(task, a.source_root)
                if source_root is None:
                    raise RuntimeError(f"Missing converted dataset {source}; provide --source-root")
                run(
                    [
                        sys.executable,
                        EXAMPLES / "convert_h5_to_gr00t.py",
                        "--tasks",
                        task,
                        "--source-root",
                        source_root,
                        "--output-root",
                        a.data_root,
                    ],
                    a.output_root / "logs" / f"{task}.convert.log",
                    env,
                )
            for variant in a.variants:
                force = variant == "multi_step_moe"
                data = (a.force_data_root if force else a.data_root) / TASKS[task]
                if force and not (data / "FORCE_VIEW.SUCCESS").is_file():
                    run(
                        [
                            sys.executable,
                            EXAMPLES / "convert_h5_to_gr00t.py",
                            "--prepare-force-view",
                            "--source-dataset",
                            source,
                            "--output-dir",
                            data,
                        ],
                        a.output_root / "logs" / f"{task}.force_view.log",
                        env,
                    )
                if not (data / "data").is_dir() or not (data / "videos").is_dir():
                    raise RuntimeError(
                        f"Broken/missing local data links: {data}; recreate force view locally"
                    )
                label = f"{task}.{variant}"
                (a.output_root / "current_phase.txt").write_text(label + "\n")
                run(
                    train_command(a, task, variant),
                    a.output_root / "logs" / f"{label}.train.log",
                    env,
                )
                out = a.output_root / task / variant
                scheduled_steps = list(range(a.save_steps, a.max_steps + 1, a.save_steps))
                retained_steps = scheduled_steps[-a.save_total_limit :]
                for step in retained_steps:
                    checkpoint = out / f"checkpoint-{step}"
                    state = json.loads((checkpoint / "trainer_state.json").read_text())
                    if state["global_step"] != step:
                        raise RuntimeError(f"Incomplete checkpoint: {checkpoint}")
                    index = checkpoint / "model.safetensors.index.json"
                    weights = (
                        set(json.loads(index.read_text())["weight_map"].values())
                        if index.is_file()
                        else {"model.safetensors"}
                    )
                    if any(not (checkpoint / filename).is_file() for filename in weights):
                        raise RuntimeError(f"Missing checkpoint weight shards: {checkpoint}")
                (out / "TRAIN.SUCCESS").write_text("ok\n")
        code = 0
        (a.output_root / "CAMPAIGN.SUCCESS").write_text(
            "Training only: all requested checkpoints verified\n"
        )
    except BaseException:
        (a.output_root / "CAMPAIGN.FAILED").write_text(traceback.format_exc())
        raise
    finally:
        if ACTIVE is not None and ACTIVE.poll() is None:
            os.killpg(ACTIVE.pid, signal.SIGTERM)
            try:
                ACTIVE.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(ACTIVE.pid, signal.SIGKILL)
                ACTIVE.wait()
        (a.output_root / "campaign.exitcode").write_text(str(code) + "\n")


if __name__ == "__main__":

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    main(parse_args())
