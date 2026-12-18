# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from ManiSkill Diffusion Policy (https://github.com/haosulab/ManiSkill), Apache-2.0 License.

from __future__ import annotations
from pathlib import Path

ALGO_NAME = "BC_Diffusion_rgb_force_ablation"

import json
import os
import sys
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from functools import partial
from typing import List, Literal, Optional

import numpy as np
import torch
import torch.optim as optim
import tyro
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel
from torch.utils.data import BatchSampler, DataLoader, RandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from diffusion_policy.evaluate_multiseed import evaluate, isolated_randomness
from diffusion_policy.force.data import ForceRGBH5Dataset, normalize_sim_backend
from diffusion_policy.force.models import MOE_FUSION_DIM, DESIGNS, FORCE_CONFIG_PRESETS, ForceAblationAgent, describe_designs, resolve_force_design
from diffusion_policy.force.wrappers import ForceRGBObservationWrapper
from diffusion_policy.make_env import make_eval_envs
from diffusion_policy.utils import (
    IterationBasedBatchSampler,
    log_baseline_code_identity,
    worker_init_fn,
)


@dataclass
class Args:
    exp_name: Optional[str] = None
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    cuda_device: int = 0
    track: bool = False
    wandb_project_name: str = "ForceLab"
    wandb_entity: Optional[str] = None
    capture_video: bool = False

    env_id: str = "CanUprighting"
    demo_path: str = "datasets/can_uprighting/trajectory_rgb.h5"
    num_demos: Optional[int] = None
    total_iters: int = 100_000
    batch_size: int = 256
    lr: float = 1e-4

    obs_horizon: int = 2
    act_horizon: int = 8
    pred_horizon: int = 16
    diffusion_step_embed_dim: int = 64
    unet_dims: List[int] = field(default_factory=lambda: [64, 128, 256])
    n_groups: int = 8
    num_diffusion_iters: int = 100
    clip_sample: bool = False

    force_config: Optional[Literal[
        "no_force",
        "mlp_encoding",
        "temporal_encoding",
        "contact_gating",
        "single_step_moe",
        "multi_step_moe",
        "mlp",
        "temporal",
    ]] = None
    experiment_id: str = "no_force"
    force_design: Optional[str] = None
    moe_routing: Literal["top-1", "soft"] = "top-1"
    use_task_hyperparams: bool = False
    force_window: int = 8
    force_token_dim: int = 256
    force_hidden_dim: int = 256
    force_num_experts: int = 4
    force_attn_heads: int = 4
    force_time_mode: Literal["multi", "single"] = "multi"

    temporal_position_encoding: Literal["learnable", "sinusoidal"] = "learnable"
    contact_aux_loss_weight: float = 0.1
    force_normalize: bool = True
    force_norm_clip: float = 5.0
    force_dropout: float = 0.0
    force_input_transform: Literal["full6", "force_xyz", "fz_norm"] = "full6"
    force_aug_torque_dropout: float = 0.0
    force_aug_bias_std: float = 0.0
    force_aug_scale_min: float = 1.0
    force_aug_scale_max: float = 1.0
    force_aug_noise_std: float = 0.0
    force_aug_max_delay: int = 0
    force_aug_frame_dropout: float = 0.0
    use_recovery_sample_weight: bool = False

    phase_contact_threshold: float = 1.0
    phase_pre_contact_window: int = 4

    visual_feature_dim: int = 256
    max_episode_steps: Optional[int] = None
    log_freq: int = 200
    save_freq: Optional[int] = None
    num_eval_episodes: int = 100
    num_eval_envs: int = 10
    eval_seeds: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    eval_episodes_per_seed: int = 20
    sim_backend: str = "physx_cpu"
    num_dataload_workers: int = 0
    dataset_cache: Literal["none", "cpu", "cuda"] = "none"
    force_h5_input: Literal["policy", "raw_wrist"] = "policy"
    agent_state_mode: Literal[
        "auto", "legacy_full", "tcp_gripper", "qpos_qvel", "qpos_qvel_tcp_gripper"
    ] = "auto"
    force_torque_source: Literal[
        "auto", "contact_aggregation", "incoming_joint"
    ] = "auto"
    force_substep_mean: bool = True
    control_mode: str = "pd_ee_delta_pose"
    list_force_designs: bool = False


def print_training_args(args: Args) -> None:
    print("\n[CONFIG] Training arguments:")
    print(json.dumps(vars(args), ensure_ascii=False, indent=2, sort_keys=True))
    checkpoint_schedule = (
        f"every {args.save_freq} completed iterations plus final"
        if args.save_freq is not None
        else "final-only"
    )
    print(f"[CONFIG] Checkpoint schedule: {checkpoint_schedule}")
    print(
        "[CONFIG] Evaluation force sampling: "
        + (
            "causal mean of every PhysX substep in the previous control interval"
            if args.force_substep_mean
            else "final PhysX substep"
        )
    )
    print(
        "[CONFIG] Evaluation RNG: isolated from training; "
        f"seeds={args.eval_seeds}, episodes_per_seed={args.eval_episodes_per_seed}, "
        f"aggregate_episodes={args.num_eval_episodes}"
    )
    print("\n[CONFIG] Force design:")
    print(f"  {args.force_design}: {DESIGNS[args.force_design]}")
    if args.force_design == "moe_fusion":
        print(
            f"  MoE fusion token dim: {MOE_FUSION_DIM} "
            f"(force_token_dim is ignored; moe_routing={args.moe_routing})"
        )


def resolve_experiment_defaults(args: Args) -> None:
    cli_flags = {
        tok.split("=", 1)[0].lstrip("-").replace("-", "_")
        for tok in sys.argv[1:]
        if tok.startswith("-")
    }
    cli_flags |= {f[3:] for f in list(cli_flags) if f.startswith("no_")}
    if args.force_config is not None:
        design_key, time_mode = FORCE_CONFIG_PRESETS[args.force_config]
        args.experiment_id = design_key
        args.force_design = design_key
        if "force_time_mode" not in cli_flags:
            args.force_time_mode = time_mode
        if args.force_config == "single_step_moe" and "force_window" not in cli_flags:
            args.force_window = 1
    if args.use_task_hyperparams:
        cfg_file = Path(__file__).resolve().parents[4] / "configs/dp_configs.json"
        if cfg_file.is_file():
            doc = json.loads(cfg_file.read_text(encoding="utf-8"))
            task_cfg = next(
                (
                    v for k, v in doc.get("tasks", {}).items()
                    if v.get("env_id") == args.env_id
                    or v.get("env_id", "").lower() == args.env_id.lower()
                    or k == args.env_id.lower()
                ),
                None,
            )
            if task_cfg is not None:
                arch_cfg = (
                    dict(doc.get("architectures", {}).get(args.force_config, {}))
                    if args.force_config is not None
                    else {}
                )
                canonical_env_id = task_cfg.get("env_id", args.env_id)
                merged = {
                    **doc.get("shared_protocol", {}),
                    **task_cfg,
                    **arch_cfg,
                }
                if "episodes_per_seed" in merged and "eval_episodes_per_seed" not in merged:
                    merged["eval_episodes_per_seed"] = merged["episodes_per_seed"]
                for k, v in merged.items():
                    if hasattr(args, k) and v is not None and k not in cli_flags:
                        setattr(args, k, v)
                if "env_id" in task_cfg:
                    args.env_id = canonical_env_id
                if "num_eval_episodes" not in cli_flags:
                    args.num_eval_episodes = len(args.eval_seeds) * args.eval_episodes_per_seed
    if args.force_design is None:
        args.force_design = args.experiment_id
    args.force_design = resolve_force_design(args.force_design)
    args.experiment_id = args.force_design
    if args.force_design not in DESIGNS:
        raise ValueError(f"Unknown force_design={args.force_design!r}. Use --list-force-designs to inspect options.")


def validate_args(args: Args) -> None:
    if args.list_force_designs:
        print(describe_designs())
        raise SystemExit(0)
    resolve_experiment_defaults(args)
    if args.force_window < 1:
        raise ValueError("force_window must be >= 1")
    if args.force_time_mode not in {"multi", "single"}:
        raise ValueError("force_time_mode must be 'multi' or 'single'")
    if args.obs_horizon + args.act_horizon - 1 > args.pred_horizon:
        raise ValueError("obs_horizon + act_horizon - 1 must be <= pred_horizon")
    if args.force_attn_heads < 1:
        raise ValueError("force_attn_heads must be >= 1")
    uses_moe_fusion = args.force_design == "moe_fusion"
    active_token_dim = MOE_FUSION_DIM if uses_moe_fusion else args.force_token_dim
    if active_token_dim % args.force_attn_heads != 0:
        raise ValueError(
            f"active token dimension ({active_token_dim}) must be divisible by "
            f"force_attn_heads ({args.force_attn_heads})"
        )
    if args.force_norm_clip < 0:
        raise ValueError("force_norm_clip must be >= 0")

    if not (0.0 <= args.force_dropout < 1.0):
        raise ValueError("force_dropout must be in [0, 1)")
    if not (0.0 <= args.force_aug_torque_dropout <= 1.0):
        raise ValueError("force_aug_torque_dropout must be in [0, 1]")
    if args.force_aug_bias_std < 0 or args.force_aug_noise_std < 0:
        raise ValueError("force augmentation std values must be >= 0")
    if not (0 < args.force_aug_scale_min <= args.force_aug_scale_max):
        raise ValueError("force augmentation scale range must satisfy 0 < min <= max")
    if args.force_aug_max_delay < 0:
        raise ValueError("force_aug_max_delay must be >= 0")
    if not (0.0 <= args.force_aug_frame_dropout <= 1.0):
        raise ValueError("force_aug_frame_dropout must be in [0, 1]")
    force_augmentation_enabled = any(
        (
            args.force_aug_torque_dropout > 0,
            args.force_aug_bias_std > 0,
            args.force_aug_scale_min != 1.0,
            args.force_aug_scale_max != 1.0,
            args.force_aug_noise_std > 0,
            args.force_aug_max_delay > 0,
            args.force_aug_frame_dropout > 0,
        )
    )
    if force_augmentation_enabled and args.force_input_transform != "full6":
        raise ValueError("force nuisance augmentation currently requires full6 input")
    if args.dataset_cache == "cuda" and args.num_dataload_workers > 0:
        raise ValueError("dataset_cache='cuda' requires num_dataload_workers=0")
    if args.save_freq is not None and args.save_freq <= 0:
        raise ValueError("save_freq must be positive when provided")
    if not args.eval_seeds:
        raise ValueError("eval_seeds must contain at least one seed")
    if len(set(args.eval_seeds)) != len(args.eval_seeds):
        raise ValueError(f"eval_seeds must be unique, got {args.eval_seeds}")
    if any(seed < 0 or seed >= 2**32 for seed in args.eval_seeds):
        raise ValueError(f"eval seeds must be in [0, 2**32), got {args.eval_seeds}")
    if args.eval_episodes_per_seed <= 0:
        raise ValueError("eval_episodes_per_seed must be positive")
    expected_eval_episodes = len(args.eval_seeds) * args.eval_episodes_per_seed
    if args.num_eval_episodes != expected_eval_episodes:
        raise ValueError(
            "num_eval_episodes must equal len(eval_seeds) * "
            "eval_episodes_per_seed; "
            f"got {args.num_eval_episodes} != {expected_eval_episodes}"
        )
    if args.num_eval_envs <= 0:
        raise ValueError("num_eval_envs must be positive")
    if args.eval_episodes_per_seed % args.num_eval_envs != 0:
        raise ValueError(
            "eval_episodes_per_seed must be divisible by num_eval_envs for "
            "an exact per-seed episode count; "
            f"got {args.eval_episodes_per_seed} % {args.num_eval_envs}"
        )


def check_demo_metadata(args: Args) -> None:
    if not args.demo_path.endswith(".h5"):
        return
    json_file = args.demo_path[:-2] + "json"
    with open(json_file, "r") as f:
        demo_info = json.load(f)
    env_kwargs = demo_info.get("env_info", {}).get("env_kwargs", {})
    if "control_mode" in env_kwargs:
        control_mode = env_kwargs["control_mode"]
    elif demo_info.get("episodes") and "control_mode" in demo_info["episodes"][0]:
        control_mode = demo_info["episodes"][0]["control_mode"]
    else:
        raise RuntimeError("Control mode not found in demo json")
    if control_mode != args.control_mode:
        raise ValueError(
            f"Control mode mismatched: dataset={control_mode}, args={args.control_mode}"
        )
    metadata = demo_info.get("metadata", {})
    dataset_state_mode = metadata.get("agent_state_mode", "qpos_qvel")
    if args.agent_state_mode == "auto":
        args.agent_state_mode = dataset_state_mode
        print(
            f"[CONFIG] Inferred agent_state_mode={args.agent_state_mode} "
            "from dataset metadata",
            flush=True,
        )
    elif dataset_state_mode != args.agent_state_mode:
        raise ValueError(
            "Agent state mode mismatched: "
            f"dataset={dataset_state_mode}, args={args.agent_state_mode}"
        )
    dataset_force_source = metadata.get(
        "force_torque_source", "incoming_joint"
    )
    if args.force_torque_source == "auto":
        args.force_torque_source = dataset_force_source
        print(
            f"[CONFIG] Inferred force_torque_source={args.force_torque_source} "
            "from dataset metadata",
            flush=True,
        )
    elif dataset_force_source != args.force_torque_source:
        raise ValueError(
            "Force source mismatched: "
            f"dataset={dataset_force_source}, args={args.force_torque_source}"
        )
    aggregation = metadata.get("force_torque_aggregation")
    if "force_substep_mean" in metadata and metadata["force_substep_mean"] is not None:
        args.force_substep_mean = bool(metadata["force_substep_mean"])
    elif aggregation == "previous_control_interval_physx_substep_mean":
        args.force_substep_mean = True
    policy_force_is_compensated = bool(
        metadata.get("policy_force_baseline_compensated", False)
    )
    uses_policy_force = DESIGNS[args.force_design].force_input != "none"
    if (
        uses_policy_force
        and args.force_h5_input == "policy"
        and policy_force_is_compensated
    ):
        raise ValueError(
            "The selected H5 policy force is baseline-compensated/task-frame, "
            "but the evaluation incoming_joint wrapper produces raw TCP wrench. "
            "Select --force-h5-input raw_wrist for matched planning semantics."
        )
    if args.force_h5_input == "raw_wrist":
        if args.force_torque_source != "incoming_joint":
            raise ValueError(
                "raw_wrist H5 input requires evaluation "
                "--force-torque-source incoming_joint"
            )
        aggregation = metadata.get("force_torque_aggregation")
        if aggregation == "previous_control_interval_physx_substep_mean":
            if not args.force_substep_mean:
                raise ValueError(
                    "raw_wrist H5 input is a PhysX-substep mean, so evaluation "
                    "must enable --force-substep-mean"
                )
        elif args.force_substep_mean:
            raise ValueError(
                "evaluation requested --force-substep-mean but dataset metadata "
                f"reports force_torque_aggregation={aggregation!r}"
            )
        print(
            "[CONFIG] Matched force semantics: "
            "train=raw_wrist incoming_joint TCP wrench, "
            f"aggregation={aggregation}; eval=incoming_joint TCP wrench, "
            f"substep_mean={args.force_substep_mean}",
            flush=True,
        )


def batch_to_device(batch, device: torch.device):
    out = {
        "observations": {
            key: value.to(device, non_blocking=True)
            for key, value in batch["observations"].items()
        },
        "actions": batch["actions"].to(device, non_blocking=True),
    }
    if "action_loss_mask" in batch:
        out["action_loss_mask"] = batch["action_loss_mask"].to(
            device,
            non_blocking=True,
        )
    if "action_loss_weight" in batch:
        out["action_loss_weight"] = batch["action_loss_weight"].to(
            device,
            non_blocking=True,
        )
    if "phase_id" in batch:
        out["phase_id"] = batch["phase_id"].to(device, non_blocking=True)
    return out


def main() -> None:
    args = tyro.cli(Args)
    validate_args(args)
    if args.cuda and torch.cuda.is_available():
        if args.cuda_device < 0 or args.cuda_device >= torch.cuda.device_count():
            raise ValueError(
                f"cuda_device={args.cuda_device} is out of range for "
                f"{torch.cuda.device_count()} visible CUDA devices"
            )
        torch.cuda.set_device(args.cuda_device)
    log_baseline_code_identity(__file__)
    args.sim_backend = normalize_sim_backend(args.sim_backend)
    check_demo_metadata(args)
    print_training_args(args)

    if args.exp_name is None:
        run_name = f"{args.env_id}__rgb_force_ablation_{args.force_design}__{args.seed}__{int(time.time())}"
    else:
        run_name = args.exp_name

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    env_kwargs = dict(
        control_mode=args.control_mode,
        reward_mode="sparse",
        obs_mode="rgb",
        render_mode="rgb_array",
        enhanced_determinism=True,
        human_render_camera_configs=dict(shader_pack="default"),
    )
    if args.cuda and torch.cuda.is_available():
        env_kwargs["render_backend"] = f"sapien_cuda:{args.cuda_device}"
    if args.max_episode_steps is not None:
        env_kwargs["max_episode_steps"] = args.max_episode_steps

    # Environment construction can consume global NumPy/Torch RNG.  Isolate it
    # as well so changing the evaluation topology cannot perturb model
    # initialization, data order, diffusion noise, or dropout during training.
    with isolated_randomness(args.eval_seeds[0]):
        envs = make_eval_envs(
            args.env_id,
            args.num_eval_envs,
            args.sim_backend,
            env_kwargs,
            dict(obs_horizon=args.obs_horizon),
            video_dir=f"runs/{run_name}/videos" if args.capture_video else None,
            wrappers=[
                partial(
                    ForceRGBObservationWrapper,
                    force_window=args.force_window,
                    agent_state_mode=args.agent_state_mode,
                    force_torque_source=args.force_torque_source,
                    force_substep_mean=args.force_substep_mean,
                    zero_force_on_reset=True,
                )
            ],
        )

    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            save_code=True,
            group="DiffusionPolicyForceAblation",
            tags=["diffusion_policy", "force_ablation", "rgb"],
        )

    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s"
        % "\n".join([f"|{key}|{value}|" for key, value in vars(args).items()]),
    )

    design = DESIGNS[args.force_design]
    include_current_force = False
    include_force_history = design.force_input == "history"
    include_phase_labels = design.interaction == "contact_gate"

    dataset = ForceRGBH5Dataset(
        data_path=args.demo_path,
        obs_horizon=args.obs_horizon,
        pred_horizon=args.pred_horizon,
        control_mode=args.control_mode,
        force_window=args.force_window,
        num_traj=args.num_demos,
        include_current_force=include_current_force,
        include_force_history=include_force_history,
        include_phase_labels=include_phase_labels,
        require_phase_id=False,
        phase_contact_threshold=args.phase_contact_threshold,
        phase_pre_contact_window=args.phase_pre_contact_window,
        cache_device=args.dataset_cache,
        agent_state_mode=args.agent_state_mode,
        force_h5_input=args.force_h5_input,
        force_input_transform=args.force_input_transform,
        use_recovery_sample_weight=args.use_recovery_sample_weight,
    )
    if args.env_id == "PlanarErasing":
        keep_indices = [
            idx for idx, (traj, start) in enumerate(dataset.slices)
            if 0 <= start + dataset.obs_horizon - 1 < len(dataset.action_loss_masks[traj])
            and dataset.action_loss_masks[traj][start + dataset.obs_horizon - 1]
        ]
        dataset.slices = [dataset.slices[idx] for idx in keep_indices]
        dataset.slice_phases = [dataset.slice_phases[idx] for idx in keep_indices]
        dataset.slice_action_loss_weights = [dataset.slice_action_loss_weights[idx] for idx in keep_indices]
        print(f"[CONFIG] Applied PlanarErasing chronological valid-decision slice filter ({len(dataset.slices)} slices)")
    sampler = RandomSampler(dataset, replacement=False)
    batch_sampler = BatchSampler(sampler, batch_size=args.batch_size, drop_last=True)
    batch_sampler = IterationBasedBatchSampler(batch_sampler, args.total_iters)
    train_dataloader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=args.num_dataload_workers,
        worker_init_fn=partial(worker_init_fn, base_seed=args.seed),
        persistent_workers=args.num_dataload_workers > 0,
        pin_memory=args.dataset_cache != "cuda",
    )

    agent = ForceAblationAgent(envs, args).to(device)
    force_mean = force_std = None

    needs_force_stats = design.force_input == "history" and args.force_normalize
    if needs_force_stats:
        force_mean, force_std = dataset.force_stats()
        agent.set_force_normalization(
            force_mean.to(device),
            force_std.to(device),
            enabled=args.force_normalize,
            clip=args.force_norm_clip,
        )
        print(
            "[CONFIG] Force normalization stats:\n"
            f"  mean: {[round(float(v), 6) for v in force_mean.tolist()]}\n"
            f"  std : {[round(float(v), 6) for v in force_std.tolist()]}\n"
            f"  input normalization enabled: {args.force_normalize}\n"
            f"  input clip: {args.force_norm_clip}",
            flush=True,
        )
    optimizer = optim.AdamW(
        agent.parameters(),
        lr=args.lr,
        betas=(0.95, 0.999),
        weight_decay=1e-6,
    )
    lr_scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=500,
        num_training_steps=args.total_iters,
    )
    ema = EMAModel(parameters=agent.parameters(), power=0.75)
    ema_agent = ForceAblationAgent(envs, args).to(device)
    if force_mean is not None and force_std is not None:
        ema_agent.set_force_normalization(
            force_mean.to(device),
            force_std.to(device),
            enabled=args.force_normalize,
            clip=args.force_norm_clip,
        )

    def save_ckpt(tag: str) -> None:
        checkpoint_dir = f"runs/{run_name}/checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)
        ema.copy_to(ema_agent.parameters())
        if force_mean is not None and force_std is not None:
            ema_agent.set_force_normalization(
                force_mean.to(device),
                force_std.to(device),
                enabled=args.force_normalize,
                clip=args.force_norm_clip,
            )
        checkpoint_path = f"{checkpoint_dir}/{tag}.pt"
        temporary_path = f"{checkpoint_path}.tmp-{os.getpid()}"
        checkpoint = {
            "agent": agent.state_dict(),
            "ema_agent": ema_agent.state_dict(),
            "args": dict(vars(args)),
        }
        if force_mean is not None and force_std is not None:
            checkpoint["force_normalizer"] = {
                "mean": force_mean.detach().cpu(),
                "std": force_std.detach().cpu(),
                "enabled": bool(args.force_normalize),
                "clip": float(args.force_norm_clip),
            }
        with open(temporary_path, "wb") as stream:
            torch.save(checkpoint, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, checkpoint_path)

    best_eval_metrics = defaultdict(float)
    best_eval_iters = defaultdict(lambda: -1)
    timings = defaultdict(float)
    last_logs = {}

    def evaluate_final(iteration: int) -> None:
        if iteration != args.total_iters:
            raise RuntimeError(
                "Final evaluation runs only after completing all requested "
                f"training iterations; got iteration={iteration}, "
                f"total_iters={args.total_iters}."
            )
        last_tick = time.time()
        ema.copy_to(ema_agent.parameters())
        pooled_metrics = defaultdict(list)
        per_seed_episode_metrics = {}
        for eval_seed in args.eval_seeds:
            with isolated_randomness(eval_seed):
                seed_metrics = evaluate(
                    args.eval_episodes_per_seed,
                    ema_agent,
                    envs,
                    device,
                    args.sim_backend,
                    reset_seed=eval_seed,
                )
            seed_episode_count = int(
                np.asarray(seed_metrics["success_once"]).size
            )
            if seed_episode_count != args.eval_episodes_per_seed:
                raise RuntimeError(
                    f"seed {eval_seed} produced {seed_episode_count} episodes; "
                    f"expected {args.eval_episodes_per_seed}"
                )
            seed_means = {}
            for key, values in seed_metrics.items():
                flat_values = np.asarray(values).reshape(-1)
                if flat_values.size != args.eval_episodes_per_seed:
                    raise RuntimeError(
                        f"metric {key!r} for seed {eval_seed} has "
                        f"{flat_values.size} values; expected "
                        f"{args.eval_episodes_per_seed}"
                    )
                pooled_metrics[key].append(flat_values)
                seed_means[key] = float(np.mean(flat_values))
                writer.add_scalar(
                    f"eval/seed_{eval_seed}/{key}",
                    seed_means[key],
                    iteration,
                )
            per_seed_episode_metrics[str(eval_seed)] = {
                key: np.asarray(values).reshape(-1).tolist()
                for key, values in sorted(seed_metrics.items())
            }
            print(
                f"[EVAL][seed={eval_seed}] episodes={seed_episode_count} "
                f"success_once={seed_means['success_once']:.4f} "
                f"success_at_end={seed_means['success_at_end']:.4f}",
                flush=True,
            )

        eval_metric_arrays = {
            key: np.concatenate(per_seed_values)
            for key, per_seed_values in pooled_metrics.items()
        }
        for key, values in eval_metric_arrays.items():
            metric_episode_count = int(values.size)
            if metric_episode_count != args.num_eval_episodes:
                raise RuntimeError(
                    f"aggregate metric {key!r} contains {metric_episode_count} "
                    f"episodes; expected {args.num_eval_episodes}"
                )
        timings["eval"] += time.time() - last_tick
        episode_count = int(eval_metric_arrays["success_once"].size)
        if episode_count != args.num_eval_episodes:
            raise RuntimeError(
                f"aggregate evaluation produced {episode_count} episodes; "
                f"expected {args.num_eval_episodes}"
            )
        print(
            f"Evaluated {episode_count} episodes across "
            f"{len(args.eval_seeds)} seeds "
            f"({args.eval_episodes_per_seed} each)",
            flush=True,
        )
        eval_metrics = {
            key: float(np.mean(values))
            for key, values in eval_metric_arrays.items()
        }
        for key, value in eval_metrics.items():
            writer.add_scalar(f"eval/{key}", value, iteration)
            print(f"{key}: {value:.4f}", flush=True)
        result_path = f"runs/{run_name}/eval_results_{iteration}.json"
        temporary_path = f"{result_path}.tmp-{os.getpid()}"
        result = {
            "schema_version": 2,
            "artifact_type": "training_final_evaluation",
            "run_name": run_name,
            "env_id": args.env_id,
            "iteration": iteration,
            "evaluation": {
                "seeds": args.eval_seeds,
                "episodes_per_seed": args.eval_episodes_per_seed,
                "num_envs": args.num_eval_envs,
                "num_episodes": episode_count,
                "enhanced_determinism": True,
                "policy_rng_isolated_per_seed": True,
            },
            "summary": eval_metrics,
            "per_seed_episode_metrics": per_seed_episode_metrics,
            "episode_metrics": {
                key: values.tolist()
                for key, values in sorted(eval_metric_arrays.items())
            },
            "training_config": vars(args),
        }
        with open(temporary_path, "w", encoding="utf-8") as stream:
            json.dump(
                result,
                stream,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            stream.write("\n")
        os.replace(temporary_path, result_path)
        print(f"[EVAL] wrote {result_path}", flush=True)
        for key in ["success_once", "success_at_end"]:
            if key in eval_metrics:
                best_eval_metrics[key] = eval_metrics[key]
                best_eval_iters[key] = iteration

    def log_metrics(iteration: int) -> None:
        if iteration % args.log_freq != 0:
            return
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], iteration)
        for key, value in last_logs.items():
            writer.add_scalar(f"losses/{key}", float(value), iteration)
        for key, value in timings.items():
            writer.add_scalar(f"time/{key}", value, iteration)

    agent.train()
    pbar = tqdm(total=args.total_iters)
    last_tick = time.time()
    iteration = -1
    for iteration, data_batch in enumerate(train_dataloader):
        timings["data_loading"] += time.time() - last_tick
        last_tick = time.time()
        data_batch = batch_to_device(data_batch, device)
        total_loss, logs = agent.compute_loss(
            obs_seq=data_batch["observations"],
            action_seq=data_batch["actions"],
            phase_id=data_batch.get("phase_id"),
            action_loss_mask=data_batch.get("action_loss_mask"),
            action_loss_weight=data_batch.get("action_loss_weight"),
        )
        last_logs = {k: v.item() for k, v in logs.items()}
        timings["forward"] += time.time() - last_tick

        last_tick = time.time()
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        lr_scheduler.step()
        timings["backward"] += time.time() - last_tick

        last_tick = time.time()
        ema.step(agent.parameters())
        timings["ema"] += time.time() - last_tick

        completed_iterations = iteration + 1
        if (
            args.save_freq is not None
            and completed_iterations % args.save_freq == 0
            and completed_iterations < args.total_iters
        ):
            save_tick = time.time()
            save_ckpt(str(completed_iterations))
            timings["checkpoint"] += time.time() - save_tick
            print(
                f"Saved periodic checkpoint at iter {completed_iterations}.",
                flush=True,
            )

        log_metrics(iteration)
        pbar.update(1)
        pbar.set_postfix({"loss": float(total_loss.item())})
        last_tick = time.time()

    save_ckpt(str(args.total_iters))
    print(
        f"Saved final checkpoint at iter {args.total_iters} before evaluation.",
        flush=True,
    )
    log_metrics(args.total_iters)
    evaluate_final(args.total_iters)
    print("\n==================== FINAL EVAL SUMMARY ====================", flush=True)
    print(f"Run: {run_name}", flush=True)
    print(f"Requested total_iters: {args.total_iters}", flush=True)
    print(f"Last train iter (0-based): {iteration}", flush=True)
    for key in ["success_once", "success_at_end"]:
        if key in best_eval_metrics:
            print(f"best/{key}: {float(best_eval_metrics[key]):.4f} @ iter {int(best_eval_iters[key])}", flush=True)
    print("============================================================\n", flush=True)
    envs.close()
    writer.close()


if __name__ == "__main__":
    import sys as _sys
    _fl_root = str(Path(__file__).resolve().parents[4])
    if _fl_root not in _sys.path:
        _sys.path.insert(0, _fl_root)
    import task_force as _tf
    _tf.register_all_forcelab_tasks()
    main()
