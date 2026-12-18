#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unified ForceLab Diffusion Policy evaluator with Contact-Process Diagnostics."""
from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import torch

FORCELAB_ROOT = Path(__file__).resolve().parents[4]
MANISKILL_ROOT = FORCELAB_ROOT / "ManiSkill"
DP_ROOT = Path(__file__).resolve().parent
for p in (FORCELAB_ROOT, MANISKILL_ROOT, DP_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import task_force
from task_force.registry import resolve_task
from task_force.evaluation.diagnostics import aggregate_task_diagnostics
from task_force.evaluation.telemetry import make_recording_wrapper

from diffusion_policy.evaluate_multiseed import evaluate, isolated_randomness
from diffusion_policy.force.data import normalize_sim_backend
from diffusion_policy.force.models import ForceAblationAgent
from diffusion_policy.force.wrappers import ForceRGBObservationWrapper, _force6_from_eval_obs
from diffusion_policy.make_env import make_eval_envs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to 100000.pt checkpoint")
    parser.add_argument("--task", required=True, help="ForceLab task key, env_id, or display name")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for evaluation JSON and optional traces")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--episodes-per-seed", type=int, default=20)
    parser.add_argument("--num-envs", type=int, default=None, help="Defaults to 1 for WeightSorting, else 10")
    parser.add_argument("--eval-act-horizon", type=int, default=None, help="Optional execution horizon override (e.g. 4 for Erasing tasks)")
    parser.add_argument("--max-episode-steps", type=int, default=None, help="Defaults to task evaluation horizon")
    parser.add_argument("--sim-backend", default="physx_cpu", choices=["physx_cpu", "physx_cuda"])
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-traces", action="store_true", help="Save compressed .npz telemetry traces per episode")
    parser.add_argument("--full-horizon-diagnostics", action="store_true", help="Evaluate diagnostics across the full episode horizon")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    task_force.register_all_forcelab_tasks()
    spec = resolve_task(args.task)
    task_key = spec["task_key"]
    env_id = spec["env_id"]
    horizon = int(args.max_episode_steps or spec["eval_horizon_steps"])
    num_envs = int(args.num_envs if args.num_envs is not None else (1 if task_key == "weight_sorting" else 10))
    if args.episodes_per_seed % num_envs != 0:
        raise ValueError(f"--episodes-per-seed ({args.episodes_per_seed}) must be divisible by --num-envs ({num_envs})")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved_args: Dict[str, Any] = ckpt.get("args", {})
    if not isinstance(saved_args, dict):
        saved_args = vars(saved_args)

    obs_horizon = int(saved_args.get("obs_horizon", 2))
    act_horizon = int(args.eval_act_horizon or saved_args.get("act_horizon", 8))
    pred_horizon = int(saved_args.get("pred_horizon", 16))
    force_window = int(saved_args.get("force_window", 1))
    force_torque_source = str(
        saved_args.get("force_torque_source") or "incoming_joint"
    )
    if force_torque_source == "auto":
        force_torque_source = "incoming_joint"
    force_substep_mean = bool(saved_args.get("force_substep_mean", True))

    recorded_traces: List[Dict[str, np.ndarray]] = []
    traces_dir = args.output_dir / "traces"
    if args.save_traces:
        traces_dir.mkdir(parents=True, exist_ok=True)

    def on_episode(row: Dict[str, Any], trace: Dict[str, np.ndarray]) -> None:
        if args.save_traces:
            npz_path = traces_dir / f"seed{row['seed']}_ep{row['episode_index']:03d}.npz"
            np.savez_compressed(npz_path, **trace)
        recorded_traces.append(trace)

    RecordingWrapper = make_recording_wrapper(ForceRGBObservationWrapper, _force6_from_eval_obs)
    wrapper_fn = partial(
        RecordingWrapper,
        task=task_key,
        horizon=horizon,
        on_episode=on_episode,
        force_window=force_window,
        agent_state_mode=(saved_args.get("agent_state_mode") if saved_args.get("agent_state_mode") not in (None, "auto") else "qpos_qvel"),
        force_torque_source=force_torque_source,
        force_substep_mean=force_substep_mean,
        zero_force_on_reset=True,
    )

    device = torch.device(args.device)
    sim_backend = normalize_sim_backend(args.sim_backend)
    if sim_backend == "physx_cuda" and device.type != "cuda":
        raise ValueError("--sim-backend physx_cuda requires a CUDA --device")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    env_kwargs = dict(
        control_mode=saved_args.get("control_mode", "pd_ee_delta_pose"),
        reward_mode="sparse",
        obs_mode="rgb",
        render_mode="rgb_array",
        enhanced_determinism=True,
        max_episode_steps=horizon,
    )
    if device.type == "cuda":
        env_kwargs["render_backend"] = f"sapien_cuda:{device.index or 0}"

    eval_envs = make_eval_envs(
        env_id,
        num_envs,
        sim_backend,
        env_kwargs,
        dict(obs_horizon=obs_horizon),
        video_dir=None,
        wrappers=[wrapper_fn],
    )

    def _set_seed_recorders(env_obj: Any, seed_val: int) -> None:
        visited = set()
        stack = [env_obj]
        armed = 0
        while stack:
            cur = stack.pop()
            if id(cur) in visited:
                continue
            visited.add(id(cur))
            if "arm" in type(cur).__dict__:
                cur.arm(seed_val)
                armed += 1
            d = getattr(cur, "__dict__", {})
            for attr in ("_env", "env", "venv"):
                nxt = d.get(attr)
                if nxt is not None:
                    stack.append(nxt)
            for sub in d.get("envs") or []:
                stack.append(sub)
        if armed == 0:
            raise RuntimeError("Failed to locate RecordingWrapper inside evaluation vector environment")

    class _CfgProxy:
        pass

    cfg = _CfgProxy()
    for k, v in saved_args.items():
        setattr(cfg, k, v)
    cfg.obs_horizon = obs_horizon
    cfg.act_horizon = act_horizon
    cfg.pred_horizon = pred_horizon
    cfg.force_window = force_window
    defaults = {
        "force_design": "no_force",
        "force_time_mode": "multi",
        "force_hidden_dim": 256,
        "force_token_dim": 256,
        "force_attn_heads": 4,
        "force_num_experts": 4,
        "force_dropout": 0.0,
        "force_input_transform": "full6",
        "force_normalize": True,
        "force_norm_clip": 5.0,
        "moe_routing": "top-1",
        "temporal_position_encoding": "learnable",
        "visual_feature_dim": 256,
        "diffusion_step_embed_dim": 64,
        "unet_dims": [64, 128, 256],
        "n_groups": 8,
        "num_diffusion_iters": 100,
        "clip_sample": False,
    }
    for dk, dv in defaults.items():
        if not hasattr(cfg, dk):
            setattr(cfg, dk, dv)

    agent = ForceAblationAgent(eval_envs, cfg).to(device)
    state_key = "ema_agent" if (args.use_ema and "ema_agent" in ckpt) else "agent"
    agent.load_state_dict(ckpt[state_key], strict=True)
    if "force_normalizer" in ckpt and hasattr(agent, "set_force_normalization"):
        fn = ckpt["force_normalizer"]
        agent.set_force_normalization(fn["mean"].to(device), fn["std"].to(device), enabled=bool(fn.get("enabled", True)), clip=float(fn.get("clip", getattr(cfg, "force_norm_clip", 5.0))))
    agent.eval()

    per_seed_metrics: Dict[int, Dict[str, float]] = {}
    try:
        for seed in args.seeds:
            _set_seed_recorders(eval_envs, seed)
            with isolated_randomness(seed):
                m = evaluate(
                    args.episodes_per_seed,
                    agent,
                    eval_envs,
                    device,
                    sim_backend,
                    reset_seed=seed,
                )
            per_seed_metrics[seed] = {k: float(np.mean(v)) for k, v in m.items()}
    finally:
        eval_envs.close()

    diag_summary = aggregate_task_diagnostics(
        task_key,
        recorded_traces,
        control_hz=float(spec["control_hz"]),
        sim_hz=float(spec["sim_hz"]),
        truncate_on_terminal_event=not args.full_horizon_diagnostics,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "task_key": task_key,
        "display_name": spec["display_name"],
        "env_id": env_id,
        "checkpoint": str(args.checkpoint.resolve()),
        "state_dict_loaded": state_key,
        "seeds": args.seeds,
        "episodes_per_seed": args.episodes_per_seed,
        "total_episodes": len(recorded_traces),
        "eval_act_horizon": act_horizon,
        "max_episode_steps": horizon,
        "success_once_percent": diag_summary["success_once_rate_percent"],
        "success_at_end_percent": diag_summary["success_at_end_rate_percent"],
        "contact_process_diagnostic": diag_summary,
        "per_seed_native_metrics": per_seed_metrics,
    }
    out_json = args.output_dir / f"{task_key}_evaluation.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    diag_mean = diag_summary["diagnostic_mean"]
    diag_str = f"{diag_mean:.2f}" if diag_mean is not None else "N/A"
    print(
        f"[ForceLab DP Eval] {spec['display_name']} ({env_id}) | "
        f"Success (once): {report['success_once_percent']:.2f}% | "
        f"{diag_summary['diagnostic_name']}: {diag_str} ({diag_summary['unit']}) | "
        f"Saved -> {out_json}"
    )


if __name__ == "__main__":
    main()
