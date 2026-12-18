# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from ManiSkill Diffusion Policy (https://github.com/haosulab/ManiSkill), Apache-2.0 License.
"""Seeded evaluation helpers that do not perturb the caller's RNG streams."""

from __future__ import annotations

import random
from collections import defaultdict
from contextlib import contextmanager
from typing import Iterator

import numpy as np
import torch
from mani_skill.utils import common
from tqdm import tqdm


@contextmanager
def isolated_randomness(seed: int) -> Iterator[None]:
    """Run a block from ``seed`` and restore all process RNG states afterwards.

    Evaluation samples diffusion noise from PyTorch's global generator.  Saving
    and restoring Python, NumPy, CPU Torch, and every visible CUDA generator
    keeps evaluation frequency and episode count from changing the subsequent
    training random stream.
    """

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_cpu_state = torch.get_rng_state()
    torch_cuda_states = (
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    )
    try:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_cpu_state)
        if torch_cuda_states is not None:
            torch.cuda.set_rng_state_all(torch_cuda_states)


def evaluate(
    n: int,
    agent,
    eval_envs,
    device,
    sim_backend: str,
    *,
    reset_seed: int,
    progress_bar: bool = True,
):
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if n % eval_envs.num_envs != 0:
        raise ValueError(
            "n must be divisible by eval_envs.num_envs for exact evaluation; "
            f"got n={n}, num_envs={eval_envs.num_envs}"
        )

    was_training = agent.training
    pbar = tqdm(total=n) if progress_bar else None
    agent.eval()
    try:
        with torch.no_grad():
            eval_metrics = defaultdict(list)
            obs, _ = eval_envs.reset(seed=reset_seed)
            eps_count = 0
            while eps_count < n:
                obs = common.to_tensor(obs, device)
                action_seq = agent.get_action(obs)
                if sim_backend == "physx_cpu":
                    action_seq = action_seq.cpu().numpy()
                for i in range(action_seq.shape[1]):
                    obs, _, _, truncated, info = eval_envs.step(action_seq[:, i])
                    if truncated.any():
                        break

                if truncated.any():
                    if not bool(truncated.all() == truncated.any()):
                        raise AssertionError(
                            "all episodes should truncate together for fair evaluation"
                        )
                    if isinstance(info["final_info"], dict):
                        for key, value in info["final_info"]["episode"].items():
                            eval_metrics[key].append(value.float().cpu().numpy())
                    else:
                        for final_info in info["final_info"]:
                            for key, value in final_info["episode"].items():
                                eval_metrics[key].append(value)
                    eps_count += eval_envs.num_envs
                    if pbar is not None:
                        pbar.update(eval_envs.num_envs)

        return {key: np.stack(values) for key, values in eval_metrics.items()}
    finally:
        agent.train(was_training)
        if pbar is not None:
            pbar.close()
