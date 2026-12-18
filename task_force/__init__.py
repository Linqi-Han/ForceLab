# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from .registry import (
    FORCELAB_TASKS,
    TASKS_8,
    TASKS_BY_DATASET,
    TASKS_BY_ENV_ID,
    TASKS_BY_KEY,
    register_all_forcelab_tasks,
    resolve_task,
)

__all__ = [
    "FORCELAB_TASKS",
    "TASKS_8",
    "TASKS_BY_DATASET",
    "TASKS_BY_ENV_ID",
    "TASKS_BY_KEY",
    "register_all_forcelab_tasks",
    "resolve_task",
]
