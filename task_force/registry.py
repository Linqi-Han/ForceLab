# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any, Dict, List

FORCELAB_ROOT = Path(__file__).resolve().parents[1]
TASKS_CONFIG_PATH = FORCELAB_ROOT / "configs" / "tasks_8.json"

FORCELAB_TASKS: List[Dict[str, Any]] = json.loads(
    TASKS_CONFIG_PATH.read_text(encoding="utf-8")
)["tasks"]
TASKS_8 = FORCELAB_TASKS

TASKS_BY_KEY: Dict[str, Dict[str, Any]] = {t["task_key"]: t for t in FORCELAB_TASKS}
TASKS_BY_ENV_ID: Dict[str, Dict[str, Any]] = {t["env_id"]: t for t in FORCELAB_TASKS}
TASKS_BY_DATASET: Dict[str, Dict[str, Any]] = {t["dataset_name"]: t for t in FORCELAB_TASKS}

TASK_ALIASES: Dict[str, str] = {}
for _t in FORCELAB_TASKS:
    for _alias in (
        _t["task_key"],
        _t["dataset_name"],
        _t["env_id"],
        _t["class_name"],
        _t["display_name"],
        _t["display_name"].lower().replace(" ", "_").replace("-", "_"),
    ):
        TASK_ALIASES[_alias] = _t["task_key"]
        TASK_ALIASES[_alias.lower()] = _t["task_key"]
        TASK_ALIASES[_alias.lower().replace("-", "_")] = _t["task_key"]


def resolve_task(identifier: str) -> Dict[str, Any]:
    norm = identifier.strip()
    key = (
        TASK_ALIASES.get(norm)
        or TASK_ALIASES.get(norm.lower())
        or TASK_ALIASES.get(norm.lower().replace("-", "_"))
    )
    if key is None:
        raise KeyError(
            f"Unknown ForceLab task {identifier!r}. Valid tasks: {list(TASKS_BY_KEY)}"
        )
    return TASKS_BY_KEY[key]


def register_all_forcelab_tasks() -> List[str]:
    registered = []
    for spec in FORCELAB_TASKS:
        importlib.import_module(spec["module"])
        registered.append(spec["env_id"])
    return registered
