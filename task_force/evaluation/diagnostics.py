# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional
import numpy as np

from task_force.registry import resolve_task


def _first(mask: np.ndarray) -> Optional[int]:
    indices = np.flatnonzero(np.asarray(mask, dtype=bool).reshape(-1))
    return int(indices[0]) if len(indices) else None


def _consecutive_runs(mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask, dtype=bool).reshape(-1)
    out = np.zeros(len(arr), dtype=np.int32)
    for i, flag in enumerate(arr):
        out[i] = (out[i - 1] if i else 0) + 1 if flag else 0
    return out


def _active_stop(trace: Mapping[str, Any], total_steps: int, truncate_on_terminal_event: bool = True) -> int:
    if not truncate_on_terminal_event:
        return total_steps
    success = np.asarray(trace["success"], dtype=bool).reshape(-1)
    fail = np.asarray(trace["fail"], dtype=bool).reshape(-1) if "fail" in trace else np.zeros(total_steps, dtype=bool)
    ev = _first(success | fail)
    return total_steps if ev is None else ev + 1


def compute_episode_diagnostic(
    task_identifier: str,
    trace: Mapping[str, Any],
    *,
    control_hz: float = 20.0,
    sim_hz: Optional[float] = None,
    truncate_on_terminal_event: bool = True,
) -> Dict[str, Any]:
    spec = resolve_task(task_identifier)
    task = spec["task_key"]
    sim_hz = float(sim_hz if sim_hz is not None else spec["sim_hz"])
    control_hz = float(control_hz)
    sdt = 1.0 / sim_hz

    success = np.asarray(trace["success"], dtype=bool).reshape(-1)
    T = len(success)
    if T == 0:
        raise ValueError("Empty episode trace")

    base = {
        "task_key": task,
        "display_name": spec["display_name"],
        "diagnostic_key": spec["diagnostic_key"],
        "diagnostic_name": spec["diagnostic_name"],
        "unit": spec["diagnostic_unit"],
        "direction": spec["diagnostic_direction"],
        "success_once": bool(success.any()),
        "success_at_end": bool(success[-1]),
    }

    if task == "can_uprighting":
        if "sub_released" in trace and "sub_damaged" in trace:
            t_free = _first(trace["sub_released"])
            t_dmg = _first(trace["sub_damaged"])
        else:
            t_free = _first(trace["released"])
            t_dmg = _first(trace["damaged"])
        safe_lift = bool(t_free is not None and (t_dmg is None or t_free < t_dmg))
        return {
            **base,
            "value": 100.0 if safe_lift else 0.0,
            "value_0_1": 1.0 if safe_lift else 0.0,
            "included_in_mean": True,
            "guiding_force_disengaged": t_free is not None,
            "safe_before_disengagement": safe_lift,
        }

    if task == "occluded_grasping":
        stop = _active_stop(trace, T, truncate_on_terminal_event=truncate_on_terminal_event)
        if "is_grasped" in trace:
            grasped = np.asarray(trace["is_grasped"], dtype=bool)[:stop]
        elif "grasped" in trace:
            grasped = np.asarray(trace["grasped"], dtype=bool)[:stop]
        else:
            grasped = np.asarray(trace["info__is_grasped"], dtype=bool)[:stop]

        table_h = float(trace.get("table_height", 0.74))
        if "cube_height_above_table" in trace:
            z_above = np.asarray(trace["cube_height_above_table"], dtype=float)[:stop]
            clear_16cm = z_above >= 0.16
        elif "cube_pos" in trace:
            clear_16cm = np.asarray(trace["cube_pos"], dtype=float)[:stop, 2] >= (table_h + 0.16)
        elif "cube_pose" in trace:
            clear_16cm = np.asarray(trace["cube_pose"], dtype=float)[:stop, 2] >= (table_h + 0.16)
        elif "grasp_and_lift_16cm" in trace:
            gl = bool(np.asarray(trace["grasp_and_lift_16cm"], dtype=bool)[:stop].any())
            return {**base, "value": 100.0 if gl else 0.0, "value_0_1": 1.0 if gl else 0.0, "included_in_mean": True}
        else:
            clear_16cm = np.asarray(trace["clears_physical_wall"], dtype=bool)[:stop]
        achieved = bool((grasped & clear_16cm).any())
        return {
            **base,
            "value": 100.0 if achieved else 0.0,
            "value_0_1": 1.0 if achieved else 0.0,
            "included_in_mean": True,
        }

    if task == "stamping":
        def _g(k: str) -> np.ndarray:
            return np.asarray(trace[k] if k in trace else trace["info__" + k])

        press_steps = _g("print_contact_steps").astype(int)
        hold_steps = _g("planning_post_print_force_steps").astype(int)
        if "printed" in trace or "info__printed" in trace:
            printed = bool(_g("printed").astype(bool).any())
        else:
            printed = int(press_steps.max()) >= 12
        lp = min(int(press_steps.max()), 12) / 12.0
        lh = (min(int(hold_steps.max()), 8) / 8.0) if printed else 0.0
        completion_0_1 = 0.5 * (lp + lh)
        return {
            **base,
            "value": completion_0_1 * 100.0,
            "value_0_1": completion_0_1,
            "included_in_mean": True,
            "max_pressing_steps": int(press_steps.max()),
            "max_post_imprint_hold_steps": int(hold_steps.max()) if printed else 0,
            "imprint_formed": printed,
        }

    if task == "weight_sorting":
        stop = _active_stop(trace, T, truncate_on_terminal_event=truncate_on_terminal_event)
        correct = np.asarray(trace["in_correct_zone"], dtype=bool)[:stop]
        wrong = np.asarray(trace["in_wrong_zone"], dtype=bool)[:stop]
        if (correct & wrong).any():
            raise ValueError("Overlapping target sorting zones in trace")
        first_entry = _first(correct | wrong)
        entered = first_entry is not None
        is_correct = bool(correct[first_entry]) if entered else None
        return {
            **base,
            "value": (100.0 if is_correct else 0.0) if entered else None,
            "value_0_1": (1.0 if is_correct else 0.0) if entered else None,
            "included_in_mean": entered,
            "zone_entered": entered,
            "first_zone_correct": is_correct,
            "first_zone_step": (first_entry + 1) if entered else None,
        }

    if task == "cylindrical_peg_insertion":
        wrench = np.asarray(trace["wrench"], dtype=float)
        bad = _first(np.linalg.norm(wrench[:, :3], axis=1) > 20.0)
        cleared = np.asarray(trace["ring_cleared"], dtype=bool)
        usable = cleared[:bad] if bad is not None else cleared
        n_rings = int(usable.any(axis=0).sum()) if len(usable) else 0
        prog_0_1 = float(n_rings / 3.0)
        return {
            **base,
            "value": prog_0_1 * 100.0,
            "value_0_1": prog_0_1,
            "included_in_mean": True,
            "rings_traversed_within_limit": n_rings,
            "wrist_force_limit_exceeded": bad is not None,
        }

    if task == "usb_insertion":
        stop = _active_stop(trace, T, truncate_on_terminal_event=truncate_on_terminal_event)
        depth_mm = np.asarray(trace["tip_depth"], dtype=float)[:stop] * 1000.0
        max_depth_mm = float(max(0.0, float(depth_mm.max()))) if len(depth_mm) else 0.0
        return {
            **base,
            "value": max_depth_mm,
            "value_0_1": None,
            "included_in_mean": True,
            "event_window_steps": stop,
        }

    if task == "planar_erasing":
        stop = _active_stop(trace, T, truncate_on_terminal_event=truncate_on_terminal_event)
        if "sub_normal_force" in trace:
            raw_sub = np.asarray(trace["sub_normal_force"], dtype=np.float32)
            if raw_sub.ndim >= 2:
                force = raw_sub[:stop].reshape(-1)
            else:
                sub_stop = int(round(stop * float(sim_hz) / float(control_hz)))
                force = raw_sub[:sub_stop].reshape(-1)
            dt32 = np.float32(sdt)
            dose = np.cumsum(np.maximum(force - np.float32(11.0), np.float32(0.0)) * dt32, dtype=np.float32)
            runs = _consecutive_runs(force > np.float32(22.0))
            durations = np.r_[np.float32(0.0), np.cumsum(np.full(len(force), dt32, dtype=np.float32), dtype=np.float32)]
            damaged = bool(((dose > np.float32(0.45)) | (durations[runs] >= np.float32(0.02))).any())
            overload_impulse = float(dose[-1]) if len(dose) else 0.0
            max_impact_duration = float(durations[runs.max()]) if len(runs) else 0.0
        else:
            dmg_arr = np.asarray(trace["damaged"], dtype=bool)[:stop]
            damaged = bool(dmg_arr.any())
            dose_arr = np.asarray(trace.get("overload_dose_ns", [0.0]), dtype=float)[:stop]
            overload_impulse = float(dose_arr[-1]) if len(dose_arr) else 0.0
            max_impact_duration = None
        return {
            **base,
            "value": 100.0 if damaged else 0.0,
            "value_0_1": 1.0 if damaged else 0.0,
            "included_in_mean": True,
            "damaged": damaged,
            "overload_impulse_ns": overload_impulse,
            "max_impact_duration_s": max_impact_duration,
            "event_window_steps": stop,
        }

    if task == "curved_surface_erasing":
        stop = _active_stop(trace, T, truncate_on_terminal_event=truncate_on_terminal_event)
        conc = np.asarray(trace["concentration"], dtype=float)
        if conc.ndim != 2 or conc.shape[1] != 5:
            raise ValueError(f"Expected 5 stain concentrations [T, 5], got {conc.shape}")
        damaged = np.asarray(trace["damaged"], dtype=bool)
        dmg_step = _first(damaged[:stop])
        clean_stop = stop if dmg_step is None else dmg_step
        if clean_stop <= 0:
            safe_frac = 0.0
        else:
            removed = 1.0 - conc[:clean_stop].mean(axis=1)
            safe_frac = float(max(0.0, float(removed.max())))
        return {
            **base,
            "value": safe_frac * 100.0,
            "value_0_1": safe_frac,
            "included_in_mean": True,
            "damaged_within_window": bool(damaged[:stop].any()),
            "safe_window_steps": clean_stop,
        }

    raise ValueError(f"Unhandled ForceLab task: {task}")


def aggregate_task_diagnostics(
    task_identifier: str,
    episodes_or_traces: Iterable[Mapping[str, Any]],
    *,
    control_hz: float = 20.0,
    sim_hz: Optional[float] = None,
    truncate_on_terminal_event: bool = True,
) -> Dict[str, Any]:
    spec = resolve_task(task_identifier)
    raw_items: List[Mapping[str, Any]] = list(episodes_or_traces)
    n_total = len(raw_items)
    if n_total == 0:
        raise ValueError("Cannot aggregate empty episode list")
    rows: List[Mapping[str, Any]] = [
        item if ("diagnostic_key" in item and "success_once" in item)
        else compute_episode_diagnostic(
            task_identifier,
            item,
            control_hz=control_hz,
            sim_hz=sim_hz,
            truncate_on_terminal_event=truncate_on_terminal_event,
        )
        for item in raw_items
    ]

    valid_vals = [float(r["value"]) for r in rows if r.get("included_in_mean", True) and r.get("value") is not None]
    mean_val = float(np.mean(valid_vals)) if valid_vals else None
    out: Dict[str, Any] = {
        "task_key": spec["task_key"],
        "display_name": spec["display_name"],
        "diagnostic_key": spec["diagnostic_key"],
        "diagnostic_name": spec["diagnostic_name"],
        "unit": spec["diagnostic_unit"],
        "direction": spec["diagnostic_direction"],
        "total_episodes": n_total,
        "valid_episodes": len(valid_vals),
        "success_rate_percent": float(np.mean([bool(r["success_once"]) for r in rows]) * 100.0),
        "success_once_rate_percent": float(np.mean([bool(r["success_once"]) for r in rows]) * 100.0),
        "success_at_end_percent": float(np.mean([bool(r["success_at_end"]) for r in rows]) * 100.0),
        "success_at_end_rate_percent": float(np.mean([bool(r["success_at_end"]) for r in rows]) * 100.0),
        "diagnostic_mean": mean_val,
    }
    if spec["task_key"] == "weight_sorting":
        entered = sum(1 for r in rows if r.get("zone_entered"))
        correct = sum(1 for r in rows if r.get("first_zone_correct") is True)
        wrong = sum(1 for r in rows if r.get("first_zone_correct") is False)
        out.update(
            entered_episodes=entered,
            no_entry_episodes=n_total - entered,
            correct_zone_episodes=correct,
            wrong_zone_episodes=wrong,
            entry_coverage_percent=float(entered / n_total * 100.0),
        )
    return out
