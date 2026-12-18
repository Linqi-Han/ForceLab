import sys as _sys
from pathlib import Path as _Path
_DC_DIR = _Path(__file__).resolve().parent
_REPO_ROOT = _DC_DIR.parents[1]
_UTILS_DIR = _DC_DIR / "utils"
for _p in (_REPO_ROOT, _REPO_ROOT / "ManiSkill", _UTILS_DIR):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
from collections import defaultdict
import json
from pathlib import Path
import h5py
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--raw-dir", type=Path, default=None)
    p.add_argument("--h5-dir", type=Path, default=None)
    p.add_argument(
        "--apply-route-phase",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Assign phase_id=2 to weighing holds & initial zone commit (stages 4, 6, 7) and 0 otherwise.",
    )
    args = p.parse_args()

    raw = args.raw_dir if args.raw_dir is not None else args.root / "raw/weight_sorting"
    summary = json.loads((raw / "dataset_summary.json").read_text())
    groups = defaultdict(list)
    for r in summary["episodes"]:
        groups[r["pair_group_id"]].append(r)
    strata = defaultdict(list)
    for group, rows in groups.items():
        strata[tuple(sorted(r["weight_index"] for r in rows))].append(group)
    rng = np.random.default_rng(653600)
    validation = []
    for i, (pair, ids) in enumerate(sorted(strata.items())):
        ids = np.array(sorted(ids))
        rng.shuffle(ids)
        n_val = (13 if i < 2 else 12) if len(ids) >= 125 else (max(1, round(0.1 * len(ids))) if len(ids) > 1 else 0)
        validation.extend(ids[:n_val].tolist())
    train = sorted(set(groups) - set(validation))
    validation = sorted(validation)

    h5_dirs = [args.h5_dir] if args.h5_dir is not None else [
        args.root / "h5_state18/weight_sorting",
        args.root / "h5_state26/weight_sorting",
    ]
    h5_primary = h5_dirs[0]
    h5meta = json.loads((h5_primary / "trajectory_rgb.json").read_text())
    raw_to_h5 = {int(r["original_episode_id"]): int(r["episode_id"]) for r in h5meta["episodes"]}
    if len(raw_to_h5) != len(summary["episodes"]):
        raise RuntimeError("H5/raw episode mapping is incomplete")

    splits = {}
    for name, ids in [("train", train), ("validation", validation)]:
        raw_ids = sorted(r["episode_id"] for g in ids for r in groups[g])
        splits[name] = {
            "pair_ids": ids,
            "raw_episode_ids_1based": raw_ids,
            "h5_episode_ids_0based": [raw_to_h5[i] for i in raw_ids],
            "h5_trajectory_names": [f"traj_{raw_to_h5[i]}" for i in raw_ids],
        }
    (args.root / "pair_splits.json").write_text(json.dumps(splits, indent=2) + "\n")

    windows = []
    stage_by_raw_id = {}
    for rows in groups.values():
        for r in rows:
            e = raw / "episodes" / f"episode_{r['episode_id']:06d}"
            stage = np.load(e / "observations/expert/stage_id.npy")
            stage_by_raw_id[int(r["episode_id"])] = stage
            windows.append(
                dict(
                    raw_episode_id=r["episode_id"],
                    h5_episode_id=raw_to_h5[r["episode_id"]],
                    h5_trajectory_name=f"traj_{raw_to_h5[r['episode_id']]}",
                    pair_id=r["pair_group_id"],
                    branch_step=r["branch_step"],
                    force_informative_observation_indices=np.flatnonzero(np.isin(stage, [4, 6, 7])).tolist(),
                    split="validation" if r["pair_group_id"] in validation else "train",
                )
            )
    (args.root / "decision_windows.json").write_text(
        json.dumps(
            dict(episodes=windows),
            indent=2,
        )
        + "\n"
    )

    for h5_dir in h5_dirs:
        h5_path = h5_dir / "trajectory_rgb.h5"
        path = h5_dir / "trajectory_rgb.json"
        if not path.is_file():
            continue
        doc = json.loads(path.read_text())
        route_counts = {"0": 0, "2": 0}
        if args.apply_route_phase and h5_path.is_file():
            with h5py.File(h5_path, "r+") as h5:
                for row in doc["episodes"]:
                    traj_id = int(row["episode_id"])
                    raw_id = int(row["original_episode_id"])
                    stage = stage_by_raw_id[raw_id]
                    phase = np.where(np.isin(stage, (4, 6, 7)), 2, 0).astype(np.int8)
                    target = h5[f"traj_{traj_id}/obs/extra/phase_id"]
                    if target.shape != phase.shape:
                        raise RuntimeError(f"route phase length mismatch in traj_{traj_id}")
                    target[...] = phase
                    row["phase_counts"] = {"0": int((phase == 0).sum()), "2": int((phase == 2).sum())}
                    route_counts["0"] += row["phase_counts"]["0"]
                    route_counts["2"] += row["phase_counts"]["2"]
            doc["metadata"].update(
                phase_labels={"0": "route_gate_closed", "2": "weighing_or_first_route"},
                force_gate_label_semantics="weight_sorting_weigh_route",
                force_gate_active_stage_ids=[4, 6, 7],
                route_phase_counts=route_counts,
            )
        doc["metadata"].update(
            sensor_spec=summary["sensor_spec"],
            action_semantics=summary["action_semantics"],
            grasp_model=summary["grasp_model"],
            peg_inertia=summary["peg_inertia"],
            finger_friction=summary["finger_friction"],
            pair_split_file="pair_splits.json",
            force_observation_kwargs=dict(
                force_torque_source="incoming_joint",
                force_substep_mean=True,
                zero_force_on_reset=True,
                force_window=16,
            ),
        )
        doc["env_info"]["env_kwargs"].update(
            servo_kp=summary["servo"]["kp"],
            servo_kd=summary["servo"]["kd"],
            servo_ki=summary["servo"]["ki"],
        )
        path.write_text(json.dumps(doc, indent=2) + "\n")
    print("PAIR_SPLITS_AND_SENSOR_METADATA_COMPLETE")


if __name__ == "__main__":
    main()
