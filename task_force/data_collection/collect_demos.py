from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Dict

FORCELAB_ROOT = Path(__file__).resolve().parents[2]
if str(FORCELAB_ROOT) not in sys.path:
    sys.path.insert(0, str(FORCELAB_ROOT))

from task_force.registry import FORCELAB_TASKS, resolve_task

COLLECTION_PIPELINES: Dict[str, Dict[str, str]] = {
    "can_uprighting": {
        "collector": "task_force/data_collection/collect_can_uprighting.py",
        "quota_design": "16 stratified hidden guiding-constraint cells, 1,000 successful trajectories",
    },
    "occluded_grasping": {
        "collector": "task_force/data_collection/collect_occluded_grasping.py",
        "quota_design": "8 hidden lateral wall-occluded strata, 1,000 successful trajectories",
    },
    "stamping": {
        "collector": "task_force/data_collection/collect_stamping.py",
        "quota_design": "4 causal force-feedback regimes (nominal, underforce, overforce, contact_loss) x 250 = 1,000 trajectories",
    },
    "weight_sorting": {
        "collector": "task_force/data_collection/collect_weight_sorting.py",
        "finalizer": "task_force/data_collection/finalize_weight_sorting.py",
        "quota_design": "500 matched light/heavy mass-variant scene pairs across {0.2, 0.4, 0.8, 1.0} kg = 1,000 trajectories; weigh-and-route phase phase_id=2 on stages {4,6,7}",
    },
    "cylindrical_peg_insertion": {
        "collector": "task_force/data_collection/collect_cylindrical_peg_insertion.py",
        "quota_design": "2D internal misaligned 3-ring precision sampling (0.5 mm radial clearance) with lateral reaction-force recovery, 1,000 trajectories",
    },
    "usb_insertion": {
        "collector": "task_force/data_collection/collect_usb_insertion.py",
        "quota_design": "8 directions x 2 offset radii x 2 seating depths = 32 compliant-carrier strata, 1,000 trajectories",
    },
    "planar_erasing": {
        "collector": "task_force/data_collection/collect_planar_erasing.py",
        "quota_design": "4 hidden support stiffness levels x 2 periodic sway phases, 1,000 force-controlled trajectories",
    },
    "curved_surface_erasing": {
        "collector": "task_force/data_collection/collect_curved_surface_erasing.py",
        "quota_design": "8 hidden pad compliance strata x 125 = 1,000 GPU-stain-verified curved-surface trajectories",
    },
}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="ForceLab demonstration collection and dataset conversion CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List the 8 ForceLab tasks and their data collection entrypoints")

    run_p = sub.add_parser("collect", help="Invoke a task's expert demonstration collector")
    run_p.add_argument("--task", required=True, help="ForceLab task name or key (e.g. occluded_grasping, stamping, can_uprighting)")
    run_p.add_argument("extra_args", nargs=argparse.REMAINDER, help="Arguments forwarded to the collector (after --)")

    mg_p = sub.add_parser("merge-h5", help="Merge per-episode H5 shards (episode_*.h5) into trajectory_rgb.h5 + trajectory_rgb.json")
    mg_p.add_argument("--input-dir", type=Path, required=True, help="Directory containing episode_*.h5 shards")
    mg_p.add_argument("--output-h5", type=Path, default=None, help="Target H5 path (defaults to <input-dir>/trajectory_rgb.h5)")
    mg_p.add_argument("--task", type=str, default=None, help="Optional ForceLab task key or env_id")
    mg_p.add_argument("--overwrite", action="store_true", help="Overwrite existing trajectory_rgb.{h5,json}")

    gr_p = sub.add_parser("convert-gr00t", help="Convert 18D H5 dataset(s) to GR00T N1.7 LeRobot v2 + force view")
    gr_p.add_argument("--tasks", nargs="+", default=[t["task_key"] for t in FORCELAB_TASKS])
    gr_p.add_argument("--source-root", type=Path, required=True, help="Parent directory containing <task_key>/trajectory_rgb.h5")
    gr_p.add_argument("--output-root", type=Path, required=True, help="Output root for GR00T base dataset")
    gr_p.add_argument("--force-output-root", type=Path, default=None, help="Optional output root for non-mutating 6D causal force view")

    args = parser.parse_args(argv)
    if args.command == "list":
        rows = []
        for t in FORCELAB_TASKS:
            k = t["task_key"]
            rows.append({
                "index": t["index"],
                "display_name": t["display_name"],
                "category": t["category"],
                "task_key": k,
                "env_id": t["env_id"],
                "phase_annotation_rule": t["phase_annotation_rule"],
                **COLLECTION_PIPELINES[k],
            })
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return

    if args.command == "merge-h5":
        from task_force.data_collection.convert_to_h5 import merge_h5_shards
        env_id = resolve_task(args.task)["env_id"] if args.task else None
        out_h5 = args.output_h5 or (args.input_dir / "trajectory_rgb.h5")
        merge_h5_shards(args.input_dir, out_h5, out_h5.with_suffix(".json"), env_id=env_id, overwrite=args.overwrite)
        return

    if args.command == "collect":
        spec = resolve_task(args.task)
        script = FORCELAB_ROOT / COLLECTION_PIPELINES[spec["task_key"]]["collector"]
        forwarded = list(args.extra_args)
        if forwarded and forwarded[0] == "--":
            forwarded = forwarded[1:]
        cmd = [sys.executable, str(script), *forwarded]
        print("EXEC:", " ".join(cmd), flush=True)
        raise SystemExit(subprocess.call(cmd, cwd=FORCELAB_ROOT))

    if args.command == "convert-gr00t":
        canonical_tasks = [resolve_task(t)["task_key"] for t in args.tasks]
        conv = FORCELAB_ROOT / "Isaac-GR00T/examples/ForceLab/convert_h5_to_gr00t.py"
        cmd = [
            sys.executable,
            str(conv),
            "--tasks",
            *canonical_tasks,
            "--source-root",
            str(args.source_root.resolve()),
            "--output-root",
            str(args.output_root.resolve()),
        ]
        if args.force_output_root is not None:
            cmd += ["--force-view-root", str(args.force_output_root.resolve())]
        rc = subprocess.call(cmd, cwd=FORCELAB_ROOT / "Isaac-GR00T")
        if rc != 0:
            raise SystemExit(rc)


if __name__ == "__main__":
    main()
