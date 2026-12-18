# ForceLab: A Benchmark for Exploring Force Integration in Contact-Rich Manipulation

[Paper (arXiv:2612.28978)](https://arxiv.org/abs/2612.28978) | [Datasets (Coming Soon)](#)

Official benchmark codebase for **ForceLab**, providing the **8 contact-rich manipulation environments**, **expert demonstration collection pipeline**, **Diffusion Policy (VA)** and **GR00T N1.7 (VLA)** training and evaluation pipelines, and **8 task-specific Contact-Process Diagnostics**.

---

## 1. Directory Layout

```text
ForceLab/
├── LICENSE                                # Apache-2.0 License (ForceLab original code)
├── NOTICE                                 # Attribution & layered license notice
├── THIRD_PARTY_LICENSES.md                # Third-party MIT/BSD/CC-BY-NC/NVIDIA license summary
├── README.md                              # Benchmark overview & quickstart
├── configs/
│   ├── tasks_8.json                       # Task specifications, frequencies, horizons & diagnostics
│   ├── dp_configs.json                    # Diffusion Policy shared protocol & per-task configs
│   └── gr00t_configs.json                 # GR00T N1.7 shared protocol & per-task configs
├── task_force/
│   ├── __init__.py / registry.py          # Unified task registry & register_all_forcelab_tasks()
│   ├── envs/                              # Shared tabletop base scene + 8 task environments
│   │   ├── base_env.py                    # Shared Franka Panda tabletop base environment
│   │   ├── can_uprighting.py              # CanUprighting (CanUprightingEnv)
│   │   ├── occluded_grasping.py           # OccludedGrasping (OccludedGraspingEnv)
│   │   ├── stamping.py                    # Stamping (StampingEnv)
│   │   ├── weight_sorting.py              # WeightSorting (WeightSortingEnv)
│   │   ├── cylindrical_peg_insertion.py   # CylindricalPegInsertion (CylindricalPegInsertionEnv)
│   │   ├── usb_insertion.py               # USBInsertion (USBInsertionEnv)
│   │   ├── planar_erasing.py              # PlanarErasing (PlanarErasingEnv)
│   │   └── curved_surface_erasing.py      # CurvedSurfaceErasing (CurvedSurfaceErasingEnv)
│   ├── assets/                            # 3D meshes and surface textures
│   ├── data_collection/
│   │   ├── README.md                      # Expert collection & phase-annotation guide
│   │   ├── collect_demos.py               # Unified CLI for expert collection & dataset conversion
│   │   ├── collect_<task_key>.py          # Per-task expert demonstration collectors
│   │   ├── finalize_weight_sorting.py     # Weight Sorting phase-label & split finalizer
│   │   ├── convert_to_h5.py               # Raw trajectory shard -> 18-D H5 converter
│   │   └── utils/                         # Shared wrench recorder & planning utilities
│   └── evaluation/
│       ├── diagnostics.py                 # Contact-Process Diagnostics & task success aggregation
│       └── telemetry.py                   # 20 Hz control + PhysX substep contact telemetry wrapper
├── ManiSkill/
│   ├── mani_skill/                        # ManiSkill simulation core
│   └── examples/baselines/diffusion_policy/
│       ├── train_rgb_force_ablation.py    # Diffusion Policy trainer (5 architectures + single/multi force modes)
│       ├── evaluate_dp_forcelab.py        # Multi-seed closed-loop Diffusion Policy evaluator
│       └── diffusion_policy/force/        # Force encoders, TokenSparseMoEFusion, wrappers, H5 dataset loader
└── Isaac-GR00T/
    ├── gr00t/                             # GR00T N1.7 model & ForceMoEEncoder
    └── examples/ForceLab/
        ├── task_specs.py                  # Task specifications, language instructions & execution horizons
        ├── forcelab_config.py             # GR00T N1.7 no-force modality config
        ├── forcelab_force_config.py       # GR00T N1.7 6-D causal force modality config
        ├── convert_h5_to_gr00t.py         # 18-D H5 -> LeRobot v2 converter & 6-D causal force view builder
        ├── train_only.py                  # GR00T N1.7 training entrypoint (no_force / multi_step_moe)
        ├── run_evaluation.py              # Closed-loop evaluation launcher
        └── eval_forcelab_gr00t.py         # Closed-loop ZMQ simulation evaluator
```

---

## 2. Benchmark Tasks

| Task | Category | `task_key` | Gym `env_id` | Ctrl / Sim (Hz) | Horizon | Contact-Process Diagnostic |
|---|---|---|---|---|---|---|
| **Can Uprighting** | Stable Holding | `can_uprighting` | `CanUprighting` | 20 / 200 | 420 | Safe lifting rate (%) |
| **Occluded Grasping** | Contact Sensing and Regulation | `occluded_grasping` | `OccludedGrasping` | 20 / 200 | 400 | Grasp-and-lift rate (%) |
| **Stamping** | Contact Sensing and Regulation | `stamping` | `Stamping` | 20 / 100 | 240 | Stamping completion (%) |
| **Weight Sorting** | Contact Sensing and Regulation | `weight_sorting` | `WeightSorting` | 20 / 200 | 340 | Zone selection accuracy (%) |
| **Cylindrical Peg Insertion** | Constrained Assembly | `cylindrical_peg_insertion` | `CylindricalPegInsertion` | 20 / 200 | 240 | Constrained-ring progress (%) |
| **USB Insertion** | Constrained Assembly | `usb_insertion` | `USBInsertion` | 20 / 400 | 320 | Maximum insertion depth (mm) |
| **Planar Erasing** | Sustained Sliding Contact | `planar_erasing` | `PlanarErasing` | 20 / 200 | 300 | Damage rate (%) |
| **Curved-Surface Erasing** | Sustained Sliding Contact | `curved_surface_erasing` | `CurvedSurfaceErasing` | 20 / 200 | 300 | Safe erasing fraction (%) |

---

## 3. Quickstart

### Expert Demonstration Collection
```bash
export PYTHONPATH=$(pwd):$(pwd)/ManiSkill
python -m task_force.data_collection.collect_demos list
python -m task_force.data_collection.collect_demos collect --task occluded_grasping -- --help
python -m task_force.data_collection.collect_demos merge-h5 --task can_uprighting --input-dir /path/to/episode_shards
```

### Diffusion Policy (VA) Training & Evaluation
Supported `--force-config` presets: `no_force`, `mlp_encoding`, `temporal_encoding`, `contact_gating`, `single_step_moe`, `multi_step_moe`.

```bash
export PYTHONPATH=$(pwd):$(pwd)/ManiSkill:$(pwd)/ManiSkill/examples/baselines/diffusion_policy

python ManiSkill/examples/baselines/diffusion_policy/train_rgb_force_ablation.py \
    --env-id OccludedGrasping \
    --force-config multi_step_moe \
    --use-task-hyperparams \
    --demo-path /path/to/occluded_grasping/trajectory_rgb.h5

python ManiSkill/examples/baselines/diffusion_policy/evaluate_dp_forcelab.py \
    --checkpoint /path/to/checkpoints/100000.pt \
    --task occluded_grasping \
    --output-dir /path/to/eval_out
```

### GR00T N1.7 (VLA) Training & Evaluation
```bash
cd Isaac-GR00T

python examples/ForceLab/convert_h5_to_gr00t.py \
    --source-root /path/to/h5_datasets \
    --output-root /path/to/gr00t_datasets \
    --force-view-root /path/to/gr00t_force_views

python examples/ForceLab/train_only.py \
    --data-root /path/to/gr00t_datasets \
    --force-data-root /path/to/gr00t_force_views \
    --model-path /path/to/GR00T-N1.7 \
    --output-root /path/to/gr00t_runs \
    --variants no_force multi_step_moe

python examples/ForceLab/run_evaluation.py \
    --checkpoint /path/to/gr00t_runs/occluded_grasping/multi_step_moe/checkpoint-30000 \
    --task occluded_grasping \
    --architecture multi_step_moe \
    --data-root /path/to/gr00t_force_views \
    --output-dir /path/to/gr00t_eval/occluded_grasping_moe
```

---

## 4. License & Acknowledgements

ForceLab's original code is released under the **Apache-2.0 License** (see [`LICENSE`](LICENSE)). Because this repository includes vendored/modified third-party components and assets, different layers remain under their respective upstream licenses (see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) and [`NOTICE`](NOTICE) for full details):

- **[ManiSkill](https://github.com/haosulab/ManiSkill)** — Simulation code is licensed under **Apache-2.0** (with third-party **BSD-3-Clause** / **MIT** components noted in [`ManiSkill/LICENSE-3RD-PARTY`](ManiSkill/LICENSE-3RD-PARTY)); **bundled ManiSkill assets under `ManiSkill/mani_skill/assets/` are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (Non-Commercial)** (see [`ManiSkill/README.md`](ManiSkill/README.md)).
- **[Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T)** — Codebase is licensed under **Apache-2.0** (see [`Isaac-GR00T/LICENSE`](Isaac-GR00T/LICENSE) and [`Isaac-GR00T/ATTRIBUTIONS.md`](Isaac-GR00T/ATTRIBUTIONS.md); all modified files carry Apache-2.0 §4(b) modification notices). Pretrained **GR00T N1.7 model weights** (downloaded separately, not bundled) are governed by the **[NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)**, and `nvidia/Cosmos-Reason2-2B` requires accepting gated access terms on Hugging Face.
- **[Diffusion Policy](https://github.com/real-stanford/diffusion_policy)** (MIT License) and **[maskrcnn-benchmark](https://github.com/facebookresearch/maskrcnn-benchmark)** (MIT License) — `ConditionalUnet1D` / `ForceConditionalUnet1D` and `IterationBasedBatchSampler` retain their upstream MIT copyright notices and license texts in [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

---

## 5. Citation

If you find ForceLab useful in your research, please cite our paper:

```bibtex
@article{han2026forcelab,
  title={ForceLab: A Benchmark for Exploring Force Integration in Contact-Rich Manipulation},
  author={Linqi Han and Yifu Yuan and Yaoting Huang and Shuoheng Zhang and Xianze Yao and Jiarui He and Chengwen Li and Pengyi Li and Hongyao Tang and Yan Zheng and Jianye Hao},
  journal={arXiv preprint arXiv:2612.28978},
  year={2026}
}
```
