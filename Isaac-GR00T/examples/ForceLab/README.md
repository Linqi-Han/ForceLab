# ForceLab on GR00T N1.7

Official GR00T N1.7 dataset conversion, causal force view construction, training, and closed-loop simulation evaluation for the 8 ForceLab tasks.

## 1. Dataset Conversion & Force View Construction

```bash
cd Isaac-GR00T

python examples/ForceLab/convert_h5_to_gr00t.py \
    --source-root /path/to/h5_datasets \
    --output-root /path/to/gr00t_datasets \
    --force-view-root /path/to/gr00t_force_views
```

## 2. Training (`no_force` & `multi_step_moe`)

```bash
python examples/ForceLab/train_only.py \
    --data-root /path/to/gr00t_datasets \
    --force-data-root /path/to/gr00t_force_views \
    --model-path /path/to/GR00T-N1.7 \
    --output-root /path/to/gr00t_runs \
    --variants no_force multi_step_moe
```

## 3. Closed-Loop Evaluation

```bash
python examples/ForceLab/run_evaluation.py \
    --checkpoint /path/to/gr00t_runs/occluded_grasping/multi_step_moe/checkpoint-30000 \
    --task occluded_grasping \
    --architecture multi_step_moe \
    --data-root /path/to/gr00t_force_views \
    --output-dir /path/to/gr00t_eval/occluded_grasping_moe
```
