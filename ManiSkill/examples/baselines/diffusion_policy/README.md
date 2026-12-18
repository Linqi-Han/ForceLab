# ForceLab Diffusion Policy Baseline

Official Diffusion Policy (vision-action) training and closed-loop evaluation pipeline for the 8 **ForceLab** manipulation tasks ($224 \times 224 \times 3$ RGB, 18-D joint position/velocity state, 6-D TCP wrist wrench history, and 7-D `pd_ee_delta_pose` actions at 20 Hz).

## 1. Training

Run from the `ForceLab` repository root:

```bash
export PYTHONPATH=$(pwd):$(pwd)/ManiSkill:$(pwd)/ManiSkill/examples/baselines/diffusion_policy

python ManiSkill/examples/baselines/diffusion_policy/train_rgb_force_ablation.py \
    --env-id OccludedGrasping \
    --force-config multi_step_moe \
    --use-task-hyperparams \
    --demo-path /path/to/occluded_grasping/trajectory_rgb.h5
```

## 2. Closed-Loop Evaluation

Evaluates a trained checkpoint across 5 random seeds $\times$ 20 episodes = 100 episodes and computes task success rates alongside the task-specific Contact-Process Diagnostic:

```bash
python ManiSkill/examples/baselines/diffusion_policy/evaluate_dp_forcelab.py \
    --checkpoint /path/to/checkpoints/100000.pt \
    --task occluded_grasping \
    --output-dir /path/to/eval_out
```
