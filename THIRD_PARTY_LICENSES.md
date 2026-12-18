# Third-Party Licenses and Attributions

ForceLab's original code (`task_force/`, `configs/`, ForceLab force-integration and evaluation modules under `ManiSkill/examples/baselines/diffusion_policy/` (`diffusion_policy/force/` and `evaluate_dp_forcelab.py`), `Isaac-GR00T/examples/ForceLab/`, and ForceLab-authored modules under `Isaac-GR00T/gr00t/`) is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

This repository also includes modified or vendored third-party components and assets that remain subject to their respective upstream licenses summarized below.

---

## 1. Layered License Summary

| Component / Path | Upstream Project | License | Notes |
|---|---|---|---|
| ForceLab original code (`task_force/`, `configs/`, `diffusion_policy/force/`, `evaluate_dp_forcelab.py`, `Isaac-GR00T/examples/ForceLab/`, ForceLab modules in `Isaac-GR00T/gr00t/`) | ForceLab Authors | **Apache-2.0** | See [`LICENSE`](LICENSE). |
| `ManiSkill/` simulation code | [haosulab/ManiSkill](https://github.com/haosulab/ManiSkill) | **Apache-2.0** (plus third-party **BSD-3-Clause** / **MIT** components) | See [`ManiSkill/LICENSE`](ManiSkill/LICENSE) and [`ManiSkill/LICENSE-3RD-PARTY`](ManiSkill/LICENSE-3RD-PARTY). |
| `ManiSkill/` bundled assets (e.g., `ManiSkill/mani_skill/assets/`) | [haosulab/ManiSkill](https://github.com/haosulab/ManiSkill) | **CC BY-NC 4.0** (Non-Commercial) | See [`ManiSkill/README.md`](ManiSkill/README.md). **Not** covered by Apache-2.0; non-commercial terms apply to bundled ManiSkill assets. |
| `Isaac-GR00T/` codebase | [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) | **Apache-2.0** | See [`Isaac-GR00T/LICENSE`](Isaac-GR00T/LICENSE) and [`Isaac-GR00T/ATTRIBUTIONS.md`](Isaac-GR00T/ATTRIBUTIONS.md). Modified files carry Apache-2.0 §4(b) notices. |
| GR00T N1.7 pretrained model weights & `nvidia/Cosmos-Reason2-2B` (downloaded externally, not bundled) | NVIDIA | **NVIDIA Open Model License** | Model weights are governed by the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/), not Apache-2.0; `nvidia/Cosmos-Reason2-2B` requires accepting gated access terms on Hugging Face. |
| `ConditionalUnet1D` (`conditional_unet1d.py`) and derived `ForceConditionalUnet1D` (`force/models.py`) | [real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy) | **MIT License** | Copyright notice and full MIT license text reproduced below. |
| `IterationBasedBatchSampler` (`diffusion_policy/utils.py`) | [facebookresearch/maskrcnn-benchmark](https://github.com/facebookresearch/maskrcnn-benchmark) | **MIT License** | Copyright notice and full MIT license text reproduced below. |

---

## 2. Apache-2.0 §4(b) Modification Summary

### Modifications to `Isaac-GR00T`
The following upstream NVIDIA `Isaac-GR00T` files were modified by ForceLab Authors (2026) to add causal force-token encoding, cross-modal force MoE fusion, action-DiT LoRA, multi-frame observation history, loss masking / recovery weighting, and ForceLab evaluation support (each file carries an in-file modification notice):

- `Isaac-GR00T/gr00t/configs/finetune_config.py`
- `Isaac-GR00T/gr00t/configs/model/gr00t_n1d7.py`
- `Isaac-GR00T/gr00t/data/dataset/lerobot_episode_loader.py`
- `Isaac-GR00T/gr00t/data/dataset/sharded_single_step_dataset.py`
- `Isaac-GR00T/gr00t/data/state_action/state_action_processor.py`
- `Isaac-GR00T/gr00t/data/types.py`
- `Isaac-GR00T/gr00t/eval/_horizon_contract.py`
- `Isaac-GR00T/gr00t/eval/run_gr00t_server.py`
- `Isaac-GR00T/gr00t/experiment/launch_finetune.py`
- `Isaac-GR00T/gr00t/experiment/trainer.py`
- `Isaac-GR00T/gr00t/model/gr00t_n1d7/gr00t_n1d7.py`
- `Isaac-GR00T/gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py`
- `Isaac-GR00T/gr00t/model/gr00t_n1d7/setup.py`
- `Isaac-GR00T/gr00t/model/modules/qwen3_backbone.py`
- `Isaac-GR00T/gr00t/policy/gr00t_policy.py`
- `Isaac-GR00T/gr00t/policy/server_client.py`
- `Isaac-GR00T/tests/gr00t/eval/test_horizon_contract.py`
- `Isaac-GR00T/tests/gr00t/policy/test_gr00t_policy.py`

### Modifications to `ManiSkill`
- `ManiSkill/examples/baselines/diffusion_policy/README.md`: documents ForceLab Diffusion Policy training and evaluation usage.
- `ManiSkill/examples/baselines/diffusion_policy/train_rgb_force_ablation.py`: adapts ManiSkill's Diffusion Policy trainer for ForceLab wrench integration architectures and multi-seed evaluation.
- `ManiSkill/examples/baselines/diffusion_policy/diffusion_policy/evaluate_multiseed.py`: adapts ManiSkill's evaluation loop with isolated RNG streams.
- `ManiSkill/examples/baselines/diffusion_policy/diffusion_policy/make_env.py`: passes lane offset/count metadata to ForceLab evaluation wrappers.
- `ManiSkill/examples/baselines/diffusion_policy/diffusion_policy/utils.py`: adds ForceLab baseline identity logging and removes debug breakpoints.
- `task_force/envs/{base_env,can_uprighting,cylindrical_peg_insertion,occluded_grasping,stamping,weight_sorting,usb_insertion,planar_erasing,curved_surface_erasing}.py` and `task_force/data_collection/utils/planning_pd_ee_delta_pose.py`: adapt ManiSkill Panda/scene/controller utilities under Apache-2.0.

---

## 3. Third-Party MIT License Texts

### Diffusion Policy (`real-stanford/diffusion_policy`)
Applies to `ManiSkill/examples/baselines/diffusion_policy/diffusion_policy/conditional_unet1d.py` and the `ForceConditionalUnet1D` architecture adapted in `ManiSkill/examples/baselines/diffusion_policy/diffusion_policy/force/models.py`.

```text
MIT License

Copyright (c) 2023 Columbia Artificial Intelligence and Robotics Lab (Cheng Chi et al.)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### maskrcnn-benchmark (`facebookresearch/maskrcnn-benchmark`)
Applies to `IterationBasedBatchSampler` in `ManiSkill/examples/baselines/diffusion_policy/diffusion_policy/utils.py`.

```text
MIT License

Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
