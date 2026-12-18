# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional PEFT LoRA confined to the action DiT; the VLM is untouched.

The enclosing GR00T checkpoint saves all weights (including adapters and full
projectors), so inference does not depend on a separate adapter directory.
"""

import torch.nn as nn


LORA_FIELDS = ("use_action_lora", "action_lora_rank", "action_lora_alpha", "action_lora_dropout")


def apply_action_lora(dit, config):
    from peft import LoraConfig, PeftModel, get_peft_model

    if isinstance(dit, PeftModel):
        raise ValueError("Action LoRA was already installed")
    if not config.tune_diffusion_model:
        raise ValueError("Action LoRA requires tune_diffusion_model=True")
    rank, alpha, dropout = (
        config.action_lora_rank,
        config.action_lora_alpha,
        config.action_lora_dropout,
    )
    if rank < 1 or alpha <= 0 or not 0 <= dropout < 1:
        raise ValueError("Invalid action LoRA rank/alpha/dropout")
    targets = [name for name, module in dit.named_modules() if isinstance(module, nn.Linear)]
    if not targets:
        raise ValueError("No action DiT Linear modules found")
    result = get_peft_model(
        dit,
        LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=targets,
            bias="none",
            init_lora_weights=True,
        ),
    )
    trainable = [name for name, p in result.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in name for name in trainable):
        raise RuntimeError("Action DiT must train only LoRA parameters")
    return result
