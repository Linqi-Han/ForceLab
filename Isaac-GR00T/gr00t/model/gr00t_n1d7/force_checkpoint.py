# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strict checkpoint validation for the optional force extension."""

import logging

from gr00t.configs.force_config import FORCE_ARCHITECTURE_FIELDS


FORCE_PREFIX = "action_head.force_encoder."


def validate_force_resume_config(requested, saved, *, context="resume"):
    """Resuming optimizer state cannot add/remove or reshape the force branch."""
    if getattr(requested, "state_history_length", 1) != getattr(saved, "state_history_length", 1):
        raise ValueError(f"Cannot {context} with a changed state_history_length")
    requested_force = getattr(requested, "use_force_tokens", False)
    saved_force = getattr(saved, "use_force_tokens", False)
    if requested_force != saved_force:
        raise ValueError(
            f"Cannot {context} across force/no-force architectures. Start a new output "
            "directory and use the old checkpoint as --base-model-path instead."
        )
    if requested_force:
        for key in FORCE_ARCHITECTURE_FIELDS:
            if getattr(
                requested, key, "prefix" if key == "force_fusion_architecture" else None
            ) != getattr(saved, key, "prefix" if key == "force_fusion_architecture" else None):
                raise ValueError(
                    f"Cannot {context} with a changed {key}: "
                    f"requested={getattr(requested, key, None)!r}, checkpoint={getattr(saved, key, None)!r}."
                )


def validate_force_checkpoint_loading(model, loading_info, *, allow_new_force_encoder=False):
    """Permit ONLY a complete, new force encoder when adapting a no-force base.

    A checkpoint which already declares force support must never silently
    initialize missing force tensors. Inference always uses the strict mode.
    """
    missing = set(loading_info.get("missing_keys", []))
    expected_new = {key for key in model.state_dict() if key.startswith(FORCE_PREFIX)}
    initialize_force = allow_new_force_encoder and bool(expected_new) and missing == expected_new
    problems = {
        key: loading_info[key]
        for key in ("unexpected_keys", "mismatched_keys", "error_msgs")
        if loading_info.get(key)
    }
    if missing and not initialize_force:
        problems["missing_keys"] = sorted(missing)
    # A no-force source must actually lack the entire new branch, not supply
    # undeclared or partial weights while advertising a no-force architecture.
    if allow_new_force_encoder and not initialize_force:
        problems["new_force_encoder"] = (
            "Expected exactly the complete new force encoder to be missing"
        )
    if problems:
        raise RuntimeError(f"Force checkpoint weight validation failed: {problems}")
    if initialize_force:
        # HF's no_init_weights/meta loading path may skip ordinary constructors.
        # Explicitly initialize this small NEW module, never the pretrained model.
        model.action_head.force_encoder.reset_parameters()
        logging.info("Initialized new force encoder; all existing checkpoint tensors validated")
