# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve the vision and text checkpoint owners of the released composite."""

from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key


def checkpoint_key(key: str) -> str:
    if key.startswith("model.vision_model."):
        aliases = {
            "layer_norm1": "input_layernorm",
            "layer_norm2": "post_attention_layernorm",
            "post_layernorm": "final_layernorm",
            "fc1": "up",
            "fc2": "down",
        }
        key = ".".join(aliases.get(part, part) for part in key.split("."))
    return canonicalize_checkpoint_key(key)
