# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel_torch.attention_keys import canonicalize_attention_key
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf, canonicalize_container_key


def checkpoint_key(name):
    if name.startswith("model.language_model.model."):
        name = "model.language_model." + name.removeprefix("model.language_model.model.")
    elif name == "model.language_model.lm_head.weight":
        return "lm_head.weight"
    elif name.startswith(("model.vision_projector.", "model.projector.")):
        name = "model.modality_projector." + name.split(".", 2)[-1]
    elif name.startswith("model.vision_model."):
        name = "model.vision_tower." + name.removeprefix("model.vision_model.")
        if name.startswith("model.vision_tower.blocks."):
            name = (name.replace(".norm1.", ".input_layernorm.")
                    .replace(".norm2.", ".post_attention_layernorm.")
                    .replace(".attn.qkv.", ".self_attn.fused_qkv.")
                    .replace(".attn.proj.", ".self_attn.proj."))
    # Both towers use dense MLP gates, including in native exports.
    return canonicalize_checkpoint_leaf(canonicalize_attention_key(canonicalize_container_key(name)))
