# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate released LightOnOCR tensor paths to the shared runtime geometry."""


def checkpoint_key(name):
    if name.startswith("model.vision_encoder."):
        name = "model.vision_tower." + name.removeprefix("model.vision_encoder.")
        name = name.replace(".attention.", ".self_attn.").replace(".feed_forward.", ".mlp.")
    elif name.startswith("model.vision_projection."):
        return "model.multi_modal_projector." + name.removeprefix("model.vision_projection.")
    elif not name.startswith("model.language_model."):
        return name
    leaves = {
        "embed_tokens": "token_embedding", "q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "out",
        "gate_proj": "gate", "up_proj": "up", "down_proj": "down",
    }
    return ".".join(leaves.get(part, part) for part in name.split("."))
