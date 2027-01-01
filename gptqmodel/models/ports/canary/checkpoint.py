# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve published parameter names onto the native Canary graph."""

from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key


def checkpoint_key(name):
    parts = name.split(".")
    if parts[0] == "proj_out":
        parts[0] = "lm_head"
    decoder = 1 if parts[0] == "model" else 0
    if len(parts) > decoder + 1 and parts[decoder] == "decoder":
        component = decoder + 1
        if parts[component] == "norm":
            parts[component] = "final_layernorm"
        elif parts[component] == "layers" and len(parts) > component + 3:
            owner = component + 2
            if parts[owner] in ("post_attention_layernorm", "post_attn_layernorm"):
                parts[owner] = "cross_attn_layer_norm"
            elif parts[owner] == "final_layernorm":
                parts[owner] = "pre_mlp_layernorm"
    return canonicalize_checkpoint_key(".".join(parts))


def normalize_checkpoint_state_dict(state_dict):
    """Resolve released keys before native pretrained entry points load tensors."""
    tensors = {}
    for name, tensor in state_dict.items():
        canonical = checkpoint_key(name)
        if canonical == name or canonical not in state_dict:
            tensors[canonical] = tensor
    return tensors
