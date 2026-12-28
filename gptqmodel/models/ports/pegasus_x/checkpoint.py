# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve released Pegasus-X weight names at the checkpoint boundary."""

from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key


_COMPONENTS = {
    "embed_global": "global_embedding",
    "encoder_attn_layer_norm": "cross_attn_layer_norm",
    "final_layer_norm": "pre_mlp_layernorm",
    "global_self_attn_layer_norm": "global_input_layernorm",
    "layer_norm": "final_layernorm",
    "self_attn_layer_norm": "input_layernorm",
    "fc1": "mlp.up",
    "fc2": "mlp.down",
}


def checkpoint_key(name):
    return canonicalize_checkpoint_key(".".join(_COMPONENTS.get(part, part) for part in name.split(".")))


def normalize_checkpoint_state(state_dict):
    result = {}
    for name, tensor in state_dict.items():
        target = checkpoint_key(name)
        if target in result:
            raise ValueError(f"Multiple checkpoint tensors resolve to Pegasus-X weight {target!r}")
        result[target] = tensor
    return result
