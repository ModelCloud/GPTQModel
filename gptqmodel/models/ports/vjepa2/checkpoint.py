# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

_ALIASES = {
    "encoder.embeddings.patch_embeddings.proj": "embedder.patch_embedding",
    "encoder.layernorm": "final_layernorm",
    "predictor.embeddings.predictor_embeddings": "predictor.input_projection",
    "predictor.layernorm": "predictor.final_layernorm",
    "predictor.proj": "predictor.prediction",
}
_LAYER = {
    "attention.query": "self_attn.q",
    "attention.key": "self_attn.k",
    "attention.value": "self_attn.v",
    "attention.proj": "self_attn.out",
    "norm1": "input_layernorm",
    "norm2": "post_attention_layernorm",
    "mlp.fc1": "mlp.up",
    "mlp.fc2": "mlp.down",
}


def checkpoint_key(name):
    if name == "predictor.embeddings.mask_tokens":
        return "predictor.mask_embedding"
    owner, dot, leaf = name.rpartition(".")
    if owner.startswith(("encoder.layer.", "predictor.layer.")):
        stack, _, index, module = owner.split(".", 3)
        return f"{stack}.layers.{index}.{_LAYER.get(module, module)}.{leaf}"
    return _ALIASES.get(owner, owner) + dot + leaf


def normalize_checkpoint_state(state):
    normalized = {}
    for source, tensor in state.items():
        owner = checkpoint_key(source)
        if owner in normalized:
            raise ValueError(f"Multiple V-JEPA 2 tensors resolve to {owner!r}")
        normalized[owner] = tensor
    return normalized
