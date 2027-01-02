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
    "norm2": "post_attn_layernorm",
    "mlp.fc1": "mlp.up",
    "mlp.fc2": "mlp.down",
}


def checkpoint_key(name):
    name = name.removeprefix("vjepa2.")
    if name.startswith("pooler."):
        name = name.replace("pooler.self_attention_layers.", "pooler.layers.")
        name = name.replace("pooler.cross_attention_layer.", "pooler.")
        name = name.replace(".layer_norm1.", ".input_layernorm.").replace(".layer_norm2.", ".post_attn_layernorm.")
        name = name.replace(".mlp.fc1.", ".mlp.up.").replace(".mlp.fc2.", ".mlp.down.")
        return name.replace("_proj.", ".")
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
