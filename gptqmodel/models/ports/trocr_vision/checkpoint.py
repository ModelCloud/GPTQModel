# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Map released ViT and TrOCR tensor names to their native owners."""

from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key


_VISION_TENSORS = {
    "encoder.embeddings.cls_token": "encoder.patch_embedding.class_embedding",
    "encoder.embeddings.position_embeddings": "encoder.patch_embedding.position_embedding",
    "encoder.embeddings.patch_embeddings.projection.weight": "encoder.patch_embedding.proj.weight",
    "encoder.embeddings.patch_embeddings.projection.bias": "encoder.patch_embedding.proj.bias",
    "encoder.layernorm.weight": "encoder.final_layernorm.weight",
    "encoder.layernorm.bias": "encoder.final_layernorm.bias",
}
_VISION_SLOTS = {
    "attention.attention.query": "self_attn.q",
    "attention.attention.key": "self_attn.k",
    "attention.attention.value": "self_attn.v",
    "attention.output.dense": "self_attn.out",
    "attention.q_proj": "self_attn.q",
    "attention.k_proj": "self_attn.k",
    "attention.v_proj": "self_attn.v",
    "attention.o_proj": "self_attn.out",
    "layernorm_before": "input_layernorm",
    "layernorm_after": "post_attention_layernorm",
    "intermediate.dense": "mlp.up",
    "output.dense": "mlp.down",
    "mlp.fc1": "mlp.up",
    "mlp.fc2": "mlp.down",
}


def checkpoint_key(name):
    if name.startswith("enc_to_dec_proj."):
        return "encoder_projection." + name.removeprefix("enc_to_dec_proj.")
    if name in _VISION_TENSORS:
        return _VISION_TENSORS[name]
    for prefix in ("encoder.encoder.layer.", "encoder.layers."):
        if name.startswith(prefix):
            index, _, slot = name.removeprefix(prefix).partition(".")
            module, _, leaf = slot.rpartition(".")
            if module in _VISION_SLOTS:
                return f"encoder.encoder.layers.{index}.{_VISION_SLOTS[module]}.{leaf}"
    if name.startswith("decoder."):
        return canonicalize_checkpoint_key(name)
    return name
