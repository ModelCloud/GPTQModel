# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Released DeepSeek-VL Hybrid keys resolved to their native tensor owners."""

_SAM_ENCODER = "high_res_vision_model.vision_encoder."
_VISION_MODEL = "vision_model."
_LAYER_NORMS = {"layer_norm1": "input_layernorm", "layer_norm2": "post_attention_layernorm"}
_DECODER_LEAVES = {
    "self_attn.q_proj": "self_attn.q", "self_attn.k_proj": "self_attn.k",
    "self_attn.v_proj": "self_attn.v", "self_attn.o_proj": "self_attn.out",
    "mlp.gate_proj": "mlp.gate", "mlp.up_proj": "mlp.up", "mlp.down_proj": "mlp.down",
}
_SIGLIP_LEAVES = {
    **_DECODER_LEAVES, **_LAYER_NORMS,
    "self_attn.out_proj": "self_attn.out",
    "mlp.fc1": "mlp.up", "mlp.fc2": "mlp.down",
    "post_layernorm": "final_layernorm",
}
_SAM_LEAVES = {
    **_LAYER_NORMS,
    "attn.proj": "self_attn.proj", "attn.qkv": "self_attn.fused_qkv", "attn": "self_attn",
}


def _resolve_leaf(name, aliases):
    path, _, parameter = name.rpartition(".")
    for source, target in aliases.items():
        if path == source or path.endswith("." + source):
            return f"{path[:-len(source)]}{target}.{parameter}"
    return name


def checkpoint_key(name):
    prefix = "model." if name.startswith("model.") else ""
    path = name.removeprefix(prefix)
    if path.startswith(_SAM_ENCODER):
        local = _resolve_leaf(path.removeprefix(_SAM_ENCODER), _SAM_LEAVES)
        return prefix + "high_res_vision_model." + local
    if path.startswith(_VISION_MODEL):
        local = path.removeprefix(_VISION_MODEL).removeprefix(_VISION_MODEL)
        return prefix + _VISION_MODEL + _resolve_leaf(local, _SIGLIP_LEAVES)
    if path.startswith("high_res_vision_neck."):
        return prefix + _resolve_leaf(path, _LAYER_NORMS)
    if path.startswith("language_model."):
        if path == "language_model.embed_tokens.weight":
            return prefix + "language_model.token_embedding.weight"
        return prefix + _resolve_leaf(path, _DECODER_LEAVES)
    return name


def normalize_checkpoint(state_dict):
    normalized = {}
    for name, tensor in state_dict.items():
        target = checkpoint_key(name)
        if target in normalized:
            raise ValueError(f"Multiple DeepSeek-VL Hybrid tensors resolve to {target!r}")
        normalized[target] = tensor
    return normalized
