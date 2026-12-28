# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate LED's released attention and shared token-table paths."""

from gptqmodel_torch.attention_keys import canonicalize_attention_key


_LEAVES = {
    "embed_tokens": "token_embedding",
    "embed_positions": "position_embedding",
    "layernorm_embedding": "token_embedding_layernorm",
    "encoder_attn": "cross_attn",
    "encoder_attn_layer_norm": "cross_attn_layer_norm",
    "final_layer_norm": "final_layernorm",
    "fc1": "mlp.up",
    "fc2": "mlp.down",
    "query": "q",
    "key": "k",
    "value": "v",
    "query_global": "q_global",
    "key_global": "k_global",
    "value_global": "v_global",
}
LAZY_CHECKPOINT_ALIASES = tuple(
    (r"^model\.shared(?=\.)", owner)
    for owner in ("led.encoder.embed_tokens", "led.decoder.embed_tokens", "lm_head")
)


def checkpoint_key(name):
    if name.startswith("led."):
        name = "model." + name.removeprefix("led.")
    name = name.replace(".self_attn.longformer_self_attn.", ".self_attn.")
    name = name.replace(".self_attn.output.", ".self_attn.out.")
    return canonicalize_attention_key(".".join(_LEAVES.get(part, part) for part in name.split(".")))


def normalize_checkpoint_state(state_dict, *, with_head):
    normalized = {}
    for source, tensor in state_dict.items():
        target = checkpoint_key(source)
        if not with_head:
            target = target.removeprefix("model.")
        if target in normalized:
            raise ValueError(f"Multiple checkpoint tensors resolve to LED weight {target!r}")
        normalized[target] = tensor
    return normalized
