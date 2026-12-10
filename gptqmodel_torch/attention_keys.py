# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint spellings for canonical attention projection modules."""

SPLIT_PROJECTION_ALIASES = {
    "q_proj": "q", "proj_q": "q",
    "k_proj": "k", "proj_k": "k",
    "v_proj": "v", "proj_v": "v",
}

FUSED_PROJECTION_ALIASES = {"qkv_proj": "qkv", "q_k_v_proj": "qkv", "query_key_value": "qkv"}


def rename_attention_projection(name, aliases):
    """Map a projection child of self_attn at checkpoint ingress."""
    parent, separator, tail = name.rpartition("self_attn.")
    if not separator or parent and not parent.endswith("."):
        return name
    projection, suffix, field = tail.partition(".")
    target = aliases.get(projection)
    return f"{parent}self_attn.{target}{suffix}{field}" if target is not None else name
