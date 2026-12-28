# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tensor operations shared by the fused and converted DBRX checkpoints."""

import torch

from gptqmodel_torch.attention import expand_grouped_kv as repeat_kv
from gptqmodel_torch.attention import expanded_eager_attention as eager_attention_forward
from gptqmodel_torch.nn import apply_rotary_pos_emb as apply_rotary_pos_emb
from gptqmodel_torch.nn import rotate_half as rotate_half
from gptqmodel_torch.router_loss import load_balancing_loss_func


def router_query_mask(attention_mask, query_length, cache):
    """Select the current query positions from the full padding mask."""
    if attention_mask is None:
        return None
    if attention_mask.ndim != 2:
        raise ValueError("Router auxiliary loss requires a 2D padding mask.")
    start = cache.get_seq_length() if cache is not None else 0
    positions = torch.arange(query_length, device=attention_mask.device) + start
    return attention_mask.index_select(1, positions)


__all__ = ["apply_rotary_pos_emb", "eager_attention_forward", "load_balancing_loss_func", "repeat_kv", "router_query_mask", "rotate_half"]
