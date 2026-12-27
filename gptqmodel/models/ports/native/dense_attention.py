# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from torch import nn


class DenseGqaAttention(nn.Module):
    """Register the ``q``, ``k``, ``v`` and ``out`` projections of a dense GQA decoder layer."""

    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.attention_heads // config.key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        query_width = self.head_dim * config.attention_heads
        kv_width = self.head_dim * config.key_value_heads
        self.q = nn.Linear(config.hidden_size, query_width, bias=config.attention_bias)
        self.k = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.v = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.out = nn.Linear(query_width, config.hidden_size, bias=config.attention_bias)
