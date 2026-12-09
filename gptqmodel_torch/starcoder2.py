# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dense Starcoder2 with affine LayerNorm and its two-projection feed-forward block."""

from torch import nn

from .activations import ACT2FN
from .dense_decoder_config import starcoder2_config
from .llama import _Attention, _Layer, _StandaloneDecoder, packed_linear


class _Starcoder2MLP(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        width, inner = config["hidden_size"], config["intermediate_size"]
        bias = config["use_bias"]
        self.c_fc = packed_linear(config, width, inner, group, bias)
        self.c_proj = packed_linear(config, inner, width, group, bias)
        self.act = ACT2FN[config["hidden_act"]]

    def forward(self, x):
        return self.c_proj(self.act(self.c_fc(x)))


class _Starcoder2Layer(_Layer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        nn.Module.__init__(self)
        self.self_attn = _Attention(config, index, heads, kv_heads, head_dim, group)
        self.mlp = _Starcoder2MLP(config, group)
        width, epsilon = config["hidden_size"], config["norm_epsilon"]
        self.input_layernorm = nn.LayerNorm(width, eps=epsilon)
        self.post_attention_layernorm = nn.LayerNorm(width, eps=epsilon)


class StandaloneStarcoder2(_StandaloneDecoder):
    """Starcoder2 causal LM for full and sliding-window grouped-query attention."""

    family = "starcoder2"
    layer_class = _Starcoder2Layer

    def __init__(self, config):
        config = starcoder2_config(config)
        super().__init__(config)
        self.model.norm = nn.LayerNorm(config["hidden_size"], eps=config["norm_epsilon"])
        self.eval()
