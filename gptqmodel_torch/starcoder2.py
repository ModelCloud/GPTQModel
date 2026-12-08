# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dense Starcoder2 with affine LayerNorm and its two-projection feed-forward block."""

from torch import nn

from .llama import _Attention, _Layer, _positive_float, _StandaloneDecoder, packed_linear


class _Starcoder2MLP(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        width, inner = config["hidden_size"], config["intermediate_size"]
        bias = config["use_bias"]
        self.c_fc = packed_linear(config, width, inner, group, bias)
        self.c_proj = packed_linear(config, inner, width, group, bias)
        act = config.get("hidden_act", "gelu_pytorch_tanh")
        if act in ("gelu_pytorch_tanh", "gelu"):
            self.act = nn.GELU(approximate="tanh" if act == "gelu_pytorch_tanh" else "none")
        elif act == "relu":
            self.act = nn.ReLU()
        elif act == "silu":
            self.act = nn.SiLU()
        else:
            raise ValueError(f"Unsupported Starcoder2 hidden_act {act!r}")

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
        config = config.copy()
        bias = config.setdefault("use_bias", True)
        if type(bias) is not bool:
            raise ValueError("use_bias must be a boolean")
        config["attention_bias"] = bias
        config.setdefault("tie_word_embeddings", True)
        config.setdefault("num_key_value_heads", 2)
        epsilon = _positive_float(config.setdefault("norm_epsilon", 1e-5), "norm_epsilon")
        super().__init__(config)
        self.model.norm = nn.LayerNorm(config["hidden_size"], eps=epsilon)
        self.eval()
