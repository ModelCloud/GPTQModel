# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed BitNet with checkpoint-selected online activation quantization."""

import torch

from .activations import ACT2FN
from .attention import eager_gqa
from .bitnet_ops import bitnet_input, ternary_weights
from .llama import _MLP, _Attention, _Layer, _RMSNorm, _StandaloneDecoder


class _TernaryProjection:
    def __init__(self, ref):
        # Ternary scale is shared across the entire projection, including when
        # the subsequent INT4 packing operation splits its output channels.
        self.tensor = ternary_weights(ref.load())
        self.shape = ref.shape
        # Checkpoint packing sizes tiles from the stored element size, so the
        # wrapper must expose the dtype of the tensor it replaces.
        self.dtype = self.tensor.dtype
        self.wire = ref.wire

    def load(self, rows=None):
        return self.tensor if rows is None else self.tensor[slice(*rows)]


class _BitNetAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.online = config["bitnet_online"]
        self.implementation = "eager"
        self.attn_sub_norm = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])

    def project_qkv(self, x):
        return super().project_qkv(bitnet_input(x, self.online))

    def attend(self, q, k, v, mask):
        if self.implementation == "sdpa":
            return super().attend(q, k, v, mask)
        if mask is None and q.size(2) > 1:
            mask = torch.ones((q.size(2), k.size(2)), device=q.device, dtype=torch.bool).tril(k.size(2) - q.size(2))
        if mask is not None and mask.dtype == torch.bool:
            mask = torch.zeros_like(mask, dtype=q.dtype).masked_fill(~mask, torch.finfo(q.dtype).min)
        context, _ = eager_gqa(q, k, v, mask, self.head_dim ** -0.5, self.repeats, 0., False)
        return context.transpose(1, 2)

    def project_output(self, context):
        return self.o_proj(bitnet_input(self.attn_sub_norm(context), self.online))


class _BitNetMLP(_MLP):
    def __init__(self, config, group):
        super().__init__(config, group)
        self.online = config["bitnet_online"]
        self.ffn_sub_norm = _RMSNorm(config["intermediate_size"], config["rms_norm_eps"])
        self.act_fn = ACT2FN[config["hidden_act"]]

    def forward(self, x):
        x = bitnet_input(x, self.online)
        hidden = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(bitnet_input(self.ffn_sub_norm(hidden), self.online))


class _BitNetLayer(_Layer):
    attention_class = _BitNetAttention
    mlp_class = _BitNetMLP


class StandaloneBitNet(_StandaloneDecoder):
    family = "bitnet"
    layer_class = _BitNetLayer

    def __init__(self, config):
        config = {
            "hidden_size": 2560, "intermediate_size": 6912, "num_attention_heads": 20,
            "num_key_value_heads": 5, "num_hidden_layers": 30, "vocab_size": 128256,
            "rms_norm_eps": 1e-5, "hidden_act": "relu2", "rope_theta": 500000., "bitnet_online": False, **config,
        }
        head_dim = config.get("head_dim")
        if (type(config["bitnet_online"]) is not bool or config["hidden_act"] not in ACT2FN
                or config.get("sliding_window") is not None
                or (head_dim is not None and head_dim * config["num_attention_heads"] != config["hidden_size"])):
            raise ValueError("Unsupported BitNet attention, activation or online mode")
        super().__init__(config)
        self.set_attn_implementation(config.get("_attn_implementation") or "eager")
        if config["bitnet_online"]:
            self.prepare_dense_projection = _TernaryProjection

    def set_attn_implementation(self, implementation):
        if implementation not in ("eager", "sdpa"):
            raise ValueError("Standalone BitNet supports eager and sdpa")
        for layer in self.model.layers:
            layer.self_attn.implementation = implementation
