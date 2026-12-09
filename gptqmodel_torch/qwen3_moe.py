# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Qwen3MoE with head-normalized GQA and selective dense MLP layers."""

from torch import nn

from .llama import _MLP, _Attention, _Layer, _RMSNorm, _rotary, _StandaloneDecoder
from .mixtral import SparseExpertMLP, normalize_expert_index
from .qwen_config import mellum_config, qwen3_moe_config


class _Qwen3MoeLayer(_Layer):
    sparse_mlp_class = SparseExpertMLP
    dense_mlp_class = _MLP

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        nn.Module.__init__(self)
        self.self_attn = _Attention(config, index, heads, kv_heads, head_dim, group)
        if (
            config["num_local_experts"]
            and index not in config["mlp_only_layers"]
            and (index + 1) % config["decoder_sparse_step"] == 0
        ):
            expert_config = dict(config, intermediate_size=config["moe_intermediate_size"])
            self.mlp = self.sparse_mlp_class(expert_config, group, renormalize=config["norm_topk_prob"])
        else:
            self.mlp = self.dense_mlp_class(config, group)
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.input_layernorm = _RMSNorm(width, eps)
        self.post_attention_layernorm = _RMSNorm(width, eps)


class StandaloneQwen3Moe(_StandaloneDecoder):
    family = "qwen3_moe"
    layer_class = _Qwen3MoeLayer

    def __init__(self, config):
        super().__init__(qwen3_moe_config(config))

    def normalize_checkpoint_index(self, index):
        return normalize_expert_index(
            index,
            self.config["num_local_experts"],
            self.config["hidden_size"],
            self.config["moe_intermediate_size"],
            self.__class__.__name__.removeprefix("Standalone"),
        )


class StandaloneMellum(StandaloneQwen3Moe):
    """Packed Mellum with separate rotary tables for full and sliding layers."""

    family = "mellum"

    def __init__(self, config):
        super().__init__(mellum_config(config))

    def rotary_embeddings(self, position_ids, dtype):
        return {window: _rotary(position_ids, self.head_dim, rope, dtype) for window, rope in self.rope.items()}

    def rotary_for_layer(self, layer, rotations):
        return rotations[self.layer_windows[layer.self_attn.index]]

    def run_layers(self, x, input_ids, rotations, masks, cache):
        for layer, window in zip(self.model.layers, self.layer_windows, strict=True):
            x = layer(x, self.rotary_for_layer(layer, rotations), masks[window], cache)
        return x
