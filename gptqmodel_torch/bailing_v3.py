# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Ling 3.x text decoding with KDA and gated latent attention."""

from functools import partial

from torch import nn

from .bailing import _BailingMoE
from .bailing_config import _profile as _profile
from .bailing_config import bailing_v3_config
from .bailing_hybrid import _BailingHybridDecoder, _BailingLatentAttention
from .kda import KimiDeltaAttention
from .llama import _MLP, _Layer, _rotary


class _GatedLatentAttention(_BailingLatentAttention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        style = config["gated_attention_proj_granularity_type"]
        self.g_proj = None
        if style is not None:
            channels = heads if style == "head_wise" else heads * self.value_width
            self.g_proj = nn.Linear(config["hidden_size"], channels, bias=False)

    def project_context(self, x, context):
        if self.g_proj is not None:
            gate = self.g_proj(x).float().sigmoid().to(context.dtype)
            context = context * gate.unflatten(-1, (self.heads, -1))
        return super().project_context(x, context)


class _BailingV3Layer(_Layer):
    attention_name = "attention"

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        self.recurrent = config["recurrent_layers"][index]
        mlp = _MLP
        if index >= config["first_k_dense_replace"]:
            mlp = partial(
                _BailingMoE, routed_limit=config["routed_limits"][index], shared_limit=config["shared_limits"][index],
            )
        attention = self.make_kda if self.recurrent else _GatedLatentAttention
        super().__init__(config, index, heads, kv_heads, head_dim, group, mlp_class=mlp, attention_class=attention)

    @staticmethod
    def make_kda(config, index, heads, kv_heads, head_dim, group):
        return KimiDeltaAttention(config, index, group)


class StandaloneBailingV3(_BailingHybridDecoder):
    checkpoint_label = "Bailing v3"
    layer_class = _BailingV3Layer
    keep_in_fp32 = _BailingHybridDecoder.keep_in_fp32 + ("A_log", "dt_bias")

    def __init__(self, config):
        settings, profile = bailing_v3_config(config)
        super().__init__(settings)
        if self.rope["type"] != "default":
            raise ValueError("Bailing v3 supports standard rotary embeddings")
        self.config["architectures"] = config.get("architectures")
        self.packed_config = dict(config, bailing_v3_profile=profile)
        self.auxiliary_tensor_prefixes = (f"model.layers.{settings['layers_hidden']}.",) if settings["nextn_predict_layers"] else ()

    def rotary_embeddings(self, position_ids, dtype):
        return _rotary(position_ids, self.config["latent_projection"].rotary_dim, self.rope, dtype)

    def run_layer(self, layer, x, context, mask, recurrent_mask, cache):
        # The released KDA path processes physical token rows, including padding.
        return layer(x, context, None if layer.recurrent else mask, cache)
