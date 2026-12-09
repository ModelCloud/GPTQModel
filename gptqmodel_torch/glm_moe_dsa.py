# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM-5 full-indexer sparse MLA on the shared indexed attention runtime."""

from .deepseek import _fp32_router_keys, _RoutedMLP
from .deepseek_v32 import StandaloneDeepseekV32, _IndexedAttention, _IndexedLayer, _Indexer
from .llama import _positive_int
from .mla import glm_index_scores


class _GlmIndexer(_Indexer):
    input_interleaved = True

    def combine_scores(self, dot, weights):
        return glm_index_scores(dot, weights, self.head_dim)


class _GlmAttention(_IndexedAttention):
    indexer_class = _GlmIndexer


class _GlmRoutedMLP(_RoutedMLP):
    inactive_router_score = float("-inf")


class _GlmLayer(_IndexedLayer):
    attention_class = _GlmAttention
    routed_mlp_class = _GlmRoutedMLP


class StandaloneGlmMoeDsa(StandaloneDeepseekV32):
    family = "glm_moe_dsa"
    layer_class = _GlmLayer

    def __init__(self, config):
        count = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
        indexers = config.get("indexer_types")
        if indexers is None:
            indexers = config.get("index_topk_pattern")
        if (
            (indexers is None and config.get("index_topk_freq", 1) != 1)
            or (indexers is not None and indexers not in ("F" * count, ["full"] * count))
        ):
            raise ValueError("Standalone GLM sparse MLA requires a full indexer in each layer")
        if config.get("indexer_rope_interleave", True) is not True:
            raise ValueError("Standalone GLM sparse MLA requires interleaved indexer rotary channels")
        super().__init__({
            "q_lora_rank": 2048, "qk_nope_head_dim": 192, "v_head_dim": 256,
            "index_n_heads": 32, "n_group": 1, "topk_group": 1, **config,
        })
        self.keep_in_fp32 = _fp32_router_keys(self) | {
            f"model.layers.{index}.self_attn.indexer.weights_proj.weight" for index in range(count)
        }
