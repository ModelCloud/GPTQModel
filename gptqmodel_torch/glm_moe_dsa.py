# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM-5 sparse MLA with full or shared indexers."""

from .deepseek import _fp32_router_keys, _RoutedMLP
from .deepseek_v32 import StandaloneDeepseekV32, _IndexedAttention, _IndexedLayer, _Indexer, _IndexSelection
from .llama import _positive_int
from .mla import glm_index_scores


class _GlmIndexer(_Indexer):
    input_interleaved = True

    def combine_scores(self, dot, weights):
        return glm_index_scores(dot, weights, self.head_dim)


class _GlmAttention(_IndexedAttention):
    indexer_class = _GlmIndexer

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(
            config, index, heads, kv_heads, head_dim, group,
            full_indexer=config["indexer_types"][index] == "full",
        )


class _GlmRoutedMLP(_RoutedMLP):
    inactive_router_score = float("-inf")


class _GlmLayer(_IndexedLayer):
    attention_class = _GlmAttention
    routed_mlp_class = _GlmRoutedMLP


def _indexer_schedule(config, count):
    schedule = config.get("indexer_types")
    if schedule is None:
        schedule = config.get("index_topk_pattern")
        if isinstance(schedule, str):
            kinds = {"F": "full", "S": "shared"}
            schedule = tuple(kinds.get(kind) for kind in schedule)
    if schedule is None:
        frequency = _positive_int(config.get("index_topk_freq", 1), "index_topk_freq")
        offset = _positive_int(config.get("index_skip_topk_offset", 2), "index_skip_topk_offset")
        schedule = tuple(
            "full" if max(index - offset + 1, 0) % frequency == 0 else "shared" for index in range(count)
        )
    if (
        not isinstance(schedule, (list, tuple)) or len(schedule) != count
        or schedule[0] != "full" or any(kind not in ("full", "shared") for kind in schedule)
    ):
        raise ValueError("GLM sparse MLA requires one full or shared indexer mode per layer, starting with a full indexer")
    return tuple(schedule)


class StandaloneGlmMoeDsa(StandaloneDeepseekV32):
    family = "glm_moe_dsa"
    layer_class = _GlmLayer

    def __init__(self, config):
        count = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
        indexers = _indexer_schedule(config, count)
        if config.get("indexer_rope_interleave", True) is not True:
            raise ValueError("Standalone GLM sparse MLA requires interleaved indexer rotary channels")
        super().__init__({
            "q_lora_rank": 2048, "qk_nope_head_dim": 192, "v_head_dim": 256,
            "index_n_heads": 32, "n_group": 1, "topk_group": 1, **config, "indexer_types": indexers,
        })
        self.has_shared_indexers = "shared" in indexers
        self.keep_in_fp32 = _fp32_router_keys(self) | {
            f"model.layers.{index}.self_attn.indexer.weights_proj.weight"
            for index, kind in enumerate(indexers) if kind == "full"
        }

    def initial_layer_inputs(self):
        return {"index_selection": _IndexSelection()} if self.has_shared_indexers else {}

    def run_layers(self, x, input_ids, rotations, masks, cache):
        layer_inputs = self.initial_layer_inputs()
        for layer, window in zip(self.text_backbone.layers, self.layer_windows):
            x = layer(x, rotations, masks[window], cache, **layer_inputs)
        return x
