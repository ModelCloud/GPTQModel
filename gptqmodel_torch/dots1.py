# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed dots.llm1 text decoding with grouped-query attention and sigmoid routing."""

from .deepseek import _DeepseekLayer, _fp32_router_keys, _GroupedExpertDecoder, _validate_groups
from .deepseek_config import expert_layer_config
from .llama import _Attention, _positive_int


class _Dots1Layer(_DeepseekLayer):
    attention_class = _Attention


class StandaloneDots1(_GroupedExpertDecoder):
    family = "dots1"
    layer_class = _Dots1Layer

    def __init__(self, config):
        settings = {
            "n_routed_experts": 128,
            "n_shared_experts": 2,
            "n_group": 1,
            "topk_group": 1,
            "num_experts_per_tok": 6,
            "routed_scaling_factor": 2.5,
            "norm_topk_prob": True,
            "moe_intermediate_size": 1408,
            "first_k_dense_replace": 1,
            **config,
        }
        if settings.get("mlp_bias") or settings.get("moe_layer_freq", 1) != 1 or (
            settings.get("scoring_func", "sigmoid") != "sigmoid"
            or settings.get("topk_method", "noaux_tc") != "noaux_tc"
        ):
            raise ValueError("dots.llm1 requires bias-free MLPs and sigmoid routing with expert score correction")
        count = _positive_int(settings.get("num_hidden_layers"), "num_hidden_layers")
        dense = settings["first_k_dense_replace"]
        if type(dense) is not int or not 0 <= dense <= count:
            raise ValueError("Invalid dots.llm1 first_k_dense_replace")
        if settings.get("layer_types") is None:
            start = settings.get("max_window_layers", 62)
            if type(start) is not int or start < 0:
                raise ValueError("Invalid dots.llm1 max_window_layers")
            settings["layer_types"] = [
                "sliding_attention" if settings.get("sliding_window") is not None and index >= start else "full_attention"
                for index in range(count)
            ]
        _positive_int(settings["n_routed_experts"], "n_routed_experts")
        _positive_int(settings["n_shared_experts"], "n_shared_experts")
        _positive_int(settings["moe_intermediate_size"], "moe_intermediate_size")
        _validate_groups(settings)
        super().__init__(expert_layer_config(settings))
        self.keep_in_fp32 = _fp32_router_keys(self)
