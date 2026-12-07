# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM-4 MoE with partial rotary grouped-query attention and grouped sigmoid routing."""

from .decoder_variants import _partial_rotary_width, _PartialRotaryAttention
from .deepseek import _DeepseekLayer, _GroupedExpertDecoder, _RoutedMLP, _validate_groups
from .llama import _positive_int, _rotary


class _Glm4MoeLayer(_DeepseekLayer):
    attention_class = _PartialRotaryAttention


class StandaloneGlm4Moe(_GroupedExpertDecoder):
    family = "glm4_moe"
    layer_class = _Glm4MoeLayer

    def __init__(self, config):
        settings = {
            "vocab_size": 151552, "hidden_size": 4096, "intermediate_size": 10944,
            "num_hidden_layers": 46, "num_attention_heads": 96, "num_key_value_heads": 8,
            "rms_norm_eps": 1e-5, "moe_intermediate_size": 1408, "num_experts_per_tok": 8,
            "n_routed_experts": 128, "n_shared_experts": 1, "routed_scaling_factor": 1.0,
            "n_group": 1, "topk_group": 1, "first_k_dense_replace": 1, "norm_topk_prob": True,
            **config,
        }
        if settings.get("head_dim") is None:
            settings["head_dim"] = _positive_int(settings["hidden_size"], "hidden_size") // _positive_int(
                settings["num_attention_heads"], "num_attention_heads"
            )
        settings.setdefault("num_nextn_predict_layers", settings.get("num_mtp_layers", 1))
        mtp = settings["num_nextn_predict_layers"]
        if type(mtp) is not int or mtp < 0:
            raise ValueError("Invalid GLM-4 MoE MTP layer count")
        if settings.get("sliding_window") is not None:
            raise ValueError("GLM-4 MoE requires full causal attention")
        _validate_groups(settings)
        super().__init__(settings)
        self.rotary_width = _partial_rotary_width(settings, self.head_dim, 0.5)
        self.keep_in_fp32 = {"e_score_correction_bias"} | {
            f"model.layers.{i}.mlp.gate.weight" for i, layer in enumerate(self.model.layers)
            if isinstance(layer.mlp, _RoutedMLP)
        }

    def rotary_embeddings(self, position_ids, dtype):
        return _rotary(position_ids, self.rotary_width, self.rope, dtype)
