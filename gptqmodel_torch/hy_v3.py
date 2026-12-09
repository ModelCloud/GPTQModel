# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tencent Hy3 causal text checkpoints with grouped-query expert layers."""

from .checkpoint import rename_checkpoint_keys
from .deepseek import _RoutedMLP
from .glm4_moe import _GroupedQueryExpertDecoder, _GroupedQueryExpertLayer
from .llama import _positive_float, _positive_int


class _HYV3MoE(_RoutedMLP):
    router_bias_path = "e_score_correction_bias"

    def __init__(self, config, group):
        super().__init__(config, group)
        self.wide_expert_sum = config.get("enable_moe_fp32_combine", False)


class _HYV3Layer(_GroupedQueryExpertLayer):
    routed_mlp_class = _HYV3MoE


def _checkpoint_name(name):
    return (
        name.replace(".mlp.router.gate.", ".mlp.gate.")
        .replace(".mlp.shared_mlp.", ".mlp.shared_experts.")
        .replace(".mlp.expert_bias", ".mlp.e_score_correction_bias")
    )


class StandaloneHYV3(_GroupedQueryExpertDecoder):
    family = "hy_v3"
    layer_class = _HYV3Layer

    def __init__(self, config):
        settings = {
            "vocab_size": 120832, "hidden_size": 4096, "intermediate_size": 13312,
            "num_hidden_layers": 80, "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 128,
            "max_position_embeddings": 131072, "rms_norm_eps": 1e-5, "rope_theta": 11158840.0,
            "moe_intermediate_size": 1536, "num_experts_per_tok": 8, "first_k_dense_replace": 1,
            **config,
            "n_routed_experts": config.get("num_experts", config.get("num_local_experts", 192)),
            "n_shared_experts": config.get("num_shared_experts", 1),
            "norm_topk_prob": config.get("route_norm", True),
            "routed_scaling_factor": config.get("router_scaling_factor", 2.826),
            "n_group": 1, "topk_group": 1,
        }
        count = _positive_int(settings["num_hidden_layers"], "num_hidden_layers")
        _positive_int(settings["n_routed_experts"], "num_experts")
        _positive_int(settings["moe_intermediate_size"], "moe_intermediate_size")
        _positive_float(settings["routed_scaling_factor"], "router_scaling_factor")
        if settings.get("expert_hidden_dim", settings["moe_intermediate_size"]) != settings["moe_intermediate_size"]:
            raise ValueError("Conflicting Hy3 expert widths")
        for flag in ("qk_norm", "moe_router_enable_expert_bias", "moe_router_use_sigmoid"):
            if settings.get(flag, True) is not True:
                raise ValueError(f"Hy3 requires {flag}")
        for flag in ("route_norm", "enable_moe_fp32_combine", "enable_lm_head_fp32"):
            if flag in settings and type(settings[flag]) is not bool:
                raise ValueError(f"{flag} must be a boolean")
        for field in ("n_shared_experts", "num_nextn_predict_layers", "first_k_dense_replace"):
            value = settings.get(field, 0)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field} must be a nonnegative integer")
        schedule = settings.get("mlp_layer_types")
        if schedule is not None and (
            not isinstance(schedule, list) or len(schedule) != count or any(kind not in ("dense", "sparse") for kind in schedule)
        ):
            raise ValueError("Hy3 mlp_layer_types must declare one dense or sparse branch for each layer")
        if settings.get("layer_types") is None:
            settings["layer_types"] = ["full_attention"] * count
        fp32_head = settings.get("enable_lm_head_fp32", False)
        if fp32_head and settings.get("tie_word_embeddings"):
            raise ValueError("Hy3 requires an untied FP32 LM head")
        super().__init__(settings, rotary_fraction=1.0)
        if fp32_head:
            self.keep_in_fp32.add("lm_head.weight")

    def project_logits(self, hidden):
        return self.lm_head(hidden.to(self.lm_head.weight.dtype))

    def normalize_checkpoint_index(self, index):
        return super().normalize_checkpoint_index(rename_checkpoint_keys(index, _checkpoint_name, self.family))
