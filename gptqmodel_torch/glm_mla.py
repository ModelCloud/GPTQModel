# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM decoders with multi-head latent attention."""

from .deepseek import StandaloneDeepseekV3
from .glm4_moe import _fp32_router_keys


class StandaloneGlm4MoeLite(StandaloneDeepseekV3):
    """GLM-4.7-Flash uses latent attention and a configurable dense/expert schedule."""

    def __init__(self, config):
        if config.get("model_type") != "glm4_moe_lite" or config.get("architectures") not in (
            None, [], ["Glm4MoeLiteForCausalLM"]
        ):
            raise ValueError("Expected a Glm4MoeLiteForCausalLM checkpoint")
        settings = {
            "vocab_size": 154880, "hidden_size": 2048, "intermediate_size": 10240,
            "num_hidden_layers": 47, "num_attention_heads": 20, "num_key_value_heads": 20,
            "moe_intermediate_size": 1536, "n_routed_experts": 64, "num_experts_per_tok": 4,
            "routed_scaling_factor": 1.8, "q_lora_rank": 768, "qk_nope_head_dim": 192,
            "v_head_dim": 256, "rms_norm_eps": 1e-5, "n_group": 1, "topk_group": 1,
            **config, "model_type": "deepseek_v3", "architectures": ["DeepseekV3ForCausalLM"],
        }
        for alias, field in (("head_dim", "qk_rope_head_dim"), ("num_local_experts", "n_routed_experts")):
            if alias in config:
                if field in config and config[alias] != config[field]:
                    raise ValueError(f"Conflicting GLM-4 MoE Lite settings {alias} and {field}")
                settings[field] = config[alias]
        # Glm4MoeLiteConfig defaults to a dense first block even in older configs.
        settings["first_k_dense_replace"] = 1
        schedule = settings.get("mlp_layer_types")
        if schedule is not None and (not isinstance(schedule, list) or len(schedule) != settings["num_hidden_layers"]
                                     or any(kind not in ("dense", "sparse") for kind in schedule)):
            raise ValueError("GLM-4 MoE Lite requires an explicit dense/sparse MLP type for every layer")
        super().__init__(settings)
        self.config.update(model_type="glm4_moe_lite", architectures=config.get("architectures"))
        self.keep_in_fp32 = _fp32_router_keys(self)
