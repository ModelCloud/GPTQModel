# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Grouped-query decoders with rotary positions and grouped sigmoid expert routing."""

from .checkpoint import CheckpointIndexView, rename_checkpoint_keys, split_checkpoint_rows
from .decoder_variants import _partial_rotary_width, _PartialRotaryAttention
from .deepseek import _DeepseekLayer, _fp32_router_keys, _GroupedExpertDecoder, _validate_groups
from .deepseek_config import expert_layer_config
from .llama import _positive_int, _rotary


_GLM4_MOE_DEFAULTS = {
    "vocab_size": 151552, "hidden_size": 4096, "intermediate_size": 10944,
    "num_hidden_layers": 46, "num_attention_heads": 96, "num_key_value_heads": 8,
    "rms_norm_eps": 1e-5, "moe_intermediate_size": 1408, "num_experts_per_tok": 8,
    "n_routed_experts": 128, "n_shared_experts": 1, "routed_scaling_factor": 1.0,
    "n_group": 1, "topk_group": 1, "first_k_dense_replace": 1, "norm_topk_prob": True,
}


class _GroupedQueryExpertLayer(_DeepseekLayer):
    attention_class = _PartialRotaryAttention


class _GroupedQueryExpertDecoder(_GroupedExpertDecoder):
    layer_class = _GroupedQueryExpertLayer

    def __init__(self, settings, *, rotary_fraction):
        _validate_groups(settings)
        super().__init__(expert_layer_config(settings))
        self.rotary_width = _partial_rotary_width(settings, self.head_dim, rotary_fraction)
        self.keep_in_fp32 = _fp32_router_keys(self, layers="layers" if self.backbone_only else "model.layers")

    def rotary_embeddings(self, position_ids, dtype):
        return _rotary(position_ids, self.rotary_width, self.rope, dtype)


class StandaloneGlm4Moe(_GroupedQueryExpertDecoder):
    family = "glm4_moe"

    def __init__(self, config):
        settings = {**_GLM4_MOE_DEFAULTS, **config}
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
        super().__init__(settings, rotary_fraction=0.5)


class StandaloneSolarOpen(_GroupedQueryExpertDecoder):
    """The Upstage 100B layout with a full-attention MoE backbone."""

    family = "solar_open"

    def __init__(self, config):
        settings = {
            "vocab_size": 196608, "hidden_size": 4096, "intermediate_size": 10240,
            "num_hidden_layers": 48, "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 128,
            "rms_norm_eps": 1e-5, "rope_theta": 1e6, "moe_intermediate_size": 1280,
            "num_experts_per_tok": 8, "n_routed_experts": 128, "n_shared_experts": 1,
            "routed_scaling_factor": 1.0, "norm_topk_prob": True, "n_group": 1, "topk_group": 1,
            "first_k_dense_replace": 0, **config,
        }
        if settings.get("sliding_window") is not None:
            raise ValueError("Solar Open requires full causal attention")
        if settings["first_k_dense_replace"] != 0 or any(
            layer != "sparse" for layer in settings.get("mlp_layer_types") or ()
        ):
            raise ValueError("Solar Open requires routed experts in every layer")
        super().__init__(settings, rotary_fraction=1.0)


class StandaloneSarvamMoE(StandaloneGlm4Moe):
    """Sarvam-30B dense source names and GLM grouped-MoE packed execution."""

    def __init__(self, config):
        if config.get("model_type") != "sarvam_moe" or config.get("architectures") not in (
            None, [], ["Glm4MoeForCausalLM"], ["SarvamMoEForCausalLM"]
        ):
            raise ValueError("Expected a SarvamMoEForCausalLM checkpoint")
        settings = {
            "vocab_size": 262144, "intermediate_size": 8192, "num_hidden_layers": 19,
            "num_attention_heads": 64, "num_key_value_heads": 4, "head_dim": 64,
            "rope_theta": 8000000.0, "partial_rotary_factor": 1.0, "rms_norm_eps": 1e-6,
            "num_experts_per_tok": 6, "routed_scaling_factor": 2.5, "moe_intermediate_size": 1024,
            "use_qk_norm": True, "num_mtp_layers": 0, **config,
            "model_type": "glm4_moe", "architectures": ["Glm4MoeForCausalLM"],
        }
        for alias, target in (("num_experts", "n_routed_experts"), ("num_shared_experts", "n_shared_experts"),
                              ("use_qkv_bias", "attention_bias")):
            if alias in config:
                if target in config and config[alias] != config[target]:
                    raise ValueError(f"Conflicting Sarvam MoE settings {alias} and {target}")
                settings[target] = config[alias]
        shared_width = settings.get("n_shared_experts", 1) * settings["moe_intermediate_size"]
        if (settings.get("moe_shared_expert_intermediate_size", shared_width) != shared_width
                or settings.get("score_function", "sigmoid") != "sigmoid"
                or not settings.get("moe_router_enable_expert_bias", True)
                or not settings.get("use_rmsnorm", True) or settings.get("use_bias", False)):
            raise ValueError("Unsupported Sarvam MoE expert, normalization or bias configuration")
        super().__init__(settings)
        self.config.update(model_type="sarvam_moe", architectures=config.get("architectures"))

    def normalize_checkpoint_index(self, index):
        def canonical(name):
            if name == "model.word_embeddings.weight":
                return "model.embed_tokens.weight"
            return (name.replace(".attention.", ".self_attn.")
                    .replace(".self_attn.dense.", ".self_attn.o_proj.")
                    .replace(".self_attn.query_layernorm.", ".self_attn.q_norm.")
                    .replace(".self_attn.key_layernorm.", ".self_attn.k_norm.")
                    .replace(".mlp.gate.expert_bias", ".mlp.gate.e_score_correction_bias"))

        index = rename_checkpoint_keys(index, canonical, "Sarvam MoE")
        refs = dict(index.refs)
        kv = self.config["num_key_value_heads"] * self.head_dim
        rows = (("q_proj", self.config["num_attention_heads"] * self.head_dim), ("k_proj", kv), ("v_proj", kv))
        for i in range(self.config["num_hidden_layers"]):
            prefix = f"model.layers.{i}.self_attn."
            for suffix, tail in ((".weight", (self.config["hidden_size"],)), (".bias", ())):
                targets = [(prefix + projection + suffix, width) for projection, width in rows]
                split_checkpoint_rows(refs, prefix + "query_key_value" + suffix, targets, tail)
        if refs.keys() != index.refs.keys():
            index = CheckpointIndexView(refs)
        return super().normalize_checkpoint_index(index)
