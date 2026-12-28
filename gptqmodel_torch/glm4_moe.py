# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Grouped-query decoders with rotary positions and grouped sigmoid expert routing."""

from .checkpoint import CheckpointIndexView, rename_checkpoint_keys, split_checkpoint_rows
from .decoder_variants import _PartialRotaryAttention
from .deepseek import _DeepseekLayer, _fp32_router_keys, _GlmRoutedMLP, _GroupedExpertDecoder
from .glm_config import glm4_moe_config
from .grouped_expert_config import grouped_expert_config, param2moe_config, sarvam_config, solar_open_config
from .llama import _rotary


class _GroupedQueryExpertLayer(_DeepseekLayer):
    attention_class = _PartialRotaryAttention


class _GroupedQueryExpertDecoder(_GroupedExpertDecoder):
    layer_class = _GroupedQueryExpertLayer

    def __init__(self, settings):
        super().__init__(settings)
        self.rotary_width = settings["rotary_width"]
        self.keep_in_fp32 = _fp32_router_keys(self, layers="layers" if self.backbone_only else "model.layers")

    def rotary_embeddings(self, position_ids, dtype):
        return _rotary(position_ids, self.rotary_width, self.rope, dtype)


class _Glm4MoeLayer(_GroupedQueryExpertLayer):
    routed_mlp_class = _GlmRoutedMLP


class StandaloneGlm4Moe(_GroupedQueryExpertDecoder):
    family = "glm4_moe"
    layer_class = _Glm4MoeLayer

    def __init__(self, config):
        super().__init__(grouped_expert_config(glm4_moe_config(config), 0.5))


class StandaloneSolarOpen(_GroupedQueryExpertDecoder):
    """The Upstage 100B layout with a full-attention MoE backbone."""

    family = "solar_open"

    def __init__(self, config):
        super().__init__(solar_open_config(config))


class _FusedGroupedQueryExpertDecoder(StandaloneGlm4Moe):
    layer_class = _GroupedQueryExpertLayer

    def __init__(self, settings, source):
        super().__init__(settings)
        self.config.update(model_type=source["model_type"], architectures=source.get("architectures"))

    def normalize_checkpoint_index(self, index):
        def canonical(name):
            if name == "model.token_embedding.weight":
                return "model.token_embedding.weight"
            return (name.replace(".attention.", ".self_attn.")
                    .replace(".self_attn.dense.", ".self_attn.out.")
                    .replace(".self_attn.query_layernorm.", ".self_attn.q_norm.")
                    .replace(".self_attn.key_layernorm.", ".self_attn.k_norm.")
                    .replace(".mlp.gate.expert_bias", ".mlp.gate.e_score_correction_bias"))

        index = rename_checkpoint_keys(index, canonical, self.config["model_type"])
        refs = dict(index.refs)
        kv = self.config["key_value_heads"] * self.head_dim
        rows = (("q", self.config["attention_heads"] * self.head_dim), ("k", kv), ("v", kv))
        for i in range(self.config["layers_hidden"]):
            prefix = f"model.layers.{i}.self_attn."
            for suffix, tail in ((".weight", (self.config["hidden_size"],)), (".bias", ())):
                targets = [(prefix + projection + suffix, width) for projection, width in rows]
                # Released Sarvam/Param2MoE checkpoints spell the fused rows
                # ``query_key_value``; the runtime keeps ``qkv``.
                for fused in ("qkv", "query_key_value"):
                    split_checkpoint_rows(refs, prefix + fused + suffix, targets, tail)
        if refs.keys() != index.refs.keys():
            index = CheckpointIndexView(refs)
        return super().normalize_checkpoint_index(index)


class StandaloneSarvamMoE(_FusedGroupedQueryExpertDecoder):
    """Sarvam-30B dense source names and GLM grouped-MoE packed execution."""

    def __init__(self, config):
        super().__init__(sarvam_config(config), config)


class StandaloneParam2Moe(_FusedGroupedQueryExpertDecoder):
    """BharatGen Param2MoE with full-head rotary embeddings and a tied output head."""

    def __init__(self, config):
        super().__init__(param2moe_config(config), config)
