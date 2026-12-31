# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class CpmAntQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.cpmant.CpmAntConfig",
        model_class="gptqmodel.models.ports.cpmant.CpmAntForCausalLM",
        config_architectures=("CPMAntForCausalLM", "CpmAntForCausalLM"),
    )
    lazy_checkpoint_aliases = (
        (r"\.self_attn\.attn\.", ".self_att.self_attention."),
        (r"\.self_attn\.", ".self_att."),
    )
    pre_lm_head_norm_module = "cpmant.encoder.output_layernorm"
    module_tree = ["cpmant", "encoder", "layers", "#", {
        "self_attn": {
            "layernorm_before_attn": ("layernorm_before_attn:!:norm",),
            "attn": ("q:0", "k:0", "v:0", "out:1"),
        },
        "mlp": {
            "layernorm_before_ffn": ("layernorm_before_ffn:!:norm",),
            "ffn": {"w_in": ("w_0:0", "w_1:0"), "w_out": ("w_out:1",)},
        },
    }]

    @classmethod
    def checkpoint_key_for_load(cls, name: str) -> str:
        return (
            name.replace(".position_bias.relative_attention_bias", ".position_bias.relative_attn_bias")
            .replace(".self_att.self_attention.", ".self_attn.attn.")
            .replace(".self_att.", ".self_attn.")
            .replace(".layernorm_before_attention.", ".layernorm_before_attn.")
            .replace(".self_attn.attn.project_q.", ".self_attn.attn.q.")
            .replace(".self_attn.attn.project_k.", ".self_attn.attn.k.")
            .replace(".self_attn.attn.project_v.", ".self_attn.attn.v.")
            .replace(".self_attn.attn.attention_out.", ".self_attn.attn.out.")
            .replace(".ffn.layernorm_before_ffn.", ".mlp.layernorm_before_ffn.")
            .replace(".ffn.ffn.", ".mlp.ffn.")
        )

    @classmethod
    def checkpoint_key_for_save(cls, name: str) -> str:
        return (
            name.replace(".position_bias.relative_attn_bias", ".position_bias.relative_attention_bias")
            .replace(".self_attn.attn.q.", ".self_att.self_attention.project_q.")
            .replace(".self_attn.attn.k.", ".self_att.self_attention.project_k.")
            .replace(".self_attn.attn.v.", ".self_att.self_attention.project_v.")
            .replace(".self_attn.attn.out.", ".self_att.self_attention.attention_out.")
            .replace(".self_attn.attn.", ".self_att.self_attention.")
            .replace(".self_attn.", ".self_att.")
            .replace(".layernorm_before_attn.", ".layernorm_before_attention.")
            .replace(".mlp.layernorm_before_ffn.", ".ffn.layernorm_before_ffn.")
            .replace(".mlp.ffn.", ".ffn.ffn.")
        )

    def awq_fold_declarations(self, layer):
        return []
