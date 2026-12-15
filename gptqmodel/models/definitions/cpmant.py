# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import LocalModelLoader


class CpmAntQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.cpmant.CpmAntConfig",
        model_class="gptqmodel.models.ports.cpmant.CpmAntForCausalLM",
        config_architectures=("CPMAntForCausalLM", "CpmAntForCausalLM"),
    )
    lazy_checkpoint_aliases = (
        (r"\.self_attn\.attention\.", ".self_att.self_attention."),
        (r"\.self_attn\.", ".self_att."),
    )
    pre_lm_head_norm_module = "cpmant.encoder.output_layernorm"
    module_tree = ["cpmant", "encoder", "layers", "#", {
        "self_attn": {
            "layernorm_before_attention": ("layernorm_before_attention:!:norm",),
            "attention": ("q:0", "k:0", "v:0", "out:1"),
        },
        "mlp": {
            "layernorm_before_ffn": ("layernorm_before_ffn:!:norm",),
            "ffn": {"w_in": ("w_0:0", "w_1:0"), "w_out": ("w_out:1",)},
        },
    }]

    @classmethod
    def checkpoint_key_for_load(cls, name: str) -> str:
        return (
            name.replace(".self_att.self_attention.", ".self_attn.attention.")
            .replace(".self_att.", ".self_attn.")
            .replace(".self_attn.attention.project_q.", ".self_attn.attention.q.")
            .replace(".self_attn.attention.project_k.", ".self_attn.attention.k.")
            .replace(".self_attn.attention.project_v.", ".self_attn.attention.v.")
            .replace(".self_attn.attention.attention_out.", ".self_attn.attention.out.")
            .replace(".ffn.layernorm_before_ffn.", ".mlp.layernorm_before_ffn.")
            .replace(".ffn.ffn.", ".mlp.ffn.")
        )

    @classmethod
    def checkpoint_key_for_save(cls, name: str) -> str:
        return (
            name.replace(".self_attn.attention.q.", ".self_att.self_attention.project_q.")
            .replace(".self_attn.attention.k.", ".self_att.self_attention.project_k.")
            .replace(".self_attn.attention.v.", ".self_att.self_attention.project_v.")
            .replace(".self_attn.attention.out.", ".self_att.self_attention.attention_out.")
            .replace(".self_attn.attention.", ".self_att.self_attention.")
            .replace(".self_attn.", ".self_att.")
            .replace(".mlp.layernorm_before_ffn.", ".ffn.layernorm_before_ffn.")
            .replace(".mlp.ffn.", ".ffn.ffn.")
        )

    def awq_fold_declarations(self, layer):
        return []
