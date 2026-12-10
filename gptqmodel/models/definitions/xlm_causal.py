# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import AWQFoldDeclaration, BaseQModel
from ..local import DecoderCheckpointLoader
from ..ports.xlm_causal import release_names


class XLMDecoderQModel(BaseQModel):
    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.xlm_causal.XLMConfig",
        model_class="gptqmodel.models.ports.xlm_causal.XLMWithLMHeadModel",
    )
    lm_head = "pred_layer.proj"
    module_tree = [
        "transformer",
        "layers",
        "#",
        {
            "attentions": ("q_lin:0:in=x", "k_lin:0:in=x", "v_lin:0:in=x", "out_lin:1"),
            "input_layernorm": ("input_layernorm:!:nosrc",),
            "ffns": ("lin1:0:nosrc", "lin2:1"),
            "post_attention_layernorm": ("post_attention_layernorm:!:nosrc",),
        },
    ]
    awq_folds = (AWQFoldDeclaration("attentions.v_lin", "attentions.out_lin"),)

    @classmethod
    def resolve_hf_conversion_map_reversed(cls, target_model=None):
        if target_model is None:
            return super().resolve_hf_conversion_map_reversed()
        return {
            "^" + key.replace(".", r"\.") + "$": value for key, value in release_names(target_model.config).items()
        }
