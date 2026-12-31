# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..base import AWQFoldDeclaration, BaseQModel
from ..local import DecoderCheckpointLoader
from ..ports.xlm_causal import release_names


class XLMDecoderQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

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
            "self_attn": ("q:0:in=x", "k:0:in=x", "v:0:in=x", "out:1"),
            "input_layernorm": ("input_layernorm:!:nosrc",),
            "ffns": ("up:0:nosrc", "down:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!:nosrc",),
        },
    ]
    awq_folds = (AWQFoldDeclaration("self_attn.v", "self_attn.out"),)

    @classmethod
    def resolve_checkpoint_map(cls, target_model=None):
        if target_model is None:
            return super().resolve_checkpoint_map()
        return {
            "^" + key.replace(".", r"\.") + "$": value for key, value in release_names(target_model.config).items()
        }
