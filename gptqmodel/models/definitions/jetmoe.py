# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


def _expert_pair():
    return {
        "router": ("layer:!",),
        "input_linear": {"#": ("linear:0",)},
        "output_linear": {"#": ("linear:1",)},
    }


class JetMoeQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.jetmoe.JetMoeConfig",
        model_class="gptqmodel.models.ports.jetmoe.JetMoeForCausalLM",
    )
    fusable = None
    dynamic_expert_index = "num_local_experts"
    pre_lm_head_norm_module = "model.norm"
    # Both the query/output banks and feed-forward banks have distinct token routes.
    module_tree = [
        "model", "layers", "#", {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": {"kv_proj": ("kv_proj:0",), "experts:!": _expert_pair()},
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:!": _expert_pair(),
        },
    ]

    @staticmethod
    def after_defuser_conversion(model):
        from gptqmodel_torch.defusing.modeling.runtime_defusion import patch_parallel_experts

        from ..ports.jetmoe import JetMoeExpertLinear

        for module in list(model.modules()):
            if isinstance(module, JetMoeExpertLinear):
                patch_parallel_experts(module)


class JetMoeClassificationQModel(JetMoeQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT, caps.TRAIT.MOE})
    SUPPORTS = JetMoeQModel.SUPPORTS

    loader = replace(
        JetMoeQModel.loader,
        model_class="gptqmodel.models.ports.jetmoe.JetMoeForSequenceClassification",
    )
    lm_head = "score"
