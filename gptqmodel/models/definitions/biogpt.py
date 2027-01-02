# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class BioGptQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    lazy_checkpoint_aliases = (
        (r"\.up\.", ".fc1."),
        (r"\.down\.", ".fc2."),
    )
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.biogpt.BioGptConfig",
        model_class="gptqmodel.models.ports.biogpt.BioGptForCausalLM",
    )
    lm_head = "output_projection"
    pre_lm_head_norm_module = "biogpt.layer_norm"
    module_tree = ["biogpt", "layers", "#", {
        "self_attn_layer_norm": ("self_attn_layer_norm:!:norm",),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "final_layernorm": ("final_layernorm:!:norm",),
        "up": ("up",),
        "down": ("down",),
    }]

    def awq_fold_declarations(self, layer):
        # GELU is not positively homogeneous.
        return []


class BioGptSequenceClassificationQModel(BioGptQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = replace(
        BioGptQModel.loader,
        model_class="gptqmodel.models.ports.biogpt.BioGptForSequenceClassification",
    )
    lm_head = "score"
    calibration_inputs = "tensor_kwargs"


class BioGptTokenClassificationQModel(BioGptSequenceClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = replace(
        BioGptQModel.loader,
        model_class="gptqmodel.models.ports.biogpt.BioGptForTokenClassification",
    )
    lm_head = "classifier"


def biogpt_definition(architectures):
    if architectures == ["BioGptForTokenClassification"]:
        return BioGptTokenClassificationQModel
    if architectures == ["BioGptForSequenceClassification"]:
        return BioGptSequenceClassificationQModel
    return BioGptQModel
