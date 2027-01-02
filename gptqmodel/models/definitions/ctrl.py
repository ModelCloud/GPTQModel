# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

from gptqmodel import capabilities as caps
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

from ..base import BaseQModel
from ..local import LocalModelLoader


class CTRLQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.ctrl.CTRLConfig",
        model_class="gptqmodel.models.ports.ctrl.CTRLLMHeadModel",
    )
    pre_lm_head_norm_module = "transformer.layernorm"
    module_tree = ["transformer", "h", "#", {
        "layernorm1": ("layernorm1:!:norm",),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "layernorm2": ("layernorm2:!:norm",),
        "mlp": ("0:0", "2:1"),
    }]

    def awq_fold_declarations(self, layer):
        return []


def classification_key(name):
    if name == "classifier.weight":
        return "score.weight"
    return canonicalize_checkpoint_key(name)


class CTRLClassificationQModel(CTRLQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        CTRLQModel.loader,
        model_class="gptqmodel.models.ports.ctrl.CTRLForSequenceClassification",
        checkpoint_key_for_load=classification_key,
    )
    checkpoint_key_for_load = staticmethod(classification_key)
    checkpoint_key_for_lazy_load = staticmethod(classification_key)
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    lm_head = "score"
