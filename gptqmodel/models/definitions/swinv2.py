# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the final Swinv2 stage for classification, feature extraction or reconstruction."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.swinv2.checkpoint import checkpoint_key


class Swinv2QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.swinv2.configuration.Swinv2Config",
        model_class="gptqmodel.models.ports.swinv2.modeling.Swinv2ForImageClassification",
        processor_class="gptqmodel.models.ports.swin.processing.SwinProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    require_load_tokenizer = False
    modality = [MODALITY.IMAGE_CLASSIFICATION]
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("encoder.patch_embedding", "encoder.stages.0", "encoder.stages.1", "encoder.stages.2")
    lm_head = "classifier"
    module_tree = ["encoder", "stages", "3", "layers", "#", {
        "post_self_attn_layernorm:!": (),
        "self_attn:!": ("q:0", "k:0", "v:0", "out:1", "position_bias.up:!", "position_bias.down:!"),
        "post_feedforward_layernorm:!": (),
        "mlp": ("up:2", "down:3"),
    }]

    def awq_fold_declarations(self, layer):
        return []


class Swinv2FeaturesQModel(Swinv2QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = replace(Swinv2QModel.loader, model_class="gptqmodel.models.ports.swinv2.modeling.Swinv2Model")
    modality = []
    lm_head = "final_layernorm"


class Swinv2BackboneQModel(Swinv2QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = replace(Swinv2QModel.loader, model_class="gptqmodel.models.ports.swinv2.modeling.Swinv2Backbone")
    modality = []


class Swinv2MaskedQModel(Swinv2QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = replace(
        Swinv2QModel.loader,
        model_class="gptqmodel.models.ports.swinv2.modeling.Swinv2ForMaskedImageModeling",
    )
    modality = [MODALITY.MASKED_IMAGE_MODELING]
    lm_head = "decoder.0"


def swinv2_definition(architectures):
    if architectures and list(architectures) == ["Swinv2Backbone"]:
        return Swinv2BackboneQModel
    if architectures and list(architectures) == ["Swinv2Model"]:
        return Swinv2FeaturesQModel
    if architectures and list(architectures) == ["Swinv2ForMaskedImageModeling"]:
        return Swinv2MaskedQModel
    if architectures and list(architectures) != ["Swinv2ForImageClassification"]:
        raise ValueError(f"Unsupported SwinV2 architecture {architectures}")
    return Swinv2QModel
