# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the final Segformer encoder stage."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.segformer.checkpoint import checkpoint_key


class SegformerQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.segformer.configuration.SegformerConfig",
        model_class="gptqmodel.models.ports.segformer.modeling.SegformerForSemanticSegmentation",
        processor_class="gptqmodel.models.ports.segformer.processing.SegformerProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    require_load_tokenizer = False
    modality = [MODALITY.SEMANTIC_SEGMENTATION]
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("encoder.stages.0", "encoder.stages.1", "encoder.stages.2",
                                  "encoder.stages.3.patch_embedding", "encoder.stages.3.patch_norm")
    lm_head = "decode_head.classifier"
    module_tree = ["encoder", "stages", "3", "layers", "#", {
        "input_layernorm:!": (),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "pre_mlp_layernorm:!": (),
        "mlp": ("up:2", "depthwise:!", "down:3"),
    }]

    def awq_fold_declarations(self, layer):
        return []


class SegformerClassificationQModel(SegformerQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        SegformerQModel.loader,
        model_class="gptqmodel.models.ports.segformer.modeling.SegformerForImageClassification",
    )
    modality = [MODALITY.IMAGE_CLASSIFICATION]
    lm_head = "classifier"


class SegformerFeaturesQModel(SegformerQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(SegformerQModel.loader, model_class="gptqmodel.models.ports.segformer.modeling.SegformerModel")
    modality = []
    lm_head = "encoder.stages.3.norm"


def segformer_definition(architectures):
    if architectures and list(architectures) == ["SegformerModel"]:
        return SegformerFeaturesQModel
    if architectures and list(architectures) == ["SegformerForImageClassification"]:
        return SegformerClassificationQModel
    if architectures and list(architectures) != ["SegformerForSemanticSegmentation"]:
        raise ValueError("Unsupported SegFormer architecture")
    return SegformerQModel
