# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the final Swin stage."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.swin.checkpoint import checkpoint_key


class SwinQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.swin.configuration.SwinConfig",
        model_class="gptqmodel.models.ports.swin.modeling.SwinForImageClassification",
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
        "input_layernorm:!": (),
        "self_attn:!": ("q:0", "k:0", "v:0", "out:1"),
        "pre_mlp_layernorm:!": (),
        "mlp": ("up:2", "down:3"),
    }]

    def awq_fold_declarations(self, layer):
        return []


class SwinFeaturesQModel(SwinQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(SwinQModel.loader, model_class="gptqmodel.models.ports.swin.modeling.SwinModel")
    modality = []
    lm_head = "final_layernorm"


class SwinMaskedQModel(SwinQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        SwinQModel.loader,
        model_class="gptqmodel.models.ports.swin.modeling.SwinForMaskedImageModeling",
    )
    modality = [MODALITY.MASKED_IMAGE_MODELING]
    lm_head = "decoder.0"


def swin_definition(architectures):
    if architectures and list(architectures) == ["SwinModel"]:
        return SwinFeaturesQModel
    if architectures and list(architectures) == ["SwinForMaskedImageModeling"]:
        return SwinMaskedQModel
    if architectures and list(architectures) != ["SwinForImageClassification"]:
        raise ValueError(f"Unsupported Swin architecture {architectures}")
    return SwinQModel
