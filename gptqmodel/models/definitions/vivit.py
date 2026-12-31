# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize ViViT encoder blocks."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.vivit.checkpoint import checkpoint_key
from .vit import ViTQModel


class VivitQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION, caps.TRAIT.VIDEO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.vivit.configuration.VivitConfig",
        model_class="gptqmodel.models.ports.vivit.modeling.VivitForVideoClassification",
        processor_class="gptqmodel.models.ports.vivit.processing.VivitProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    modality = [MODALITY.VIDEO_CLASSIFICATION]
    calibration_device_modules = ("vivit.embedder",)
    module_tree = ["vivit", *ViTQModel.module_tree[1:]]


class VivitFeaturesQModel(VivitQModel):
    TRAITS = frozenset({caps.TRAIT.VISION, caps.TRAIT.VIDEO})
    SUPPORTS = caps.SDPA

    loader = replace(VivitQModel.loader, model_class="gptqmodel.models.ports.vivit.modeling.VivitModel")
    modality = []
    lm_head = "vivit.final_layernorm"


def vivit_definition(architectures):
    if architectures and list(architectures) == ["VivitModel"]:
        return VivitFeaturesQModel
    if architectures and list(architectures) != ["VivitForVideoClassification"]:
        raise ValueError("Unsupported ViViT architecture")
    return VivitQModel
