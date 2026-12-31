# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize VideoMAE encoder blocks."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.videomae.checkpoint import checkpoint_key
from .vit import ViTQModel


class VideoMAEQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION, caps.TRAIT.VIDEO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.videomae.configuration.VideoMAEConfig",
        model_class="gptqmodel.models.ports.videomae.modeling.VideoMAEForVideoClassification",
        processor_class="gptqmodel.models.ports.videomae.processing.VideoMAEProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    modality = [MODALITY.VIDEO_CLASSIFICATION]
    calibration_device_modules = ("videomae.embedder",)
    module_tree = ["videomae", *ViTQModel.module_tree[1:]]


class VideoMAEFeaturesQModel(VideoMAEQModel):
    TRAITS = frozenset({caps.TRAIT.VISION, caps.TRAIT.VIDEO})
    SUPPORTS = caps.SDPA

    loader = replace(
        VideoMAEQModel.loader,
        model_class="gptqmodel.models.ports.videomae.modeling.VideoMAEModel",
    )
    modality = []
    lm_head = "videomae.final_layernorm"


class VideoMAEPreTrainingQModel(VideoMAEQModel):
    TRAITS = frozenset({caps.TRAIT.VISION, caps.TRAIT.VIDEO})
    SUPPORTS = caps.SDPA

    loader = replace(
        VideoMAEQModel.loader,
        model_class="gptqmodel.models.ports.videomae.modeling.VideoMAEForPreTraining",
    )
    modality = [MODALITY.MASKED_VIDEO_MODELING]
    lm_head = "decoder.prediction"


def videomae_definition(architectures):
    if architectures and list(architectures) == ["VideoMAEModel"]:
        return VideoMAEFeaturesQModel
    if architectures and list(architectures) == ["VideoMAEForPreTraining"]:
        return VideoMAEPreTrainingQModel
    if architectures and list(architectures) != ["VideoMAEForVideoClassification"]:
        raise ValueError("Unsupported VideoMAE architecture")
    return VideoMAEQModel
