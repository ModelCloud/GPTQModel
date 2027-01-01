# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.levit.checkpoint import checkpoint_key
from .vit import ViTQModel


class LevitQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.levit.configuration.LevitConfig",
        model_class="gptqmodel.models.ports.levit.modeling.LevitForImageClassificationWithTeacher",
        processor_class="gptqmodel.models.ports.convnext.processing.ConvNextProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_device_modules = ("embedder", "stages.0", "stages.1")
    module_tree = ["stages", "2", "layers", "#", {
        "self_attn": ("fused_qkv:0", "qkv_norm:!", "out:1", "out_norm:!"),
        "mlp": ("up:2", "up_norm:!", "down:3", "down_norm:!"),
    }]


class LevitFeaturesQModel(LevitQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = replace(
        LevitQModel.loader,
        model_class="gptqmodel.models.ports.levit.modeling.LevitModel",
    )
    modality = []
    lm_head = "stages.2.transition"


class LevitClassificationQModel(LevitQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = replace(
        LevitQModel.loader,
        model_class="gptqmodel.models.ports.levit.modeling.LevitForImageClassification",
    )


def levit_definition(architectures):
    if architectures and list(architectures) == ["LevitModel"]:
        return LevitFeaturesQModel
    if architectures and list(architectures) == ["LevitForImageClassification"]:
        return LevitClassificationQModel
    if architectures and list(architectures) != ["LevitForImageClassificationWithTeacher"]:
        raise ValueError("Unsupported LeViT architecture")
    return LevitQModel
