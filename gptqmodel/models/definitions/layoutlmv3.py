# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.chinese_clip.checkpoint import checkpoint_key
from .vit import ViTQModel


class LayoutLMv3QModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.layoutlmv3.configuration.LayoutLMv3Config",
        model_class="gptqmodel.models.ports.layoutlmv3.modeling.LayoutLMv3Model",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_processor = False
    modality = []
    calibration_device_modules = ("layoutlmv3",)
    lm_head = "layoutlmv3.LayerNorm"
    module_tree = ["layoutlmv3", "encoder", "layer", "#", {
        "attention": {
            "self": ("q:0", "k:0", "v:0"),
            "output": ("out:1", "LayerNorm:!"),
        },
        "intermediate": ("up:2",),
        "output": ("down:3", "LayerNorm:!"),
    }]


class LayoutLMv3TokenQModel(LayoutLMv3QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        LayoutLMv3QModel.loader,
        model_class="gptqmodel.models.ports.layoutlmv3.modeling.LayoutLMv3ForTokenClassification",
    )


class LayoutLMv3QAModel(LayoutLMv3QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        LayoutLMv3QModel.loader,
        model_class="gptqmodel.models.ports.layoutlmv3.modeling.LayoutLMv3ForQuestionAnswering",
    )


class LayoutLMv3SequenceQModel(LayoutLMv3QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        LayoutLMv3QModel.loader,
        model_class="gptqmodel.models.ports.layoutlmv3.modeling.LayoutLMv3ForSequenceClassification",
    )
