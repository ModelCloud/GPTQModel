# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.chinese_clip.checkpoint import checkpoint_key
from .vit import ViTQModel


class VisualBertQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.visual_bert.configuration.VisualBertConfig",
        model_class="gptqmodel.models.ports.visual_bert.modeling.VisualBertForQuestionAnswering",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_processor = False
    modality = []
    calibration_device_modules = ("visual_bert.embeddings",)
    lm_head = "cls"
    module_tree = ["visual_bert", "encoder", "layer", "#", {
        "attention": {
            "self": ("q:0", "k:0", "v:0"),
            "output": ("out:1", "LayerNorm:!"),
        },
        "intermediate": ("up:2",),
        "output": ("down:3", "LayerNorm:!"),
    }]


class VisualBertReasoningQModel(VisualBertQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        VisualBertQModel.loader,
        model_class="gptqmodel.models.ports.visual_bert.modeling.VisualBertForVisualReasoning",
    )


class VisualBertMultipleChoiceQModel(VisualBertQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        VisualBertQModel.loader,
        model_class="gptqmodel.models.ports.visual_bert.modeling.VisualBertForMultipleChoice",
    )


def feature_key(name):
    return checkpoint_key(name.removeprefix("visual_bert."))


class VisualBertFeaturesQModel(VisualBertQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        VisualBertQModel.loader,
        model_class="gptqmodel.models.ports.visual_bert.modeling.VisualBertModel",
        checkpoint_key_for_load=feature_key,
    )
    checkpoint_key_for_load = staticmethod(feature_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    calibration_device_modules = ("embeddings",)
    lm_head = "pooler"
    module_tree = VisualBertQModel.module_tree[1:]


class VisualBertPreTrainingQModel(VisualBertQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        VisualBertQModel.loader,
        model_class="gptqmodel.models.ports.visual_bert.modeling.VisualBertForPreTraining",
    )
    lm_head = "cls.predictions.decoder"
