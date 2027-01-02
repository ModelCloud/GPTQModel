# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.lxmert.checkpoint import checkpoint_key
from .vit import ViTQModel


class LxmertQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.lxmert.configuration.LxmertConfig",
        model_class="gptqmodel.models.ports.lxmert.modeling.LxmertForQuestionAnswering",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_processor = False
    modality = []
    calibration_device_modules = ("lxmert.embeddings",)
    lm_head = "answer_head"
    module_tree = ["lxmert", "encoder", "layer", "#", {
        "attention": {
            "self": ("q:0", "k:0", "v:0"),
            "output": ("out:1", "LayerNorm:!"),
        },
        "intermediate": ("up:2",),
        "output": ("down:3", "LayerNorm:!"),
    }]


def feature_key(name):
    return checkpoint_key(name.removeprefix("lxmert."))


class LxmertFeaturesQModel(LxmertQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.lxmert.configuration.LxmertConfig",
        model_class="gptqmodel.models.ports.lxmert.modeling.LxmertModel",
        checkpoint_key_for_load=feature_key,
    )
    checkpoint_key_for_load = staticmethod(feature_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    calibration_device_modules = ("embeddings",)
    lm_head = "pooler"
    module_tree = LxmertQModel.module_tree[1:]


class LxmertPreTrainingQModel(LxmertQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(LxmertQModel.loader, model_class="gptqmodel.models.ports.lxmert.modeling.LxmertForPreTraining")
    lm_head = "cls.predictions.decoder"
