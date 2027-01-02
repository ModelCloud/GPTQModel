# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.convnext.checkpoint import checkpoint_key
from .vit import ViTQModel


class ConvNextQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = frozenset()

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.convnext.configuration.ConvNextConfig",
        model_class="gptqmodel.models.ports.convnext.modeling.ConvNextForImageClassification",
        processor_class="gptqmodel.models.ports.convnext.processing.ConvNextProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_device_modules = ("embeddings",)
    # The depthwise 7x7 conv and the stage-entry downsampling conv stay in the
    # source dtype; only the pointwise MLP is quantized.
    module_tree = ["encoder", "layers", "#", {
        "downsampling_layer:!": (),
        "dwconv:!": (),
        "layernorm:!": (),
        "mlp": ("up:0", "down:1"),
    }]


class ConvNextFeaturesQModel(ConvNextQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = frozenset()

    loader = replace(
        ConvNextQModel.loader,
        model_class="gptqmodel.models.ports.convnext.modeling.ConvNextModel",
    )
    modality = []
    lm_head = "layernorm"


class ConvNextV2QModel(ConvNextQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = frozenset()

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.convnext.configuration.ConvNextV2Config",
        model_class="gptqmodel.models.ports.convnext.modeling.ConvNextV2ForImageClassification",
        processor_class="gptqmodel.models.ports.convnext.processing.ConvNextProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )


class ConvNextV2FeaturesQModel(ConvNextFeaturesQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = frozenset()

    loader = replace(
        ConvNextV2QModel.loader,
        model_class="gptqmodel.models.ports.convnext.modeling.ConvNextV2Model",
    )


class ConvNextBackboneQModel(ConvNextFeaturesQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = frozenset()

    loader = replace(
        ConvNextQModel.loader,
        model_class="gptqmodel.models.ports.convnext.modeling.ConvNextBackbone",
    )
    lm_head = "hidden_states_norms"


class ConvNextV2BackboneQModel(ConvNextBackboneQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = frozenset()

    loader = replace(
        ConvNextV2QModel.loader,
        model_class="gptqmodel.models.ports.convnext.modeling.ConvNextV2Backbone",
    )
