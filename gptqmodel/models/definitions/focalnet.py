# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.focalnet.checkpoint import checkpoint_key
from .vit import ViTQModel


class FocalNetQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = frozenset()

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.focalnet.configuration.FocalNetConfig",
        model_class="gptqmodel.models.ports.focalnet.modeling.FocalNetForImageClassification",
        processor_class="gptqmodel.models.ports.dinov2.processing.Dinov2Processor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_device_modules = ("embeddings",)
    module_tree = ["encoder", "layers", "#", {
        "downsample:!": (),
        "norm1:!": (),
        # The joint input includes three scalar gates, so its output width is unaligned.
        # The depthwise focal convs and the 1x1 context conv stay in the source dtype.
        "modulation": ("projection_in:!", "focal_layers:!", "projection_context:!", "projection_out:0"),
        "norm2:!": (),
        "mlp": ("up:1", "down:2"),
    }]


class FocalNetFeaturesQModel(FocalNetQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = frozenset()

    loader = replace(
        FocalNetQModel.loader,
        model_class="gptqmodel.models.ports.focalnet.modeling.FocalNetModel",
    )
    modality = []
    lm_head = "layernorm"


class FocalNetMaskedQModel(FocalNetFeaturesQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = frozenset()
    loader = replace(FocalNetQModel.loader, model_class="gptqmodel.models.ports.focalnet.modeling.FocalNetForMaskedImageModeling")
    lm_head = "decoder"


class FocalNetBackboneQModel(FocalNetFeaturesQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = frozenset()
    loader = replace(FocalNetQModel.loader, model_class="gptqmodel.models.ports.focalnet.modeling.FocalNetBackbone")
