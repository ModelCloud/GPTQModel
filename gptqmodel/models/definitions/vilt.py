# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the joint ViLT encoder."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.vilt.checkpoint import checkpoint_key, encoder_key
from .vit import ViTQModel


class ViltQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.vilt.configuration.ViltConfig",
        model_class="gptqmodel.models.ports.vilt.modeling.ViltForQuestionAnswering",
        processor_class="gptqmodel.models.ports.vilt.processing.ViltProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_tokenizer = True
    modality = []
    calibration_device_modules = ("vilt.embedder",)
    module_tree = ["vilt", *ViTQModel.module_tree[1:]]


class ViltPairQModel(ViltQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = replace(
        ViltQModel.loader,
        model_class="gptqmodel.models.ports.vilt.modeling.ViltForImagesAndTextClassification",
        processor_class="gptqmodel.models.ports.vilt.processing.ViltPairProcessor",
    )


class ViltRetrievalQModel(ViltQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = replace(
        ViltQModel.loader,
        model_class="gptqmodel.models.ports.vilt.modeling.ViltForImageAndTextRetrieval",
    )


class ViltFeaturesQModel(ViltQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = replace(
        ViltQModel.loader,
        model_class="gptqmodel.models.ports.vilt.modeling.ViltModel",
        checkpoint_key_for_load=encoder_key,
    )
    checkpoint_key_for_load = staticmethod(encoder_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_tokenizer = False
    require_load_processor = False
    calibration_device_modules = ("embedder",)
    module_tree = ViltQModel.module_tree[1:]
