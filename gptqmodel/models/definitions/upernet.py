# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.upernet.checkpoint import checkpoint_key
from .convnext import ConvNextQModel


class UperNetQModel(ConvNextQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.upernet.configuration.UperNetConfig",
        model_class="gptqmodel.models.ports.upernet.modeling.UperNetForSemanticSegmentation",
        processor_class="gptqmodel.models.ports.segformer.processing.SegformerProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    modality = [MODALITY.SEMANTIC_SEGMENTATION]
    calibration_device_modules = ("backbone.embeddings",)
    module_tree = ["backbone", *ConvNextQModel.module_tree]
    lm_head = "decode_head.classifier"
