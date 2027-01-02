# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.seggpt.checkpoint import checkpoint_key
from .vit import ViTQModel


class SegGptQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    modality = [MODALITY.SEMANTIC_SEGMENTATION]
    lm_head = "decoder"
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.seggpt.configuration.SegGptConfig",
        model_class="gptqmodel.models.ports.seggpt.modeling.SegGptForImageSegmentation",
        processor_class="gptqmodel.models.ports.seggpt.processing.SegGptProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_device_modules = ("embeddings",)
    module_tree = ["encoder", "layers", "#", {
        "input_layernorm:!": (),
        "self_attn": ("fused_qkv:0", "out:1"),
        "post_attn_layernorm:!": (),
        "mlp": ("up:2", "down:3"),
    }]


class SegGptFeaturesQModel(SegGptQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = replace(SegGptQModel.loader, model_class="gptqmodel.models.ports.seggpt.modeling.SegGptModel")
    modality = []
    lm_head = "encoder.layernorm"
