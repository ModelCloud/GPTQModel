# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.sam.checkpoint import checkpoint_key
from .vit import ViTQModel


class SamQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    modality = [MODALITY.INSTANCE_SEGMENTATION]
    lm_head = "mask_decoder"
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.sam.configuration.SamConfig",
        model_class="gptqmodel.models.ports.sam.modeling.SamModel",
        processor_class="gptqmodel.models.ports.sam.processing.SamProcessor",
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


class SamHQQModel(SamQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.sam.configuration.SamHQConfig",
        model_class="gptqmodel.models.ports.sam.modeling.SamHQModel",
        processor_class="gptqmodel.models.ports.sam.processing.SamProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )


class SamVisionQModel(SamQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    modality = []
    lm_head = "neck"
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.sam.configuration.SamVisionConfig",
        model_class="gptqmodel.models.ports.sam.modeling.SamVisionModel",
        processor_class=SamQModel.loader.processor_class,
        checkpoint_key_for_load=checkpoint_key,
    )


class SamHQVisionQModel(SamVisionQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.sam.configuration.SamHQVisionConfig",
        model_class="gptqmodel.models.ports.sam.modeling.SamHQVisionModel",
        processor_class=SamQModel.loader.processor_class,
        checkpoint_key_for_load=checkpoint_key,
    )
