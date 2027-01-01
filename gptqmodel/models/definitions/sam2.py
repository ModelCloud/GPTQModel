# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.sam2.checkpoint import checkpoint_key, vision_checkpoint_key
from .vit import ViTQModel


class Sam2QModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    modality = [MODALITY.INSTANCE_SEGMENTATION]
    lm_head = "mask_decoder"
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.sam2.configuration.Sam2Config",
        model_class="gptqmodel.models.ports.sam2.modeling.Sam2Model",
        processor_class="gptqmodel.models.ports.dinov2.processing.Dinov2Processor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_device_modules = ("embeddings",)
    module_tree = ["encoder", "layers", "#", {
        "input_layernorm:!": (),
        "residual_projection:!": (),
        "self_attn": ("fused_qkv:0", "out:1"),
        "post_attn_layernorm:!": (),
        "mlp": ("up:2", "down:3"),
    }]


class Sam2VisionQModel(Sam2QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    modality = []
    lm_head = "neck"
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.sam2.configuration.Sam2VisionConfig",
        model_class="gptqmodel.models.ports.sam2.modeling.Sam2VisionModel",
        processor_class=Sam2QModel.loader.processor_class,
        checkpoint_key_for_load=vision_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(vision_checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(vision_checkpoint_key)
