# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.deformable_detr.checkpoint import checkpoint_key
from .d_fine import DFineQModel


class DeformableDetrQModel(DFineQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.deformable_detr.configuration.DeformableDetrConfig",
        model_class="gptqmodel.models.ports.deformable_detr.modeling.DeformableDetrForObjectDetection",
        processor_class="gptqmodel.models.ports.conditional_detr.processing.ConditionalDetrProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_device_modules = ("model.backbone", "model.input_projection")
    lm_head = "class_labels_classifier"
    module_tree = ["model", "encoder", "layers", "#", {
        "input_layernorm:!": (),
        "self_attn": ("v:0", "offset_projection:!", "weight_projection:!", "out:1"),
        "pre_mlp_layernorm:!": (),
        "mlp": ("up:2", "down:3"),
    }]
