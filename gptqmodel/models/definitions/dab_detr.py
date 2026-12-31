# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.dab_detr.checkpoint import checkpoint_key
from .d_fine import DFineQModel


class DabDetrQModel(DFineQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.dab_detr.configuration.DabDetrConfig",
        model_class="gptqmodel.models.ports.dab_detr.modeling.DabDetrForObjectDetection",
        processor_class="gptqmodel.models.ports.conditional_detr.processing.ConditionalDetrProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_device_modules = ("model.backbone", "model.input_projection", "model.encoder.query_scale")
    lm_head = "class_labels_classifier"
    module_tree = ["model", "encoder", "layers", "#", {
        "input_layernorm:!": (),
        "self_attn": ("q:0", "k:0", "v:1", "out:2"),
        "pre_mlp_layernorm:!": (),
        "mlp": ("up:3", "act_fn:!", "down:4"),
    }]
