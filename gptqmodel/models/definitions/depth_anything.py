# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the DINOv2 transformer blocks of Depth Anything."""

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.depth_anything.checkpoint import checkpoint_key


class DepthAnythingQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.depth_anything.configuration.DepthAnythingConfig",
        model_class="gptqmodel.models.ports.depth_anything.modeling.DepthAnythingForDepthEstimation",
        processor_class="gptqmodel.models.ports.depth_anything.processing.DepthAnythingProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    require_load_tokenizer = False
    modality = [MODALITY.IMAGE_TO_DEPTH]
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("backbone.embedder",)
    lm_head = "depth_head"
    module_tree = ["backbone", "encoder", "layers", "#", {
        "input_layernorm:!": (),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "attn_scale:!": (),
        "post_attn_layernorm:!": (),
        "mlp": ("up:2", "down:3"),
        "mlp_scale:!": (),
    }]

    def awq_fold_declarations(self, layer):
        return []
