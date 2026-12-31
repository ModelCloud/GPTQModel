# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize LightGlue graph blocks."""

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.lightglue.checkpoint import checkpoint_key


class LightGlueQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.lightglue.configuration.LightGlueConfig",
        model_class="gptqmodel.models.ports.lightglue.modeling.LightGlueForKeypointMatching",
        processor_class="gptqmodel.models.ports.lightglue.processing.LightGlueProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    require_load_tokenizer = False
    modality = [MODALITY.KEYPOINT_MATCHING]
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("keypoint_detector","positional_encoder")
    lm_head = "match_assignment_layers"
    module_tree = ["encoder", "layers", "#", {
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "mlp": ("up:2", "layernorm:!", "down:3"),
        "cross_attn": ("q:4", "k:4", "v:4", "out:5"),
        "cross_mlp": ("up:6", "layernorm:!", "down:7"),
    }]

    def awq_fold_declarations(self, layer):
        return []
