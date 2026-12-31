# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize SuperGlue graph blocks."""

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.superglue.checkpoint import checkpoint_key


class SuperGlueQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.superglue.configuration.SuperGlueConfig",
        model_class="gptqmodel.models.ports.superglue.modeling.SuperGlueForKeypointMatching",
        processor_class="gptqmodel.models.ports.superglue.processing.SuperGlueProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    require_load_tokenizer = False
    modality = [MODALITY.KEYPOINT_MATCHING]
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("keypoint_detector","keypoint_encoder")
    lm_head = "final_projection.final_proj"
    module_tree = ["gnn", "layers", "#", {
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "mlp": ("up:2", "batch_norm:!", "down:3"),
    }]

    def awq_fold_declarations(self, layer):
        return []
