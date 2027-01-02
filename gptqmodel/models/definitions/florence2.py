# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the BART decoder in native Florence-2 checkpoints."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.florence2.checkpoint import checkpoint_key


class Florence2QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.florence2.Florence2Config",
        model_class="gptqmodel.models.ports.florence2.Florence2ForConditionalGeneration",
        processor_class="gptqmodel.models.ports.florence2.Florence2Processor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    modality = [MODALITY.IMAGE_TO_TEXT]
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = (
        "model.vision_tower", "model.multi_modal_projector", "model.language_model.encoder",
        "model.language_model.decoder.token_embedding", "model.language_model.decoder.embed_positions",
        "model.language_model.decoder.layernorm_embedding", "model.language_model.shared",
    )
    module_tree = ["model", "language_model", "decoder", "layers", "#", {
        "self_attn_layer_norm:!": (), "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "cross_attn_layer_norm:!": (), "cross_attn": ("q:2", "k:3", "v:3", "out:4"),
        "final_layernorm:!": (), "up": ("up:5",), "down": ("down:6",),
    }]

    def awq_fold_declarations(self, layer):
        return []


class Florence2FeaturesQModel(Florence2QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(Florence2QModel.loader, model_class="gptqmodel.models.ports.florence2.Florence2Model")
    lm_head = "model.language_model.shared"
