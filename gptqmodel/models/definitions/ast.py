# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize AST audio encoder projections."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.ast.checkpoint import checkpoint_key


class ASTQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.ast.configuration.ASTConfig",
        model_class="gptqmodel.models.ports.ast.modeling.ASTForAudioClassification",
        processor_class="gptqmodel.models.ports.ast.processing.ASTProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    require_load_tokenizer = False
    modality = []
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("embedder",)
    lm_head = "classifier"
    module_tree = ["encoder", "layers", "#", {
        "input_layernorm:!": (),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "post_attn_layernorm:!": (),
        "mlp": ("up:2", "down:3"),
    }]

    def awq_fold_declarations(self, layer):
        return []


class ASTFeaturesQModel(ASTQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = replace(ASTQModel.loader, model_class="gptqmodel.models.ports.ast.modeling.ASTModel")
    modality = []
    lm_head = "final_layernorm"
