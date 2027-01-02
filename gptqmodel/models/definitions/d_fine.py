# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize D-FINE's intra-scale attention and feed-forward projections."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.d_fine.checkpoint import checkpoint_key, feature_key


class DFineQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.d_fine.configuration.DFineConfig",
        model_class="gptqmodel.models.ports.d_fine.modeling.DFineForObjectDetection",
        processor_class="gptqmodel.models.ports.d_fine.processing.DFineProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    require_load_tokenizer = False
    modality = []
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("model.backbone", "model.encoder_input_proj")
    lm_head = "model.enc_score_head"
    module_tree = ["model", "encoder", "layers", "#", {
        "input_layernorm:!": (),
        "self_attn": ("q:0", "k:0", "v:1", "out:2"),
        "pre_mlp_layernorm:!": (),
        "mlp": ("up:3", "down:4"),
    }]

    def awq_fold_declarations(self, layer):
        return []


class DFineFeaturesQModel(DFineQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        DFineQModel.loader,
        model_class="gptqmodel.models.ports.d_fine.features.DFineModel",
        checkpoint_key_for_load=feature_key,
    )
    checkpoint_key_for_load = staticmethod(feature_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
