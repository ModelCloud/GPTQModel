# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize M2M100 and dense NLLB decoders from paired translations."""

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import DecoderCheckpointLoader
from ..ports.m2m100.checkpoint import LAZY_CHECKPOINT_ALIASES, checkpoint_key, checkpoint_key_for_lazy_load


class M2M100QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.m2m100.configuration.M2M100Config",
        model_class="gptqmodel.models.ports.m2m100.modeling.M2M100ForConditionalGeneration",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key_for_lazy_load)
    lazy_checkpoint_aliases = LAZY_CHECKPOINT_ALIASES
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    pre_lm_head_norm_module = "model.decoder.final_layernorm"
    module_tree = ["model", "decoder", "layers", "#", {
        "input_layernorm:!": (),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "cross_attn_layer_norm:!": (),
        "cross_attn": ("q:2", "k:3", "v:3", "out:4"),
        "pre_mlp_layernorm:!": (),
        "mlp": ("up:5", "down:6"),
    }]

    @classmethod
    def get_base_modules(cls, model):
        return [*super().get_base_modules(model), "model.encoder"]

    def awq_fold_declarations(self, layer):
        return []
