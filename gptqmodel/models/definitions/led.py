# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize all LED text-decoder attention and MLP projections."""

from dataclasses import replace

from gptqmodel import capabilities as caps
from gptqmodel_torch.checkpoint_keys import BART_SHARED_EMBEDDING_ALIASES

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.led.checkpoint import LAZY_CHECKPOINT_ALIASES, checkpoint_key


class LEDQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.led.configuration.LEDConfig",
        model_class="gptqmodel.models.ports.led.modeling.LEDForConditionalGeneration",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = (
        # Capture materializes base modules on CPU. Move the source of both
        # tied token tables before materializing either consumer on the GPU.
        "model.shared", "model.encoder", "model.decoder.token_embedding", "model.decoder.position_embedding",
        "model.decoder.token_embedding_layernorm",
    )
    module_tree = ["model", "decoder", "layers", "#", {
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "self_attn_layer_norm:!": (),
        "cross_attn": ("q:2", "k:3", "v:3", "out:4"),
        "cross_attn_layer_norm:!": (),
        "mlp": ("up:5", "down:6"),
        "final_layernorm:!": (),
    }]

    @classmethod
    def get_lazy_checkpoint_aliases(cls, config):
        if config.tie_word_embeddings:
            return (*BART_SHARED_EMBEDDING_ALIASES, *LAZY_CHECKPOINT_ALIASES)
        return ()

    def awq_fold_declarations(self, layer):
        return []


class LEDQuestionAnsweringQModel(LEDQModel):
    TRAITS = frozenset({caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = replace(LEDQModel.loader, model_class="gptqmodel.models.ports.led.modeling.LEDForQuestionAnswering")
    # The shared decoder vocabulary remains tied independently of the span projection.
    lm_head = "model.decoder.token_embedding"
