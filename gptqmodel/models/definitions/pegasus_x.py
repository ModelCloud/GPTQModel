# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the ten Pegasus-X decoder linears per layer."""

from gptqmodel import capabilities as caps
from gptqmodel_torch.checkpoint_keys import BART_SHARED_EMBEDDING_ALIASES

from ..base import BaseQModel
from ..local import DecoderCheckpointLoader
from ..ports.pegasus_x.checkpoint import checkpoint_key


class PegasusXQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.pegasus_x.configuration.PegasusXConfig",
        model_class="gptqmodel.models.ports.pegasus_x.modeling.PegasusXForConditionalGeneration",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("model.shared", "model.encoder", "model.decoder.token_embedding")
    module_tree = ["model", "decoder", "layers", "#", {
        "input_layernorm:!": (),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "cross_attn_layer_norm:!": (),
        "cross_attn": ("q:2", "k:3", "v:3", "out:4"),
        "pre_mlp_layernorm:!": (),
        "mlp": ("up:5", "down:6"),
    }]

    @classmethod
    def get_lazy_checkpoint_aliases(cls, config):
        return BART_SHARED_EMBEDDING_ALIASES if config.tie_word_embeddings else ()

    def awq_fold_declarations(self, layer):
        return []
