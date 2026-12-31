# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the squeezed SEW-D Transformer using plain AWQ or GPTQ."""

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.sew_d.checkpoint import checkpoint_key
from .wav2vec2 import Wav2Vec2CTCQModel


class SEWDCTCQModel(Wav2Vec2CTCQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.EAGER

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.sew_d.configuration.SEWDConfig",
        model_class="gptqmodel.models.ports.sew_d.modeling.SEWDForCTC",
        processor_class="gptqmodel.models.ports.sew_d.processing.SEWDProcessor",
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    module_tree = ["sew_d", "encoder", "layers", "#", {
        "self_attn_layer_norm:!": (),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "self_attn.q_position:!": (),
        "self_attn.k_position:!": (),
        "final_layernorm:!": (),
        "mlp": ("up:2", "down:3"),
    }]
