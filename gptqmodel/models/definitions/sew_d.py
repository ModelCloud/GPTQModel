# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the squeezed SEW-D Transformer using plain AWQ or GPTQ."""

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader, LocalModelLoader
from ..ports.sew_d.checkpoint import checkpoint_key, encoder_checkpoint_key
from .wav2vec2 import Wav2Vec2CTCQModel, Wav2Vec2EncoderQModel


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


class SEWDEncoderQModel(Wav2Vec2EncoderQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.sew_d.configuration.SEWDConfig",
        model_class="gptqmodel.models.ports.sew_d.modeling.SEWDModel",
        processor_class="gptqmodel.models.ports.wav2vec2.processing.Wav2Vec2AudioProcessor",
        checkpoint_key_for_load=encoder_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(encoder_checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(encoder_checkpoint_key)
    module_tree = SEWDCTCQModel.module_tree[1:]


class SEWDClassificationQModel(SEWDCTCQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.sew_d.configuration.SEWDConfig",
        model_class="gptqmodel.models.ports.sew_d.modeling.SEWDForSequenceClassification",
        processor_class="gptqmodel.models.ports.wav2vec2.processing.Wav2Vec2AudioProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    require_load_tokenizer = False
    modality = []
    lm_head = "classifier"


def sewd_definition(architectures):
    if "SEWDForSequenceClassification" in (architectures or ()):
        return SEWDClassificationQModel
    return SEWDEncoderQModel if "SEWDModel" in (architectures or ()) else SEWDCTCQModel
