# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the split Conformer projections in Wav2Vec2-BERT."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader, LocalModelLoader
from ..ports.wav2vec2.checkpoint import encoder_checkpoint_key
from ..ports.wav2vec2_bert.checkpoint import checkpoint_key
from .wav2vec2 import Wav2Vec2ClassificationQModel, Wav2Vec2CTCQModel, Wav2Vec2EncoderQModel


class Wav2Vec2BertCTCQModel(Wav2Vec2CTCQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.wav2vec2_bert.configuration.Wav2Vec2BertConfig",
        model_class="gptqmodel.models.ports.wav2vec2_bert.modeling.Wav2Vec2BertForCTC",
        processor_class="gptqmodel.models.ports.wav2vec2_bert.processing.Wav2Vec2BertProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    module_tree = ["wav2vec2_bert", "encoder", "layers", "#", {
        "mlp_before_layernorm:!": (),
        "mlp_before": ("up:0", "down:1"),
        "self_attn_layer_norm:!": (),
        "self_attn": ("q:2", "k:2", "v:2", "out:3", "relative_key_embedding:!"),
        "conv": ("layernorm:!", "up_conv:!", "depth_conv:!", "depth_layernorm:!", "down_conv:!"),
        "mlp_layernorm:!": (),
        "mlp": ("up:4", "down:5"),
        "final_layernorm:!": (),
    }]

    def run_input_capture(self, example, use_cache, data_device):
        return self.model.base_model(example["input_features"], attention_mask=example.get("attention_mask"))


def _encoder_key(name):
    return encoder_checkpoint_key(name, prefix="wav2vec2_bert", normalize=checkpoint_key)


class Wav2Vec2BertEncoderQModel(Wav2Vec2EncoderQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class=Wav2Vec2BertCTCQModel.loader.config_class,
        model_class="gptqmodel.models.ports.wav2vec2_bert.modeling.Wav2Vec2BertModel",
        processor_class="gptqmodel.models.ports.wav2vec2_bert.processing.Wav2Vec2BertAudioProcessor",
        checkpoint_key_for_load=_encoder_key,
    )
    checkpoint_key_for_load = staticmethod(_encoder_key)
    checkpoint_key_for_lazy_load = staticmethod(_encoder_key)
    module_tree = Wav2Vec2BertCTCQModel.module_tree[1:]
    run_input_capture = Wav2Vec2BertCTCQModel.run_input_capture


class Wav2Vec2BertClassificationQModel(Wav2Vec2ClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = replace(
        Wav2Vec2BertEncoderQModel.loader,
        model_class="gptqmodel.models.ports.wav2vec2_bert.modeling.Wav2Vec2BertForSequenceClassification",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    module_tree = Wav2Vec2BertCTCQModel.module_tree
    run_input_capture = Wav2Vec2BertCTCQModel.run_input_capture


class Wav2Vec2BertXVectorQModel(Wav2Vec2BertClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = replace(
        Wav2Vec2BertClassificationQModel.loader,
        model_class="gptqmodel.models.ports.wav2vec2_bert.modeling.Wav2Vec2BertForXVector",
    )


class Wav2Vec2BertFrameClassificationQModel(Wav2Vec2BertClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = replace(
        Wav2Vec2BertClassificationQModel.loader,
        model_class="gptqmodel.models.ports.wav2vec2_bert.modeling.Wav2Vec2BertForAudioFrameClassification",
    )


def wav2vec2_bert_definition(architectures):
    if tuple(architectures or ()) == ("Wav2Vec2BertForXVector",):
        return Wav2Vec2BertXVectorQModel
    if tuple(architectures or ()) == ("Wav2Vec2BertForAudioFrameClassification",):
        return Wav2Vec2BertFrameClassificationQModel
    if tuple(architectures or ()) == ("Wav2Vec2BertForSequenceClassification",):
        return Wav2Vec2BertClassificationQModel
    if tuple(architectures or ()) == ("Wav2Vec2BertModel",):
        return Wav2Vec2BertEncoderQModel
    return Wav2Vec2BertCTCQModel
