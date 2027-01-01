# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize split attention and Macaron MLP projections in Conformer acoustic models."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader, LocalModelLoader
from ..ports.wav2vec2_conformer.checkpoint import checkpoint_key, encoder_checkpoint_key
from .wav2vec2 import Wav2Vec2ClassificationQModel, Wav2Vec2CTCQModel, Wav2Vec2EncoderQModel


class _ConformerRotaryLoader:
    @classmethod
    def _load_source(cls, src, *args, **kwargs):
        instance = super()._load_source(src, *args, **kwargs)
        source = instance.checkpoint_source
        rotary = getattr(instance.model.base_model.encoder, "rotary_emb", None)
        if source is not None and rotary is not None and rotary.inv_freq.is_meta:
            owner = ".".join(filter(None, (instance.model.base_model_prefix, "encoder.rotary_emb")))
            if source.resolve_tensor_source(owner, "inv_freq")[0] is None:
                rotary.inv_freq, _ = rotary.compute_frequencies(device="cpu")
        return instance


class Wav2Vec2ConformerCTCQModel(_ConformerRotaryLoader, Wav2Vec2CTCQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.wav2vec2_conformer.configuration.Wav2Vec2ConformerConfig",
        model_class="gptqmodel.models.ports.wav2vec2_conformer.modeling.Wav2Vec2ConformerForCTC",
        processor_class="gptqmodel.models.ports.wav2vec2_conformer.processing.Wav2Vec2ConformerProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    module_tree = ["wav2vec2_conformer", "encoder", "layers", "#", {
        "mlp_before_layernorm:!": (),
        "mlp_before": ("up:0", "down:1"),
        "self_attn_layer_norm:!": (),
        # The rotary variant shares rotated inputs between q and k. Values use the original inputs.
        "self_attn:!": {"": ("q:2", "k:2", "v:3", "out:4", "relative_k_proj:!")},
        "conv": ("layernorm:!", "up_conv:!", "depth_conv:!", "batchnorm:!", "down_conv:!"),
        "mlp_layernorm:!": (),
        "mlp": ("up:5", "down:6"),
        "final_layernorm:!": (),
    }]


class Wav2Vec2ConformerEncoderQModel(_ConformerRotaryLoader, Wav2Vec2EncoderQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.wav2vec2_conformer.configuration.Wav2Vec2ConformerConfig",
        model_class="gptqmodel.models.ports.wav2vec2_conformer.modeling.Wav2Vec2ConformerModel",
        processor_class="gptqmodel.models.ports.wav2vec2.processing.Wav2Vec2AudioProcessor",
        checkpoint_key_for_load=encoder_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(encoder_checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(encoder_checkpoint_key)
    module_tree = Wav2Vec2ConformerCTCQModel.module_tree[1:]


class Wav2Vec2ConformerClassificationQModel(_ConformerRotaryLoader, Wav2Vec2ClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = replace(
        Wav2Vec2ClassificationQModel.loader,
        config_class=Wav2Vec2ConformerCTCQModel.loader.config_class,
        model_class="gptqmodel.models.ports.wav2vec2_conformer.modeling.Wav2Vec2ConformerForSequenceClassification",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    module_tree = Wav2Vec2ConformerCTCQModel.module_tree


class Wav2Vec2ConformerFrameQModel(Wav2Vec2ConformerClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = replace(
        Wav2Vec2ConformerClassificationQModel.loader,
        model_class="gptqmodel.models.ports.wav2vec2_conformer.modeling.Wav2Vec2ConformerForAudioFrameClassification",
    )


class Wav2Vec2ConformerXVectorQModel(Wav2Vec2ConformerClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = replace(
        Wav2Vec2ConformerClassificationQModel.loader,
        model_class="gptqmodel.models.ports.wav2vec2_conformer.modeling.Wav2Vec2ConformerForXVector",
    )


def wav2vec2_conformer_definition(architectures):
    if "Wav2Vec2ConformerForXVector" in (architectures or ()):
        return Wav2Vec2ConformerXVectorQModel
    if "Wav2Vec2ConformerForAudioFrameClassification" in (architectures or ()):
        return Wav2Vec2ConformerFrameQModel
    if "Wav2Vec2ConformerForSequenceClassification" in (architectures or ()):
        return Wav2Vec2ConformerClassificationQModel
    if "Wav2Vec2ConformerModel" in (architectures or ()):
        return Wav2Vec2ConformerEncoderQModel
    return Wav2Vec2ConformerCTCQModel
