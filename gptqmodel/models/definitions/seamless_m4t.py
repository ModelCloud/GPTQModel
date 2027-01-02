# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the SeamlessM4T v1 text decoder with speech or text inputs."""

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader, LocalModelLoader
from ..ports.seamless_m4t.checkpoint import (
    LAZY_CHECKPOINT_ALIASES,
    checkpoint_key,
    checkpoint_key_for_lazy_load,
    text_key,
    text_lazy_key,
)
from .m2m100 import M2M100QModel
from .speech_to_text import Speech2TextQModel


class SeamlessM4TQModel(Speech2TextQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.seamless_m4t.configuration.SeamlessM4TConfig",
        model_class="gptqmodel.models.ports.seamless_m4t.modeling.SeamlessM4TForSpeechToText",
        processor_class="gptqmodel.models.ports.seamless_m4t.processing.SeamlessM4TProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_lazy_load
    lazy_checkpoint_aliases = LAZY_CHECKPOINT_ALIASES


class SeamlessM4TTextQModel(M2M100QModel):
    TRAITS = frozenset({caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.seamless_m4t.text.SeamlessM4TTextConfig",
        model_class="gptqmodel.models.ports.seamless_m4t.text.SeamlessM4TForTextToText",
        checkpoint_key_for_load=text_key,
    )
    checkpoint_key_for_load = staticmethod(text_key)
    checkpoint_key_for_lazy_load = staticmethod(text_lazy_key)
    lazy_checkpoint_aliases = M2M100QModel.lazy_checkpoint_aliases + tuple(
        (r"^model\.(?:encoder|decoder)\.token_embedding(?=\.|$)", owner)
        for owner in ("text_encoder.embed_tokens", "text_decoder.embed_tokens", "shared")
    )
