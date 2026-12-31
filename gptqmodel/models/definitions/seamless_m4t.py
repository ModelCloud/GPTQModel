# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the SeamlessM4T v1 text decoder with speech translation inputs."""

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.seamless_m4t.checkpoint import LAZY_CHECKPOINT_ALIASES, checkpoint_key, checkpoint_key_for_lazy_load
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
