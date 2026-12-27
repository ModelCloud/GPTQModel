# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the Granite language decoder in speech-plus checkpoints."""

from ..local import LocalModelLoader
from .granite_speech import GraniteSpeechQModel, checkpoint_key


class GraniteSpeechPlusQModel(GraniteSpeechQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.granite_speech_plus.configuration.GraniteSpeechPlusConfig",
        model_class="gptqmodel.models.ports.granite_speech_plus.modeling.GraniteSpeechPlusForConditionalGeneration",
        processor_class="gptqmodel.models.ports.granite_speech_plus.processing.GraniteSpeechPlusProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
