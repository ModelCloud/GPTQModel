# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize Audio Flamingo 3's Qwen2 decoder with native audio calibration."""

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.audioflamingo3.checkpoint import checkpoint_key
from .qwen2_audio import Qwen2AudioGPTQ


class AudioFlamingo3QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.audioflamingo3.configuration.AudioFlamingo3Config",
        model_class="gptqmodel.models.ports.audioflamingo3.modeling.AudioFlamingo3ForConditionalGeneration",
        processor_class="gptqmodel.models.ports.audioflamingo3.processing.AudioFlamingo3Processor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    conversation_calibration = True
    accept_processor_calibration_rows = True

    module_tree = Qwen2AudioGPTQ.module_tree
    rotary_embedding = Qwen2AudioGPTQ.rotary_embedding
    pre_lm_head_norm_module = Qwen2AudioGPTQ.pre_lm_head_norm_module
    calibration_device_modules = Qwen2AudioGPTQ.calibration_device_modules

    def awq_fold_declarations(self, layer):
        # Keep the Qwen2 projections in their original scale coordinates.
        return []
