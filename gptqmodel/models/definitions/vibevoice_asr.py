# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Decoder quantization for VibeVoice ASR."""

from collections.abc import Mapping

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.vibevoice_asr.checkpoint import checkpoint_key
from ._vlm_calibration import finalize_conversation_batches, pop_conversation_calibration_options
from .llava import LlavaQModel


class VibeVoiceAsrQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.vibevoice_asr.configuration.VibeVoiceAsrConfig",
        model_class="gptqmodel.models.ports.vibevoice_asr.modeling.VibeVoiceAsrForConditionalGeneration",
        processor_class="gptqmodel.models.ports.vibevoice_asr.processing.VibeVoiceAsrProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    module_tree = LlavaQModel.module_tree
    rotary_embedding = "model.language_model.rotary_emb"
    pre_lm_head_norm_module = "model.language_model.norm"
    calibration_device_modules = (
        "model.audio_tower", "model.language_model.token_embedding", "model.language_model.rotary_emb",
    )

    def awq_fold_declarations(self, layer):
        return []

    def prepare_dataset(self, calibration_dataset, batch_size=1, **kwargs):
        rows = [calibration_dataset] if isinstance(calibration_dataset, Mapping) else list(calibration_dataset)
        batches = []
        for row in rows:
            if not {"input_ids", "attention_mask", "input_values", "padding_mask"} <= row.keys():
                raise ValueError("Supply VibeVoice ASR processor tensors for calibration")
            batches.append({**row, "sample": False})
        sort, minimum = pop_conversation_calibration_options(kwargs, label="vibevoice_asr")
        return finalize_conversation_batches(batches, sort=sort, min_length=minimum, label="vibevoice_asr")
