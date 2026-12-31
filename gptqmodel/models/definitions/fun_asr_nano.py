# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize Fun-ASR-Nano's Qwen3 decoder after acoustic conditioning."""

from collections.abc import Mapping

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.fun_asr_nano.checkpoint import checkpoint_key
from ._vlm_calibration import finalize_conversation_batches, pop_conversation_calibration_options
from .qwen3 import Qwen3QModel


class FunAsrNanoQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.fun_asr_nano.configuration.FunAsrNanoConfig",
        model_class="gptqmodel.models.ports.fun_asr_nano.modeling.FunAsrNanoForConditionalGeneration",
        processor_class="gptqmodel.models.ports.fun_asr_nano.processing.FunAsrNanoProcessor",
        tokenizer_class="gptqmodel.models.ports.runtime.TokenizersBackend",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    module_tree = ["model", "language_model", *Qwen3QModel.module_tree[1:]]
    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"
    calibration_device_modules = (
        "model.audio_tower",
        "model.multi_modal_projector",
        "model.language_model.token_embedding",
        "model.language_model.rotary_emb",
    )

    def awq_fold_declarations(self, layer):
        return []

    def prepare_dataset(self, calibration_dataset, batch_size=1, **kwargs):
        rows = [calibration_dataset] if isinstance(calibration_dataset, Mapping) else list(calibration_dataset)
        required = {"input_ids", "attention_mask", "input_features", "input_features_mask"}
        if not rows or any(not isinstance(row, Mapping) or not required <= row.keys() for row in rows):
            raise ValueError("Supply Fun-ASR-Nano processor batches for calibration")
        sort, minimum = pop_conversation_calibration_options(kwargs, label="fun_asr_nano")
        return finalize_conversation_batches(rows, sort=sort, min_length=minimum, label="fun_asr_nano")
