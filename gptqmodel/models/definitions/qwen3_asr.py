# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Decoder quantization for Qwen3 ASR."""

from collections.abc import Mapping

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ._vlm_calibration import finalize_conversation_batches, pop_conversation_calibration_options
from .llava import LlavaQModel


def checkpoint_key(name):
    from ..ports.qwen3_asr.modeling import checkpoint_key as translate

    return translate(name)


class Qwen3ASRLoader(LocalModelLoader):
    def validate_checkpoint(self, config):
        super().validate_checkpoint(config)
        if any(name.endswith("ForTokenClassification") for name in config.architectures or ()):
            raise ValueError("The Qwen3 forced aligner has a different output head from Qwen3 ASR")


class Qwen3ASRQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = Qwen3ASRLoader(
        config_class="gptqmodel.models.ports.qwen3_asr.configuration.Qwen3ASRConfig",
        model_class="gptqmodel.models.ports.qwen3_asr.modeling.Qwen3ASRForConditionalGeneration",
        processor_class="gptqmodel.models.ports.qwen3_asr.processing.Qwen3ASRProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key
    require_load_processor = True
    module_tree = LlavaQModel.module_tree
    pre_lm_head_norm_module = "model.language_model.norm"
    calibration_device_modules = ("model.audio_tower", "model.language_model.token_embedding",
                                  "model.language_model.rotary_emb")

    def _resolve_processor(self, model_local_path):
        if model_local_path is None:
            return None
        return super()._resolve_processor(model_local_path)

    def awq_fold_declarations(self, layer):
        return []

    def prepare_dataset(self, calibration_dataset, batch_size=1, **kwargs):
        rows = [calibration_dataset] if isinstance(calibration_dataset, Mapping) else list(calibration_dataset)
        for row in rows:
            if not {"input_ids", "input_features", "input_features_mask"} <= row.keys():
                raise ValueError("Supply Qwen3 ASR processor tensors for calibration")
        sort, minimum = pop_conversation_calibration_options(kwargs, label="qwen3_asr")
        return finalize_conversation_batches(rows, sort=sort, min_length=minimum, label="qwen3_asr")
