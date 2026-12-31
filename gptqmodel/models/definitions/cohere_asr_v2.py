# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Decoder quantization for Cohere Transcribe 2 and Nano."""

from collections.abc import Mapping

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.cohere_asr_v2.modeling import checkpoint_key
from ._vlm_calibration import finalize_conversation_batches, pop_conversation_calibration_options


class CohereAsrV2QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.cohere_asr_v2.modeling.CohereAsrV2Config",
        model_class="gptqmodel.models.ports.cohere_asr_v2.modeling.CohereAsrV2ForConditionalGeneration",
        processor_class="gptqmodel.models.ports.cohere_asr_v2.processing.CohereAsrV2Processor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key
    require_load_processor = True
    calibration_device_modules = ("encoder", "encoder_bridge", "decoder.token_embedding", "decoder.rotary_emb")
    support_batch_quantize = False
    pre_lm_head_norm_module = "decoder.final_layernorm"
    module_tree = ["decoder", "layers", "#", {
        "input_layernorm": ("input_layernorm:!",),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "cross_attn_layer_norm": ("cross_attn_layer_norm:!",),
        "cross_attn": ("q:0", "k:0", "v:0", "out:1"),
        "post_attn_layernorm": ("post_attn_layernorm:!",),
        "mlp": ("up:0", "gate:0", "down:1"),
    }]

    @classmethod
    def get_base_modules(cls, model):
        return [*super().get_base_modules(model), "encoder", "encoder_bridge", "alignment_head"]

    def _resolve_processor(self, model_local_path):
        if model_local_path is None:
            return None
        return super()._resolve_processor(model_local_path)

    def awq_fold_declarations(self, layer):
        # Cross-attention keys and values are computed from encoder memory.
        return []

    def prepare_dataset(self, calibration_dataset, batch_size=1, **kwargs):
        rows = [calibration_dataset] if isinstance(calibration_dataset, Mapping) else list(calibration_dataset)
        batches = []
        for row in rows:
            if "input_features" not in row or "decoder_input_ids" not in row or batch_size != 1:
                raise ValueError("Use one Cohere ASR v2 processor clip and decoder sequence per calibration row")
            if row["input_features"].shape[0] != 1 or row["decoder_input_ids"].shape[0] != 1:
                raise ValueError("Use batch_size=1 for Cohere ASR v2 calibration")
            batch = dict(row)
            batch["input_ids"] = batch.pop("decoder_input_ids")
            batches.append(batch)
        sort, minimum = pop_conversation_calibration_options(kwargs, label="cohere_asr_v2")
        return finalize_conversation_batches(batches, sort=sort, min_length=minimum, label="cohere_asr_v2")
