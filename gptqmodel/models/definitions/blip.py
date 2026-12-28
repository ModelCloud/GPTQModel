# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the image-conditioned BLIP caption decoder."""

from collections.abc import Mapping

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.blip.checkpoint import checkpoint_key
from ._vlm_calibration import finalize_conversation_batches, pop_conversation_calibration_options


class BlipQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.blip.configuration.BlipConfig",
        model_class="gptqmodel.models.ports.blip.modeling.BlipForConditionalGeneration",
        processor_class="gptqmodel.models.ports.blip.processing.BlipProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    modality = [MODALITY.IMAGE_TO_TEXT]
    calibration_vision_module = "vision_model"
    calibration_device_modules = ("vision_model", "text_decoder.embeddings")
    lm_head = "text_decoder.lm_head"
    module_tree = ["text_decoder", "layers", "#", {
        "self_attn.self": ("q:0", "k:0", "v:0"),
        "self_attn.output": ("out:1", "LayerNorm:!"),
        "cross_attn.self": ("q:2", "k:3", "v:3"),
        "cross_attn.output": ("out:4", "LayerNorm:!"),
        "mlp": ("up:5", "down:6"),
        "final_layernorm": ("final_layernorm:!",),
    }]

    def awq_fold_declarations(self, layer):
        # Post-residual norms and separate image features require distinct fold evidence.
        return ()

    @classmethod
    def get_base_modules(cls, model):
        return [*super().get_base_modules(model), "vision_model"]

    def prepare_dataset(self, calibration_dataset, batch_size=1, **kwargs):
        rows = [calibration_dataset] if isinstance(calibration_dataset, Mapping) else list(calibration_dataset)
        batches = []
        for row in rows:
            if not {"input_ids", "pixel_values"} <= row.keys():
                raise ValueError("Supply BLIP processor batches with images and caption text")
            batches.append({key: value for key, value in row.items() if key != "labels"})
        sort, minimum = pop_conversation_calibration_options(kwargs, label="blip")
        return finalize_conversation_batches(batches, sort=sort, min_length=minimum, label="blip")
