# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the grounded Kosmos-2 image-to-text decoder."""

from collections.abc import Mapping

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.kosmos2.checkpoint import checkpoint_key
from ._vlm_calibration import finalize_conversation_batches, pop_conversation_calibration_options


class Kosmos2QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.kosmos2.configuration.Kosmos2Config",
        model_class="gptqmodel.models.ports.kosmos2.modeling.Kosmos2ForConditionalGeneration",
        processor_class="gptqmodel.models.ports.kosmos2.processing.Kosmos2Processor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    modality = [MODALITY.IMAGE_TO_TEXT]
    calibration_vision_module = "vision_model"
    calibration_device_modules = ("vision_model", "image_to_text_projection", "text_model.token_embedding")
    pre_lm_head_norm_module = "text_model.final_layernorm"
    CAPTURE_DERIVE_POSITION_IDS = False
    module_tree = ["text_model", "layers", "#", {
        "input_layernorm": ("input_layernorm:!",),
        "self_attn": ("q:0", "k:0", "v:0", "context_layernorm:!", "out:1"),
        "pre_mlp_layernorm": ("pre_mlp_layernorm:!",),
        "mlp": ("up:2", "activation_layernorm:!", "down:3"),
    }]

    def awq_fold_declarations(self, layer):
        # The attention context and expanded feed-forward activations are normalized before projection.
        return ()

    @classmethod
    def get_base_modules(cls, model):
        return [*super().get_base_modules(model), "vision_model", "image_to_text_projection"]

    def prepare_dataset(self, calibration_dataset, batch_size=1, **kwargs):
        rows = [calibration_dataset] if isinstance(calibration_dataset, Mapping) else list(calibration_dataset)
        batches = []
        for row in rows:
            if not {"input_ids", "pixel_values", "image_embeds_position_mask"} <= row.keys():
                raise ValueError("Supply processor-prepared Kosmos-2 images, token IDs and image slots for calibration")
            batches.append({key: value for key, value in row.items() if key != "labels"})
        sort, minimum = pop_conversation_calibration_options(kwargs, label="kosmos-2")
        return finalize_conversation_batches(batches, sort=sort, min_length=minimum, label="kosmos-2")
