# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the Kosmos-2.5 OCR and Markdown decoder."""

from collections.abc import Mapping

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.kosmos25.checkpoint import checkpoint_key
from ._vlm_calibration import finalize_conversation_batches, pop_conversation_calibration_options
from .kosmos2 import Kosmos2QModel


class Kosmos25QModel(Kosmos2QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.kosmos25.configuration.Kosmos25Config",
        model_class="gptqmodel.models.ports.kosmos25.modeling.Kosmos25ForConditionalGeneration",
        processor_class="gptqmodel.models.ports.kosmos25.processing.Kosmos25Processor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    # The vision encoder reads integer coordinates from the first two patch
    # columns before casting the pixel payload to its projection dtype.
    calibration_vision_module = None
    calibration_device_modules = (*Kosmos2QModel.calibration_device_modules, "text_model.segment_embedding")
    module_tree = ["text_model", "layers", "#", {
        "input_layernorm:!": (),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "pre_mlp_layernorm:!": (),
        "mlp": ("up:2", "activation_layernorm:!", "down:3"),
    }]

    def prepare_dataset(self, calibration_dataset, batch_size=1, **kwargs):
        rows = [calibration_dataset] if isinstance(calibration_dataset, Mapping) else list(calibration_dataset)
        batches = []
        for row in rows:
            if not {"input_ids", "flattened_patches", "image_embeds_position_mask"} <= row.keys():
                raise ValueError("Supply processor-prepared Kosmos-2.5 image patches, token IDs and image slots for calibration")
            batches.append({key: value for key, value in row.items() if key not in {"labels", "width", "height"}})
        sort, minimum = pop_conversation_calibration_options(kwargs, label="kosmos-2.5")
        return finalize_conversation_batches(batches, sort=sort, min_length=minimum, label="kosmos-2.5")
