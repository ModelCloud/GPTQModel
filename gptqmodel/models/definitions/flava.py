# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the visual encoder independently of the text queries."""

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.flava.checkpoint import checkpoint_key
from .vit import ViTQModel


class FlavaQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.flava.configuration.FlavaConfig",
        model_class="gptqmodel.models.ports.flava.modeling.FlavaModel",
        processor_class="gptqmodel.models.ports.flava.processing.FlavaProcessor",
        tokenizer_class="gptqmodel.models.ports.flava.processing.BertTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_tokenizer = True
    modality = []
    calibration_device_modules = ("image_model.embedder",)
    lm_head = "image_projection"
    module_tree = ["image_model", *ViTQModel.module_tree[1:]]

    def run_input_capture(self, example, use_cache, data_device):
        return self.model.image_model(example["pixel_values"])
