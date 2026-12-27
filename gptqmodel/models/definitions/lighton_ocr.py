# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the Qwen3 language decoder of LightOnOCR."""

from ..local import LocalModelLoader
from ..ports.lighton_ocr.checkpoint import checkpoint_key
from .llava import LlavaQModel
from .qwen3 import Qwen3QModel


class LightOnOcrQModel(LlavaQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.lighton_ocr.configuration.LightOnOcrConfig",
        model_class="gptqmodel.models.ports.lighton_ocr.modeling.LightOnOcrForConditionalGeneration",
        processor_class="gptqmodel.models.ports.lighton_ocr.processing.LightOnOcrProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key
    accept_processor_calibration_rows = True
    HF_CONVERSION_MAP_REVERSED = ()
    fusable = None
    module_tree = ["model", "language_model", *Qwen3QModel.module_tree[1:]]

    def _resolve_processor(self, model_local_path):
        if model_local_path is None:
            return None
        return super()._resolve_processor(model_local_path)

    def awq_fold_declarations(self, layer):
        return []
