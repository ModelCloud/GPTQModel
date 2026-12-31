# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.deepseek_vl_hybrid.checkpoint import checkpoint_key
from .deepseek_vl import DeepSeekVLQModel


class DeepSeekVLHybridQModel(DeepSeekVLQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.deepseek_vl_hybrid.configuration.DeepseekVLHybridConfig",
        model_class="gptqmodel.models.ports.deepseek_vl_hybrid.modeling.DeepseekVLHybridForConditionalGeneration",
        processor_class="gptqmodel.models.ports.deepseek_vl_hybrid.processing.DeepseekVLHybridProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    accept_processor_calibration_rows = True
    calibration_device_modules = (*DeepSeekVLQModel.calibration_device_modules,
                                  "model.high_res_vision_model", "model.high_res_vision_neck",
                                  "model.high_res_vision_proj")
    modules_with_direct_meta_tensors = ["model"]
    fusable = None

    def awq_fold_declarations(self, layer):
        return []
