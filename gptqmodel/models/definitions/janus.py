# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.janus.checkpoint import checkpoint_key
from .deepseek_vl import DeepSeekVLQModel


class JanusQModel(DeepSeekVLQModel):
    """Pack the language decoder for text generation and image understanding."""
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA | caps.FLASH


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.janus.configuration.JanusConfig",
        model_class="gptqmodel.models.ports.janus.modeling.JanusForConditionalGeneration",
        processor_class="gptqmodel.models.ports.janus.processing.JanusProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key
    calibration_vision_module = "model.vision_tower"
    calibration_device_modules = (*DeepSeekVLQModel.calibration_device_modules[:-2],
                                  "model.vision_tower", "model.modality_projector")
    accept_processor_calibration_rows = True
    fusable = None

    def awq_fold_declarations(self, layer):
        return []
