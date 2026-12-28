# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the OPT decoder of a native BLIP-2 image generation checkpoint."""

from ..local import LocalModelLoader
from ..ports.blip2.checkpoint import checkpoint_key
from .blip import BlipQModel
from .opt import OptQModel


class Blip2QModel(BlipQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.blip2.configuration.Blip2Config",
        model_class="gptqmodel.models.ports.blip2.modeling.Blip2ForConditionalGeneration",
        processor_class="gptqmodel.models.ports.blip2.processing.Blip2Processor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    # OPT derives positions from the complete mask after image prefix assembly.
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = (
        "vision_model", "qformer", "language_projection",
        "language_model.model.decoder.token_embedding", "language_model.model.decoder.embed_positions",
    )
    lm_head = "language_model.lm_head"
    module_tree = ["language_model", *OptQModel.module_tree]

    @classmethod
    def get_base_modules(cls, model):
        return [*super().get_base_modules(model), "qformer", "language_projection"]
