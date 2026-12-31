# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from .inkling2_loop import Inkling2LoopQModel


class Inkling2QModel(Inkling2LoopQModel):
    TRAITS = frozenset({caps.TRAIT.MOE})
    SUPPORTS = caps.EAGER

    defuser_generic_experts = True
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.inkling2.Inkling2Config",
        model_class="gptqmodel.models.ports.inkling2.Inkling2ForConditionalGeneration",
        processor_class="gptqmodel.models.ports.inkling2_loop.processing.Inkling2Processor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )
    calibration_device_modules = (
        "model.language_model.token_embedding",
        "model.language_model.final_input",
        "model.vision_tower",
    )
