# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.hyperclovax_vision_v2.checkpoint import checkpoint_key
from .decoder_variants import HyperCLOVAXQModel
from .llava_next import LlavaNextQModel


class HyperCLOVAXVisionV2QModel(LlavaNextQModel):
    """Calibrate and quantize the HyperCLOVAX text projections."""
    TRAITS = frozenset({caps.TRAIT.VISION, caps.TRAIT.VIDEO})
    SUPPORTS = caps.SDPA


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.hyperclovax_vision_v2.configuration.HyperCLOVAXVisionV2Config",
        model_class="gptqmodel.models.ports.hyperclovax_vision_v2.modeling.HyperCLOVAXVisionV2ForConditionalGeneration",
        processor_class="gptqmodel.models.ports.hyperclovax_vision_v2.processing.HyperCLOVAXVisionV2Processor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT, MODALITY.VIDEO_TO_TEXT]
    layer_modules_strict = False
    module_tree = ["model", "language_model", *HyperCLOVAXQModel.module_tree[1:]]
    calibration_device_modules = (*LlavaNextQModel.calibration_device_modules[:-1], "model.modality_projector")
