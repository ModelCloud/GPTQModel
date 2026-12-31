# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from .aria_text import AriaTextQModel


class AriaQModel(AriaTextQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.aria.AriaConfig",
        model_class="gptqmodel.models.ports.aria.AriaForConditionalGeneration",
        processor_class="gptqmodel.models.ports.aria.processing.AriaProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )
    require_load_processor = True
    conversation_calibration = True
    accept_processor_calibration_rows = True
    calibration_vision_module = "model.vision_tower"
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"
    module_tree = ["model", "language_model", *AriaTextQModel.module_tree[1:]]
    calibration_device_modules = (
        "model.vision_tower",
        "model.multi_modal_projector",
        "model.language_model.token_embedding",
        "model.language_model.rotary_emb",
    )
