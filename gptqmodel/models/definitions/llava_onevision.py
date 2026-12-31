# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the Qwen2 decoder of LLaVA-OneVision."""

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from .llava_next import LlavaNextQModel, checkpoint_key


class LlavaOnevisionQModel(LlavaNextQModel):
    TRAITS = frozenset({caps.TRAIT.VISION, caps.TRAIT.VIDEO})
    SUPPORTS = caps.SDPA | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.llava_onevision.modeling.LlavaOnevisionConfig",
        model_class="gptqmodel.models.ports.llava_onevision.modeling.LlavaOnevisionForConditionalGeneration",
        processor_class="gptqmodel.models.ports.llava_onevision.processing.LlavaOnevisionProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT, MODALITY.VIDEO_TO_TEXT]
