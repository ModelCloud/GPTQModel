# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the language decoder in LLaVA-NeXT-Video checkpoints."""

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from .llava_next import LlavaNextQModel
from .llava_next import checkpoint_key as next_image_key


def checkpoint_key(name):
    name = next_image_key(name)
    for prefix in ("model.vision_resampler.pool.", "vision_resampler.pool."):
        if name.startswith(prefix):
            return "model.video_pool." + name.removeprefix(prefix)
    return name


class LlavaNextVideoQModel(LlavaNextQModel):
    TRAITS = frozenset({caps.TRAIT.VISION, caps.TRAIT.VIDEO})
    SUPPORTS = caps.SDPA | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.llava_next_video.modeling.LlavaNextVideoConfig",
        model_class="gptqmodel.models.ports.llava_next_video.modeling.LlavaNextVideoForConditionalGeneration",
        processor_class="gptqmodel.models.ports.llava_next_video.processing.LlavaNextVideoProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT, MODALITY.VIDEO_TO_TEXT]
    calibration_device_modules = (*LlavaNextQModel.calibration_device_modules, "model.video_pool")
