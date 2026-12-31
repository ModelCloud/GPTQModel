# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the Video-LLaVA decoder with image and video inputs."""

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.video_llava.checkpoint import checkpoint_key
from .llava_next import LlavaNextQModel


class VideoLlavaQModel(LlavaNextQModel):
    TRAITS = frozenset({caps.TRAIT.VISION, caps.TRAIT.VIDEO})
    SUPPORTS = caps.SDPA | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.video_llava.configuration.VideoLlavaConfig",
        model_class="gptqmodel.models.ports.video_llava.modeling.VideoLlavaForConditionalGeneration",
        processor_class="gptqmodel.models.ports.video_llava.processing.VideoLlavaProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT, MODALITY.VIDEO_TO_TEXT]
    calibration_device_modules = (*LlavaNextQModel.calibration_device_modules, "model.video_tower")
