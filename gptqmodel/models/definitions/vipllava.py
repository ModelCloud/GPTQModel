# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize ViP-LLaVA's language decoder with image calibration."""

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.vipllava.checkpoint import checkpoint_key
from .llava_next import LlavaNextQModel


class VipLlavaQModel(LlavaNextQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.vipllava.configuration.VipLlavaConfig",
        model_class="gptqmodel.models.ports.vipllava.modeling.VipLlavaForConditionalGeneration",
        processor_class="gptqmodel.models.ports.native.llava.processing_llava.LlavaProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key
