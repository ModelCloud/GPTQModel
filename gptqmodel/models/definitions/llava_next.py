# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the language decoder of LLaVA-NeXT."""

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from .llava import LlavaQModel


def checkpoint_key(name):
    from ..ports.llava_next.modeling import checkpoint_key as translate

    return translate(name)


class LlavaNextQModel(LlavaQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.llava_next.modeling.LlavaNextConfig",
        model_class="gptqmodel.models.ports.llava_next.modeling.LlavaNextForConditionalGeneration",
        processor_class="gptqmodel.models.ports.llava_next.processing.LlavaNextProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key
    CHECKPOINT_MAP = ()
    fusable = None
    accept_processor_calibration_rows = True

    def _resolve_processor(self, model_local_path):
        if model_local_path is None:
            return None
        return super()._resolve_processor(model_local_path)

    def awq_fold_declarations(self, layer):
        return []
