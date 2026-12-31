# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from .native_media_decoders import GotOcr2QModel


class FastVlmQModel(GotOcr2QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA | caps.FLASH

    require_load_processor = True
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.fastvlm.configuration.FastVlmConfig",
        model_class="gptqmodel.models.ports.fastvlm.modeling.FastVlmForConditionalGeneration",
        processor_class="gptqmodel.models.ports.native.llava.processing_llava.LlavaProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )
