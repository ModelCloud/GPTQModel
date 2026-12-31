# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from .native_media_decoders import GotOcr2QModel


class PPChart2TableQModel(GotOcr2QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA | caps.CONDITIONAL_FLASH

    modality = [MODALITY.IMAGE_TO_TEXT]
    require_load_processor = True
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.pp_chart2table.configuration.PPChart2TableConfig",
        model_class="gptqmodel.models.ports.pp_chart2table.modeling.PPChart2TableForConditionalGeneration",
        processor_class="gptqmodel.models.ports.pp_chart2table.processing.PPChart2TableProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )
