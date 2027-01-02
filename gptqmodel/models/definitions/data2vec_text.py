# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from .bert_decoders import Data2VecTextDecoderQModel
from .roberta import RobertaEncoderQModel


class Data2VecTextEncoderQModel(RobertaEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RobertaEncoderQModel.loader,
        config_class=Data2VecTextDecoderQModel.loader.config_class,
        model_class="gptqmodel.models.ports.data2vec_text.modeling.Data2VecTextModel",
    )
