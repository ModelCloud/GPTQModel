# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from .bert_decoders import BigBirdDecoderQModel
from .roberta import RobertaEncoderQModel


class BigBirdEncoderQModel(RobertaEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER
    loader = replace(
        RobertaEncoderQModel.loader,
        config_class=BigBirdDecoderQModel.loader.config_class,
        model_class="gptqmodel.models.ports.big_bird.modeling.BigBirdModel",
    )


BIG_BIRD_TASKS = {"BigBirdModel": BigBirdEncoderQModel}
