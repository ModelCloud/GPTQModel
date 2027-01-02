# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from .roberta import RobertaEncoderQModel


class XLMRobertaEncoderQModel(RobertaEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RobertaEncoderQModel.loader,
        config_class="gptqmodel.models.ports.bert_decoders.configuration.XLMRobertaConfig",
        model_class="gptqmodel.models.ports.xlm_roberta.modeling.XLMRobertaModel",
    )
