# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from .bert_decoders import XmodDecoderQModel
from .roberta import RobertaEncoderQModel


class XmodEncoderQModel(RobertaEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        RobertaEncoderQModel.loader,
        config_class=XmodDecoderQModel.loader.config_class,
        model_class="gptqmodel.models.ports.xmod.XmodModel",
    )
    module_tree = XmodDecoderQModel.module_tree[1:]
