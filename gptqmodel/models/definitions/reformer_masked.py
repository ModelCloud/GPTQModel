# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from .reformer import ReformerQModel


class ReformerMaskedQModel(ReformerQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class=ReformerQModel.loader.config_class,
        model_class="gptqmodel.models.ports.reformer.masked.ReformerForMaskedLM",
    )
    lm_head = None
