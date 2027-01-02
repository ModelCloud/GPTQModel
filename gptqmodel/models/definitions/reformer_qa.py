# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from .reformer import ReformerQModel


class ReformerQuestionAnsweringQModel(ReformerQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

    loader = replace(
        ReformerQModel.loader,
        model_class="gptqmodel.models.ports.reformer.qa.ReformerForQuestionAnswering",
    )
    lm_head = "qa_outputs"
