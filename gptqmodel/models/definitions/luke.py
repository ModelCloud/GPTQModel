# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from .roberta import RobertaEncoderQModel


class LukeQModel(RobertaEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        RobertaEncoderQModel.loader,
        config_class="gptqmodel.models.ports.luke.modeling.LukeConfig",
        model_class="gptqmodel.models.ports.luke.modeling.LukeModel",
    )
    calibration_device_modules = ("embeddings", "entity_embeddings")


class LukeMaskedQModel(LukeQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(LukeQModel.loader, model_class="gptqmodel.models.ports.luke.modeling.LukeForMaskedLM")
    calibration_device_modules = ("luke.embeddings", "luke.entity_embeddings")
    module_tree = ["luke", *LukeQModel.module_tree]
    # The tie flag controls the entity table only. The word head stays dense and independent.
    lm_head = None


class LukeSequenceQModel(LukeMaskedQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(LukeQModel.loader, model_class="gptqmodel.models.ports.luke.modeling.LukeForSequenceClassification")
    lm_head = "classifier"


class LukeTokenQModel(LukeSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(LukeQModel.loader, model_class="gptqmodel.models.ports.luke.modeling.LukeForTokenClassification")


class LukeQuestionAnsweringQModel(LukeMaskedQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(LukeQModel.loader, model_class="gptqmodel.models.ports.luke.modeling.LukeForQuestionAnswering")
    lm_head = "qa_outputs"


class LukeMultipleChoiceQModel(LukeSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(LukeQModel.loader, model_class="gptqmodel.models.ports.luke.modeling.LukeForMultipleChoice")


def luke_definition(architectures):
    if architectures == ["LukeForMultipleChoice"]:
        return LukeMultipleChoiceQModel
    if architectures == ["LukeForQuestionAnswering"]:
        return LukeQuestionAnsweringQModel
    if architectures == ["LukeForTokenClassification"]:
        return LukeTokenQModel
    if architectures == ["LukeForSequenceClassification"]:
        return LukeSequenceQModel
    if architectures == ["LukeForMaskedLM"]:
        return LukeMaskedQModel
    if not architectures or architectures == ["LukeModel"]:
        return LukeQModel
    raise ValueError(f"Unsupported LUKE architecture: {architectures}")
