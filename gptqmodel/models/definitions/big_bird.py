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


class BigBirdMaskedQModel(BigBirdEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER
    loader = replace(
        BigBirdEncoderQModel.loader, model_class="gptqmodel.models.ports.big_bird.modeling.BigBirdForMaskedLM",
    )
    module_tree = ["bert", *BigBirdEncoderQModel.module_tree]
    calibration_device_modules = ("bert.embeddings", "bert.pooler", "cls")
    lm_head = "cls.predictions.decoder"


class BigBirdSequenceQModel(BigBirdEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER
    loader = replace(
        BigBirdEncoderQModel.loader, model_class="gptqmodel.models.ports.big_bird.modeling.BigBirdForSequenceClassification",
    )
    module_tree = ["bert", *BigBirdEncoderQModel.module_tree]
    calibration_device_modules = ("bert.embeddings", "bert.pooler", "classifier")
    lm_head = "classifier.out_proj"


class BigBirdTokenQModel(BigBirdSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER
    loader = replace(
        BigBirdEncoderQModel.loader, model_class="gptqmodel.models.ports.big_bird.modeling.BigBirdForTokenClassification",
    )
    lm_head = "classifier"


class BigBirdQuestionQModel(BigBirdSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER
    loader = replace(
        BigBirdEncoderQModel.loader, model_class="gptqmodel.models.ports.big_bird.modeling.BigBirdForQuestionAnswering",
    )
    calibration_device_modules = ("bert.embeddings", "qa_classifier")
    lm_head = "qa_classifier.qa_outputs"


BIG_BIRD_TASKS = {
    "BigBirdForQuestionAnswering": BigBirdQuestionQModel,
    "BigBirdForTokenClassification": BigBirdTokenQModel,
    "BigBirdForSequenceClassification": BigBirdSequenceQModel,
    "BigBirdModel": BigBirdEncoderQModel,
    "BigBirdForMaskedLM": BigBirdMaskedQModel,
}
