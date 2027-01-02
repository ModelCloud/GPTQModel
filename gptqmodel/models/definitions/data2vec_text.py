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


class Data2VecTextMaskedLMQModel(Data2VecTextEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        Data2VecTextEncoderQModel.loader,
        model_class="gptqmodel.models.ports.data2vec_text.modeling.Data2VecTextForMaskedLM",
    )
    module_tree = Data2VecTextDecoderQModel.module_tree
    calibration_device_modules = ("data2vec_text.embeddings",)
    lm_head = "lm_head.decoder"


class Data2VecTextSequenceQModel(Data2VecTextMaskedLMQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        Data2VecTextEncoderQModel.loader,
        model_class="gptqmodel.models.ports.data2vec_text.modeling.Data2VecTextForSequenceClassification",
    )
    lm_head = "classifier.out_proj"


class Data2VecTextTokenQModel(Data2VecTextMaskedLMQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        Data2VecTextEncoderQModel.loader,
        model_class="gptqmodel.models.ports.data2vec_text.modeling.Data2VecTextForTokenClassification",
    )
    lm_head = "classifier"


class Data2VecTextQAQModel(Data2VecTextMaskedLMQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        Data2VecTextEncoderQModel.loader,
        model_class="gptqmodel.models.ports.data2vec_text.modeling.Data2VecTextForQuestionAnswering",
    )
    lm_head = "qa_outputs"


class Data2VecTextMultipleChoiceQModel(Data2VecTextMaskedLMQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        Data2VecTextEncoderQModel.loader,
        model_class="gptqmodel.models.ports.data2vec_text.modeling.Data2VecTextForMultipleChoice",
    )
    lm_head = "classifier"
