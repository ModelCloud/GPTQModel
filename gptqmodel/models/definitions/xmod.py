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


class XmodMaskedLMQModel(XmodEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(XmodEncoderQModel.loader, model_class="gptqmodel.models.ports.xmod.XmodForMaskedLM")
    module_tree = XmodDecoderQModel.module_tree
    calibration_device_modules = ("roberta.embeddings",)
    lm_head = "lm_head.decoder"


class XmodSequenceQModel(XmodEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(XmodEncoderQModel.loader, model_class="gptqmodel.models.ports.xmod.XmodForSequenceClassification")
    module_tree = XmodDecoderQModel.module_tree
    calibration_device_modules = ("roberta.embeddings",)
    lm_head = "classifier.out_proj"


class XmodTokenQModel(XmodSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(XmodEncoderQModel.loader, model_class="gptqmodel.models.ports.xmod.XmodForTokenClassification")
    lm_head = "classifier"


class XmodQuestionAnsweringQModel(XmodSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(XmodEncoderQModel.loader, model_class="gptqmodel.models.ports.xmod.XmodForQuestionAnswering")
    lm_head = "qa_outputs"


class XmodMultipleChoiceQModel(XmodSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(XmodEncoderQModel.loader, model_class="gptqmodel.models.ports.xmod.XmodForMultipleChoice")
    lm_head = "classifier"
