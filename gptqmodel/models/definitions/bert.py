# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.bert.checkpoint import checkpoint_key
from .bert_decoders import BertDecoderQModel


class BertNSPQModel(BertDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.bert_decoders.configuration.BertConfig",
        model_class="gptqmodel.models.ports.bert.modeling.BertForNextSentencePrediction",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("bert.embeddings",)
    lm_head = "cls.seq_relationship"


class BertSequenceClassificationQModel(BertNSPQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(BertNSPQModel.loader, model_class="gptqmodel.models.ports.bert.modeling.BertForSequenceClassification")
    lm_head = "classifier"


class BertTokenClassificationQModel(BertSequenceClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(BertNSPQModel.loader, model_class="gptqmodel.models.ports.bert.modeling.BertForTokenClassification")


class BertQuestionAnsweringQModel(BertNSPQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(BertNSPQModel.loader, model_class="gptqmodel.models.ports.bert.modeling.BertForQuestionAnswering")
    lm_head = "qa_outputs"


class BertMultipleChoiceQModel(BertSequenceClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(BertNSPQModel.loader, model_class="gptqmodel.models.ports.bert.modeling.BertForMultipleChoice")


class BertPreTrainingQModel(BertNSPQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(BertNSPQModel.loader, model_class="gptqmodel.models.ports.bert.modeling.BertForPreTraining")
    lm_head = "cls.predictions.decoder"


class BertMaskedLMQModel(BertPreTrainingQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(BertPreTrainingQModel.loader, model_class="gptqmodel.models.ports.bert.modeling.BertForMaskedLM")


class BertEncoderQModel(BertNSPQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(BertNSPQModel.loader, model_class="gptqmodel.models.ports.bert.modeling.BertModel")
    module_tree = BertNSPQModel.module_tree[1:]
    calibration_device_modules = ("embeddings",)
    lm_head = "pooler"


def bert_definition(architectures):
    if architectures == ["BertForMultipleChoice"]:
        return BertMultipleChoiceQModel
    if architectures == ["BertForQuestionAnswering"]:
        return BertQuestionAnsweringQModel
    if architectures == ["BertForTokenClassification"]:
        return BertTokenClassificationQModel
    if architectures == ["BertForSequenceClassification"]:
        return BertSequenceClassificationQModel
    if architectures == ["BertForMaskedLM"]:
        return BertMaskedLMQModel
    if architectures == ["BertModel"]:
        return BertEncoderQModel
    if architectures == ["BertForPreTraining"]:
        return BertPreTrainingQModel
    if architectures == ["BertForNextSentencePrediction"]:
        return BertNSPQModel
    return BertDecoderQModel
