# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..ports.bert.checkpoint import checkpoint_key
from .bert_decoders import RemBertDecoderQModel


class RemBertEncoderQModel(RemBertDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RemBertDecoderQModel.loader,
        model_class="gptqmodel.models.ports.rembert.modeling.RemBertModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("embeddings", "encoder.embedding_hidden_mapping_in")
    module_tree = RemBertDecoderQModel.module_tree[1:]
    lm_head = None


class RemBertTaskQModel(RemBertEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    module_tree = RemBertDecoderQModel.module_tree
    calibration_device_modules = ("rembert.embeddings", "rembert.encoder.embedding_hidden_mapping_in")


class RemBertMaskedLMQModel(RemBertTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RemBertEncoderQModel.loader, model_class="gptqmodel.models.ports.rembert.modeling.RemBertForMaskedLM",
    )
    lm_head = "cls.predictions.decoder"


class RemBertSequenceQModel(RemBertTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RemBertEncoderQModel.loader, model_class="gptqmodel.models.ports.rembert.modeling.RemBertForSequenceClassification",
    )
    lm_head = "classifier"


class RemBertTokenQModel(RemBertTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RemBertEncoderQModel.loader, model_class="gptqmodel.models.ports.rembert.modeling.RemBertForTokenClassification",
    )
    lm_head = "classifier"


class RemBertMultipleChoiceQModel(RemBertTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RemBertEncoderQModel.loader, model_class="gptqmodel.models.ports.rembert.modeling.RemBertForMultipleChoice",
    )
    lm_head = "classifier"


class RemBertQAQModel(RemBertTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RemBertEncoderQModel.loader, model_class="gptqmodel.models.ports.rembert.modeling.RemBertForQuestionAnswering",
    )
    lm_head = "qa_outputs"


def rembert_definition(architectures, is_decoder=False, add_cross_attention=False):
    if is_decoder or add_cross_attention:
        return RemBertDecoderQModel
    if architectures == ["RemBertForMultipleChoice"]:
        return RemBertMultipleChoiceQModel
    if architectures == ["RemBertForTokenClassification"]:
        return RemBertTokenQModel
    if architectures == ["RemBertForQuestionAnswering"]:
        return RemBertQAQModel
    if architectures == ["RemBertForSequenceClassification"]:
        return RemBertSequenceQModel
    if architectures == ["RemBertForMaskedLM"]:
        return RemBertMaskedLMQModel
    if not architectures or architectures == ["RemBertModel"]:
        return RemBertEncoderQModel
    return RemBertDecoderQModel
