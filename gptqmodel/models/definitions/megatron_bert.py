# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.bert.checkpoint import checkpoint_key
from .bert_decoders import MegatronBertDecoderQModel


class MegatronBertEncoderQModel(MegatronBertDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class=MegatronBertDecoderQModel.loader.config_class,
        model_class="gptqmodel.models.ports.megatron_bert.modeling.MegatronBertModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("embeddings",)
    module_tree = MegatronBertDecoderQModel.module_tree[1:]
    lm_head = "pooler.dense"


class MegatronBertMaskedLMQModel(MegatronBertEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        MegatronBertEncoderQModel.loader,
        model_class="gptqmodel.models.ports.megatron_bert.modeling.MegatronBertForMaskedLM",
    )
    calibration_device_modules = ("bert.embeddings",)
    module_tree = MegatronBertDecoderQModel.module_tree
    lm_head = "cls.predictions.decoder"


class MegatronBertSequenceQModel(MegatronBertMaskedLMQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        MegatronBertEncoderQModel.loader,
        model_class="gptqmodel.models.ports.megatron_bert.modeling.MegatronBertForSequenceClassification",
    )
    lm_head = "classifier"


class MegatronBertTokenQModel(MegatronBertSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        MegatronBertEncoderQModel.loader,
        model_class="gptqmodel.models.ports.megatron_bert.modeling.MegatronBertForTokenClassification",
    )


class MegatronBertQuestionAnsweringQModel(MegatronBertMaskedLMQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        MegatronBertEncoderQModel.loader,
        model_class="gptqmodel.models.ports.megatron_bert.modeling.MegatronBertForQuestionAnswering",
    )
    lm_head = "qa_outputs"


class MegatronBertMultipleChoiceQModel(MegatronBertSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        MegatronBertEncoderQModel.loader,
        model_class="gptqmodel.models.ports.megatron_bert.modeling.MegatronBertForMultipleChoice",
    )


def megatron_bert_definition(architectures):
    if architectures == ["MegatronBertForMultipleChoice"]:
        return MegatronBertMultipleChoiceQModel
    if architectures == ["MegatronBertForQuestionAnswering"]:
        return MegatronBertQuestionAnsweringQModel
    if architectures == ["MegatronBertForTokenClassification"]:
        return MegatronBertTokenQModel
    if architectures == ["MegatronBertForSequenceClassification"]:
        return MegatronBertSequenceQModel
    if architectures == ["MegatronBertForMaskedLM"]:
        return MegatronBertMaskedLMQModel
    if architectures == ["MegatronBertModel"]:
        return MegatronBertEncoderQModel
    return MegatronBertDecoderQModel
