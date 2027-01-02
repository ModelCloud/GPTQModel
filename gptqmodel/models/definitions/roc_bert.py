# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..ports.bert.checkpoint import checkpoint_key
from .bert_decoders import RoCBertDecoderQModel


class RoCBertEncoderQModel(RoCBertDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RoCBertDecoderQModel.loader,
        model_class="gptqmodel.models.ports.roc_bert.modeling.RoCBertModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("embeddings",)
    module_tree = RoCBertDecoderQModel.module_tree[1:]
    lm_head = None


class RoCBertTaskQModel(RoCBertEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    calibration_device_modules = ("roc_bert.embeddings",)
    module_tree = RoCBertDecoderQModel.module_tree


class RoCBertMaskedLMQModel(RoCBertTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RoCBertEncoderQModel.loader, model_class="gptqmodel.models.ports.roc_bert.modeling.RoCBertForMaskedLM",
    )
    lm_head = "cls.predictions.decoder"


class RoCBertSequenceQModel(RoCBertTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RoCBertEncoderQModel.loader, model_class="gptqmodel.models.ports.roc_bert.modeling.RoCBertForSequenceClassification",
    )
    lm_head = "classifier"


class RoCBertTokenQModel(RoCBertTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RoCBertEncoderQModel.loader, model_class="gptqmodel.models.ports.roc_bert.modeling.RoCBertForTokenClassification",
    )
    lm_head = "classifier"


class RoCBertQAQModel(RoCBertTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RoCBertEncoderQModel.loader, model_class="gptqmodel.models.ports.roc_bert.modeling.RoCBertForQuestionAnswering",
    )
    lm_head = "qa_outputs"
