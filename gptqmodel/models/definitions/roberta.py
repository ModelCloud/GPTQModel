# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.bert.checkpoint import checkpoint_key
from .bert_decoders import RobertaDecoderQModel


class RobertaEncoderQModel(RobertaDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.native.roberta.configuration_roberta.RobertaConfig",
        model_class="gptqmodel.models.ports.native.roberta.modeling_roberta.RobertaModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("embeddings",)
    # Standalone checkpoints own the encoder directly, without a roberta prefix.
    module_tree = RobertaDecoderQModel.module_tree[1:]
    lm_head = None


class RobertaMaskedLMQModel(RobertaEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RobertaEncoderQModel.loader,
        model_class="gptqmodel.models.ports.native.roberta.modeling_roberta.RobertaForMaskedLM",
    )
    calibration_device_modules = ("roberta.embeddings",)
    module_tree = RobertaDecoderQModel.module_tree
    lm_head = "lm_head.decoder"


class RobertaSequenceClassificationQModel(RobertaEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RobertaEncoderQModel.loader,
        model_class="gptqmodel.models.ports.native.roberta.modeling_roberta.RobertaForSequenceClassification",
    )
    calibration_device_modules = ("roberta.embeddings",)
    module_tree = RobertaDecoderQModel.module_tree
    lm_head = "classifier.out_proj"


class RobertaTokenClassificationQModel(RobertaEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RobertaEncoderQModel.loader,
        model_class="gptqmodel.models.ports.native.roberta.modeling_roberta.RobertaForTokenClassification",
    )
    calibration_device_modules = ("roberta.embeddings",)
    module_tree = RobertaDecoderQModel.module_tree
    lm_head = "classifier"


class RobertaQuestionAnsweringQModel(RobertaEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RobertaEncoderQModel.loader,
        model_class="gptqmodel.models.ports.native.roberta.modeling_roberta.RobertaForQuestionAnswering",
    )
    calibration_device_modules = ("roberta.embeddings",)
    module_tree = RobertaDecoderQModel.module_tree
    lm_head = "qa_outputs"


class RobertaMultipleChoiceQModel(RobertaEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RobertaEncoderQModel.loader,
        model_class="gptqmodel.models.ports.native.roberta.modeling_roberta.RobertaForMultipleChoice",
    )
    calibration_device_modules = ("roberta.embeddings",)
    module_tree = RobertaDecoderQModel.module_tree
    lm_head = "classifier"


def roberta_definition(architectures, is_decoder=False, add_cross_attention=False):
    if is_decoder or add_cross_attention:
        return RobertaDecoderQModel
    if architectures == ["RobertaForMaskedLM"]:
        return RobertaMaskedLMQModel
    if architectures == ["RobertaForSequenceClassification"]:
        return RobertaSequenceClassificationQModel
    if architectures == ["RobertaForTokenClassification"]:
        return RobertaTokenClassificationQModel
    if architectures == ["RobertaForQuestionAnswering"]:
        return RobertaQuestionAnsweringQModel
    if architectures == ["RobertaForMultipleChoice"]:
        return RobertaMultipleChoiceQModel
    if architectures == ["RobertaModel"]:
        return RobertaEncoderQModel
    return RobertaDecoderQModel
