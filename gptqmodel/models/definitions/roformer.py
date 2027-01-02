# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

from gptqmodel import capabilities as caps

from ..ports.bert.checkpoint import checkpoint_key
from .bert_decoders import RoFormerDecoderQModel


class RoFormerEncoderQModel(RoFormerDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RoFormerDecoderQModel.loader,
        model_class="gptqmodel.models.ports.bert_decoders.roformer.RoFormerModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    module_tree = RoFormerDecoderQModel.module_tree[1:]
    lm_head = None
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("embeddings", "encoder.embed_positions")

    def calibration_device_module_paths(self):
        encoder = self.model.base_model
        paths = self.calibration_device_modules
        if encoder.has_embeddings_project:
            paths = (*paths, "embeddings_project")
        if encoder is self.model:
            return paths
        return tuple(f"{self.model.base_model_prefix}.{path}" for path in paths)


class RoFormerMaskedLMQModel(RoFormerEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RoFormerEncoderQModel.loader,
        model_class="gptqmodel.models.ports.bert_decoders.roformer.RoFormerForMaskedLM",
    )
    module_tree = RoFormerDecoderQModel.module_tree
    lm_head = "cls.predictions.decoder"


class RoFormerSequenceClassificationQModel(RoFormerEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RoFormerEncoderQModel.loader,
        model_class="gptqmodel.models.ports.bert_decoders.roformer.RoFormerForSequenceClassification",
    )
    module_tree = RoFormerDecoderQModel.module_tree
    lm_head = "classifier.out_proj"


class RoFormerTokenClassificationQModel(RoFormerEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RoFormerEncoderQModel.loader,
        model_class="gptqmodel.models.ports.bert_decoders.roformer.RoFormerForTokenClassification",
    )
    module_tree = RoFormerDecoderQModel.module_tree
    lm_head = "classifier"


class RoFormerMultipleChoiceQModel(RoFormerEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RoFormerEncoderQModel.loader,
        model_class="gptqmodel.models.ports.bert_decoders.roformer.RoFormerForMultipleChoice",
    )
    module_tree = RoFormerDecoderQModel.module_tree
    lm_head = "classifier"


class RoFormerQuestionAnsweringQModel(RoFormerEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RoFormerEncoderQModel.loader,
        model_class="gptqmodel.models.ports.bert_decoders.roformer.RoFormerForQuestionAnswering",
    )
    module_tree = RoFormerDecoderQModel.module_tree
    lm_head = "qa_outputs"


def roformer_definition(architectures):
    if architectures == ["RoFormerForMultipleChoice"]:
        return RoFormerMultipleChoiceQModel
    if architectures == ["RoFormerForQuestionAnswering"]:
        return RoFormerQuestionAnsweringQModel
    if architectures == ["RoFormerForTokenClassification"]:
        return RoFormerTokenClassificationQModel
    if architectures == ["RoFormerForSequenceClassification"]:
        return RoFormerSequenceClassificationQModel
    if architectures == ["RoFormerForMaskedLM"]:
        return RoFormerMaskedLMQModel
    if architectures == ["RoFormerModel"]:
        return RoFormerEncoderQModel
    return RoFormerDecoderQModel
