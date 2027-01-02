# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.bert.checkpoint import checkpoint_key
from .bert_decoders import ElectraDecoderQModel


class ElectraMaskedLMQModel(ElectraDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class=ElectraDecoderQModel.loader.config_class,
        model_class="gptqmodel.models.ports.electra.modeling.ElectraForMaskedLM",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False

    def calibration_device_module_paths(self):
        if self.model.electra.has_embeddings_project:
            return ("electra.embeddings", "electra.embeddings_project")
        return ("electra.embeddings",)


class ElectraFeaturesQModel(ElectraMaskedLMQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(ElectraMaskedLMQModel.loader, model_class="gptqmodel.models.ports.electra.modeling.ElectraModel")
    module_tree = ElectraDecoderQModel.module_tree[1:]
    lm_head = None

    def calibration_device_module_paths(self):
        if self.model.has_embeddings_project:
            return ("embeddings", "embeddings_project")
        return ("embeddings",)


class ElectraSequenceQModel(ElectraMaskedLMQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        ElectraMaskedLMQModel.loader,
        model_class="gptqmodel.models.ports.electra.modeling.ElectraForSequenceClassification",
    )
    lm_head = "classifier.out_proj"


class ElectraPreTrainingQModel(ElectraMaskedLMQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        ElectraMaskedLMQModel.loader,
        model_class="gptqmodel.models.ports.electra.modeling.ElectraForPreTraining",
    )
    lm_head = "discriminator_predictions.dense_prediction"


class ElectraTokenQModel(ElectraMaskedLMQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        ElectraMaskedLMQModel.loader,
        model_class="gptqmodel.models.ports.electra.modeling.ElectraForTokenClassification",
    )
    lm_head = "classifier"


class ElectraQAQModel(ElectraMaskedLMQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        ElectraMaskedLMQModel.loader,
        model_class="gptqmodel.models.ports.electra.modeling.ElectraForQuestionAnswering",
    )
    lm_head = "qa_outputs"


class ElectraMultipleChoiceQModel(ElectraMaskedLMQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        ElectraMaskedLMQModel.loader,
        model_class="gptqmodel.models.ports.electra.modeling.ElectraForMultipleChoice",
    )
    lm_head = "classifier"


def electra_definition(architectures):
    if architectures == ["ElectraForPreTraining"]:
        return ElectraPreTrainingQModel
    if architectures == ["ElectraModel"]:
        return ElectraFeaturesQModel
    if architectures == ["ElectraForMaskedLM"]:
        return ElectraMaskedLMQModel
    if architectures == ["ElectraForSequenceClassification"]:
        return ElectraSequenceQModel
    if architectures == ["ElectraForTokenClassification"]:
        return ElectraTokenQModel
    if architectures == ["ElectraForQuestionAnswering"]:
        return ElectraQAQModel
    if architectures == ["ElectraForMultipleChoice"]:
        return ElectraMultipleChoiceQModel
    return ElectraDecoderQModel
