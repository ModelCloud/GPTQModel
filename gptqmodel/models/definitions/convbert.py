# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.bert.checkpoint import checkpoint_key
from .bert_decoders import BERT_ROBERTA_CHECKPOINT_ALIASES


class ConvBertQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.convbert.ConvBertConfig",
        model_class="gptqmodel.models.ports.convbert.ConvBertModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    lazy_checkpoint_aliases = BERT_ROBERTA_CHECKPOINT_ALIASES
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("embeddings", "embeddings_project")
    module_tree = ["encoder", "layer", "#", {
        "attention.self": (
            "q:0:in=x", "k:0:in=x", "v:0:in=x", "key_conv_attn_layer:!",
            "conv_kernel_layer:!", "conv_out_layer:!",
        ),
        "attention.output": ("out:0", "LayerNorm:!:nosrc"),
        "intermediate": ("up:0:nosrc",),
        "output": ("down:0", "LayerNorm:!:nosrc"),
    }]

    def awq_fold_declarations(self, layer):
        # Projected values cover only the attention half of the mixed output.
        return []


class ConvBertMaskedQModel(ConvBertQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(ConvBertQModel.loader, model_class="gptqmodel.models.ports.convbert.ConvBertForMaskedLM")
    module_tree = ["convbert", *ConvBertQModel.module_tree]
    calibration_device_modules = ("convbert.embeddings", "convbert.embeddings_project", "generator_predictions")
    lm_head = "generator_lm_head"


class ConvBertSequenceQModel(ConvBertQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        ConvBertQModel.loader, model_class="gptqmodel.models.ports.convbert.ConvBertForSequenceClassification",
    )
    module_tree = ["convbert", *ConvBertQModel.module_tree]
    calibration_device_modules = ("convbert.embeddings", "convbert.embeddings_project")
    lm_head = "classifier"


class ConvBertTokenQModel(ConvBertSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        ConvBertQModel.loader, model_class="gptqmodel.models.ports.convbert.ConvBertForTokenClassification",
    )


class ConvBertQuestionAnsweringQModel(ConvBertSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        ConvBertQModel.loader, model_class="gptqmodel.models.ports.convbert.ConvBertForQuestionAnswering",
    )
    lm_head = "qa_outputs"


class ConvBertMultipleChoiceQModel(ConvBertSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(ConvBertQModel.loader, model_class="gptqmodel.models.ports.convbert.ConvBertForMultipleChoice")
    calibration_device_modules = (*ConvBertSequenceQModel.calibration_device_modules, "sequence_summary")


def convbert_definition(architectures):
    if architectures == ["ConvBertForMultipleChoice"]:
        return ConvBertMultipleChoiceQModel
    if architectures == ["ConvBertForQuestionAnswering"]:
        return ConvBertQuestionAnsweringQModel
    if architectures == ["ConvBertForTokenClassification"]:
        return ConvBertTokenQModel
    if architectures == ["ConvBertForSequenceClassification"]:
        return ConvBertSequenceQModel
    if architectures == ["ConvBertForMaskedLM"]:
        return ConvBertMaskedQModel
    return ConvBertQModel
