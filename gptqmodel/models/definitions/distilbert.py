# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.distilbert.checkpoint import checkpoint_key
from .bert_decoders import BertDecoderQModel


class DistilBertQModel(BertDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.distilbert.modeling.DistilBertConfig",
        model_class="gptqmodel.models.ports.distilbert.modeling.DistilBertModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    lazy_checkpoint_aliases = ()
    module_tree = ["transformer", "layer", "#", {
        "attention.self": ("q:0:in=x", "k:0:in=x", "v:0:in=x"),
        "attention.output": ("out:0", "LayerNorm:!:nosrc"),
        "intermediate": ("up:0:nosrc",),
        "output": ("down:0", "LayerNorm:!:nosrc"),
    }]
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("embeddings",)
    lm_head = None


class DistilBertTaskQModel(DistilBertQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    module_tree = ["distilbert", *DistilBertQModel.module_tree]
    calibration_device_modules = ("distilbert.embeddings",)


class DistilBertMaskedQModel(DistilBertTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        DistilBertQModel.loader,
        model_class="gptqmodel.models.ports.distilbert.modeling.DistilBertForMaskedLM",
    )
    lm_head = "vocab_projector"


class DistilBertSequenceQModel(DistilBertTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        DistilBertQModel.loader,
        model_class="gptqmodel.models.ports.distilbert.modeling.DistilBertForSequenceClassification",
    )


class DistilBertTokenQModel(DistilBertTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        DistilBertQModel.loader,
        model_class="gptqmodel.models.ports.distilbert.modeling.DistilBertForTokenClassification",
    )


class DistilBertQAQModel(DistilBertTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        DistilBertQModel.loader,
        model_class="gptqmodel.models.ports.distilbert.modeling.DistilBertForQuestionAnswering",
    )


class DistilBertMultipleChoiceQModel(DistilBertTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        DistilBertQModel.loader,
        model_class="gptqmodel.models.ports.distilbert.modeling.DistilBertForMultipleChoice",
    )


def distilbert_definition(architectures):
    if architectures == ["DistilBertForMultipleChoice"]:
        return DistilBertMultipleChoiceQModel
    if architectures == ["DistilBertForQuestionAnswering"]:
        return DistilBertQAQModel
    if architectures == ["DistilBertForTokenClassification"]:
        return DistilBertTokenQModel
    if architectures == ["DistilBertForSequenceClassification"]:
        return DistilBertSequenceQModel
    if architectures == ["DistilBertForMaskedLM"]:
        return DistilBertMaskedQModel
    if not architectures or architectures == ["DistilBertModel"]:
        return DistilBertQModel
    raise ValueError(f"Unsupported DistilBERT architecture: {architectures}")
