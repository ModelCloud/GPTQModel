# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.mpnet.checkpoint import checkpoint_key
from .roberta import RobertaEncoderQModel


class MPNetQModel(RobertaEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.mpnet.modeling.MPNetConfig",
        model_class="gptqmodel.models.ports.mpnet.modeling.MPNetModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    calibration_device_modules = ("embeddings", "encoder.relative_attn_bias")
    lazy_checkpoint_aliases = ()


class MPNetMaskedQModel(MPNetQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(MPNetQModel.loader, model_class="gptqmodel.models.ports.mpnet.modeling.MPNetForMaskedLM")
    module_tree = ["mpnet", *MPNetQModel.module_tree]
    calibration_device_modules = ("mpnet.embeddings", "mpnet.encoder.relative_attn_bias", "lm_head")
    lm_head = "lm_head.decoder"


class MPNetSequenceQModel(MPNetQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        MPNetQModel.loader, model_class="gptqmodel.models.ports.mpnet.modeling.MPNetForSequenceClassification",
    )
    module_tree = ["mpnet", *MPNetQModel.module_tree]
    calibration_device_modules = ("mpnet.embeddings", "mpnet.encoder.relative_attn_bias", "classifier")
    lm_head = "classifier.out_proj"


class MPNetTokenQModel(MPNetSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        MPNetQModel.loader, model_class="gptqmodel.models.ports.mpnet.modeling.MPNetForTokenClassification",
    )
    lm_head = "classifier"


class MPNetQuestionAnsweringQModel(MPNetQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        MPNetQModel.loader, model_class="gptqmodel.models.ports.mpnet.modeling.MPNetForQuestionAnswering",
    )
    module_tree = ["mpnet", *MPNetQModel.module_tree]
    calibration_device_modules = ("mpnet.embeddings", "mpnet.encoder.relative_attn_bias", "qa_outputs")
    lm_head = "qa_outputs"


class MPNetMultipleChoiceQModel(MPNetTokenQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        MPNetQModel.loader, model_class="gptqmodel.models.ports.mpnet.modeling.MPNetForMultipleChoice",
    )
    calibration_device_modules = (*MPNetTokenQModel.calibration_device_modules, "mpnet.pooler")


def mpnet_definition(architectures):
    if architectures == ["MPNetForMultipleChoice"]:
        return MPNetMultipleChoiceQModel
    if architectures == ["MPNetForQuestionAnswering"]:
        return MPNetQuestionAnsweringQModel
    if architectures == ["MPNetForTokenClassification"]:
        return MPNetTokenQModel
    if architectures == ["MPNetForSequenceClassification"]:
        return MPNetSequenceQModel
    if architectures == ["MPNetForMaskedLM"]:
        return MPNetMaskedQModel
    if not architectures or architectures == ["MPNetModel"]:
        return MPNetQModel
    raise ValueError(f"Unsupported MPNet architecture: {architectures}")
