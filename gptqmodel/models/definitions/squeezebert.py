# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from .roberta import RobertaEncoderQModel


class SqueezeBertQModel(RobertaEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        RobertaEncoderQModel.loader,
        config_class="gptqmodel.models.ports.squeezebert.modeling.SqueezeBertConfig",
        model_class="gptqmodel.models.ports.squeezebert.modeling.SqueezeBertModel",
    )
    module_tree = ["encoder", "layer", "#", {
        **{f"attention.self.{name}": tuple(f"{i}:0:nosrc" for i in range(4)) for name in ("q", "k", "v")},
        "attention.output": ("out:0:nosrc",),
        "intermediate.up": tuple(f"{i}:0:nosrc" for i in range(4)),
        "output.down": tuple(f"{i}:0:nosrc" for i in range(4)),
    }]
    awq_folds = ()

    def awq_fold_declarations(self, layer):
        return []


class SqueezeBertMaskedQModel(SqueezeBertQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        SqueezeBertQModel.loader,
        model_class="gptqmodel.models.ports.squeezebert.modeling.SqueezeBertForMaskedLM",
    )
    module_tree = ["transformer", *SqueezeBertQModel.module_tree]
    calibration_device_modules = ("transformer.embeddings",)
    lm_head = "lm_head.decoder"


class SqueezeBertSequenceQModel(SqueezeBertMaskedQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        SqueezeBertQModel.loader,
        model_class="gptqmodel.models.ports.squeezebert.modeling.SqueezeBertForSequenceClassification",
    )
    lm_head = "classifier"


class SqueezeBertTokenQModel(SqueezeBertSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        SqueezeBertQModel.loader,
        model_class="gptqmodel.models.ports.squeezebert.modeling.SqueezeBertForTokenClassification",
    )


class SqueezeBertQuestionAnsweringQModel(SqueezeBertMaskedQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        SqueezeBertQModel.loader,
        model_class="gptqmodel.models.ports.squeezebert.modeling.SqueezeBertForQuestionAnswering",
    )
    lm_head = "qa_outputs"


def squeezebert_definition(architectures):
    if architectures == ["SqueezeBertForQuestionAnswering"]:
        return SqueezeBertQuestionAnsweringQModel
    if architectures == ["SqueezeBertForTokenClassification"]:
        return SqueezeBertTokenQModel
    if architectures == ["SqueezeBertForSequenceClassification"]:
        return SqueezeBertSequenceQModel
    if architectures == ["SqueezeBertForMaskedLM"]:
        return SqueezeBertMaskedQModel
    if not architectures or architectures == ["SqueezeBertModel"]:
        return SqueezeBertQModel
    raise ValueError(f"Unsupported SqueezeBERT architecture: {architectures}")
