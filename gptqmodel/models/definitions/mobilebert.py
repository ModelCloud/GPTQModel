# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..base import AWQFoldDeclaration, BaseQModel
from ..local import LocalModelLoader
from ..ports.bert.checkpoint import checkpoint_key


def _tree(count):
    return {
        "bottleneck.input": ("dense:0:in=wide",),
        "bottleneck.attention": ("dense:0:in=wide",),
        "attention.self": ("q:0:in=shared", "k:0:in=shared", "v:1:in=wide"),
        "attention.output": ("out:0",),
        **{f"ffn.{i}": {"intermediate": ("up:0:nosrc",), "output": ("down:0",)} for i in range(count - 1)},
        "intermediate": ("up:0:nosrc",),
        "output": ("down:0",),
        "output.bottleneck": ("dense:0:nosrc",),
    }


class MobileBertQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.mobilebert.modeling.MobileBertConfig",
        model_class="gptqmodel.models.ports.mobilebert.modeling.MobileBertModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    module_tree = ["encoder", "layer", "#", _tree(4)]
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("embeddings",)
    lm_head = "pooler.dense"

    @classmethod
    def _resolve_effective_module_tree(cls, model, quantization, detector=None):
        tree = super()._resolve_effective_module_tree(model, quantization, detector=detector)
        if getattr(model, "config", None) is not None:
            tree[-1] = _tree(model.config.num_feedforward_networks)
        return tree

    def awq_fold_declarations(self, layer):
        return [AWQFoldDeclaration("attention.self.v", "attention.output.out")]


class MobileBertMaskedQModel(MobileBertQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        MobileBertQModel.loader, model_class="gptqmodel.models.ports.mobilebert.modeling.MobileBertForMaskedLM",
    )
    module_tree = ["mobilebert", *MobileBertQModel.module_tree]
    calibration_device_modules = ("mobilebert.embeddings",)
    lm_head = "cls.predictions.decoder"


class MobileBertSequenceQModel(MobileBertQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        MobileBertQModel.loader,
        model_class="gptqmodel.models.ports.mobilebert.modeling.MobileBertForSequenceClassification",
    )
    module_tree = MobileBertMaskedQModel.module_tree
    calibration_device_modules = ("mobilebert.embeddings", "mobilebert.pooler")
    lm_head = "classifier"


class MobileBertTokenQModel(MobileBertSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        MobileBertQModel.loader,
        model_class="gptqmodel.models.ports.mobilebert.modeling.MobileBertForTokenClassification",
    )
    calibration_device_modules = ("mobilebert.embeddings",)


class MobileBertQuestionAnsweringQModel(MobileBertQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        MobileBertQModel.loader,
        model_class="gptqmodel.models.ports.mobilebert.modeling.MobileBertForQuestionAnswering",
    )
    module_tree = MobileBertMaskedQModel.module_tree
    calibration_device_modules = ("mobilebert.embeddings",)
    lm_head = "qa_outputs"


class MobileBertMultipleChoiceQModel(MobileBertSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        MobileBertQModel.loader,
        model_class="gptqmodel.models.ports.mobilebert.modeling.MobileBertForMultipleChoice",
    )


def mobilebert_definition(architectures):
    if architectures == ["MobileBertForMultipleChoice"]:
        return MobileBertMultipleChoiceQModel
    if architectures == ["MobileBertForQuestionAnswering"]:
        return MobileBertQuestionAnsweringQModel
    if architectures == ["MobileBertForTokenClassification"]:
        return MobileBertTokenQModel
    if architectures == ["MobileBertForSequenceClassification"]:
        return MobileBertSequenceQModel
    if architectures == ["MobileBertForMaskedLM"]:
        return MobileBertMaskedQModel
    if not architectures or architectures == ["MobileBertModel"]:
        return MobileBertQModel
    raise ValueError(f"Unsupported MobileBERT architecture: {architectures}")
