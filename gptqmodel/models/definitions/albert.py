# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..base import AWQFoldDeclaration, BaseQModel
from ..local import LocalModelLoader
from ..looped_capture import LoopedLayerCaptureMixin
from ..ports.albert.checkpoint import checkpoint_key


def _group_tree(count):
    return {f"layers.{i}": {
        "attention.self": (f"q:0:in=x{i}", f"k:0:in=x{i}", f"v:0:in=x{i}"),
        "attention.output": ("out:0", "LayerNorm:!:nosrc"),
        "intermediate": ("up:0:nosrc",),
        "output": ("down:0", "LayerNorm:!:nosrc"),
    } for i in range(count)}


class AlbertQModel(LoopedLayerCaptureMixin, BaseQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.albert.modeling.AlbertConfig",
        model_class="gptqmodel.models.ports.albert.modeling.AlbertModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    module_tree = ["encoder", "groups", "#", _group_tree(1)]
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("embeddings", "encoder.embedding_hidden_mapping_in")
    lm_head = "pooler"

    @classmethod
    def get_base_modules(cls, model):
        return list(dict.fromkeys((*cls.calibration_device_modules, *super().get_base_modules(model))))

    @classmethod
    def _resolve_effective_module_tree(cls, model, quantization, detector=None):
        tree = super()._resolve_effective_module_tree(model, quantization, detector=detector)
        if getattr(model, "config", None) is not None:
            tree[-1] = _group_tree(model.config.inner_group_num)
        return tree

    def awq_fold_declarations(self, layer):
        return [
            AWQFoldDeclaration(f"layers.{i}.attention.self.v", f"layers.{i}.attention.output.out")
            for i in range(len(layer.layers))
        ]


class AlbertMaskedQModel(AlbertQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(AlbertQModel.loader, model_class="gptqmodel.models.ports.albert.modeling.AlbertForMaskedLM")
    module_tree = ["albert", *AlbertQModel.module_tree]
    calibration_device_modules = ("albert.embeddings", "albert.encoder.embedding_hidden_mapping_in", "predictions")
    lm_head = "predictions.decoder"


class AlbertPreTrainingQModel(AlbertMaskedQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(AlbertQModel.loader, model_class="gptqmodel.models.ports.albert.modeling.AlbertForPreTraining")
    calibration_device_modules = (*AlbertMaskedQModel.calibration_device_modules, "albert.pooler", "sop_classifier")


class AlbertSequenceQModel(AlbertQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        AlbertQModel.loader, model_class="gptqmodel.models.ports.albert.modeling.AlbertForSequenceClassification",
    )
    module_tree = ["albert", *AlbertQModel.module_tree]
    calibration_device_modules = ("albert.embeddings", "albert.encoder.embedding_hidden_mapping_in", "albert.pooler")
    lm_head = "classifier"


class AlbertTokenQModel(AlbertQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        AlbertQModel.loader, model_class="gptqmodel.models.ports.albert.modeling.AlbertForTokenClassification",
    )
    module_tree = ["albert", *AlbertQModel.module_tree]
    calibration_device_modules = ("albert.embeddings", "albert.encoder.embedding_hidden_mapping_in")
    lm_head = "classifier"


class AlbertQuestionAnsweringQModel(AlbertQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        AlbertQModel.loader, model_class="gptqmodel.models.ports.albert.modeling.AlbertForQuestionAnswering",
    )
    module_tree = ["albert", *AlbertQModel.module_tree]
    calibration_device_modules = ("albert.embeddings", "albert.encoder.embedding_hidden_mapping_in")
    lm_head = "qa_outputs"


class AlbertMultipleChoiceQModel(AlbertSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        AlbertSequenceQModel.loader, model_class="gptqmodel.models.ports.albert.modeling.AlbertForMultipleChoice",
    )


def albert_definition(architectures):
    if architectures == ["AlbertForMultipleChoice"]:
        return AlbertMultipleChoiceQModel
    if architectures == ["AlbertForQuestionAnswering"]:
        return AlbertQuestionAnsweringQModel
    if architectures == ["AlbertForTokenClassification"]:
        return AlbertTokenQModel
    if architectures == ["AlbertForSequenceClassification"]:
        return AlbertSequenceQModel
    if architectures == ["AlbertForPreTraining"]:
        return AlbertPreTrainingQModel
    if architectures == ["AlbertForMaskedLM"]:
        return AlbertMaskedQModel
    if not architectures or architectures == ["AlbertModel"]:
        return AlbertQModel
    raise ValueError(f"Unsupported ALBERT architecture: {architectures}")
