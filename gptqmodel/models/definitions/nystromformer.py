# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..base import AWQFoldDeclaration
from ..local import LocalModelLoader
from ..ports.nystromformer.checkpoint import checkpoint_key
from .bert_decoders import BertDecoderQModel


class NystromformerQModel(BertDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.nystromformer.modeling.NystromformerConfig",
        model_class="gptqmodel.models.ports.nystromformer.modeling.NystromformerModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    lazy_checkpoint_aliases = ()
    module_tree = ["encoder", "layer", "#", {
        "attn.self": ("q:0:in=x", "k:0:in=x", "v:0:in=x", "conv:!"),
        "attn.output": ("out:0", "LayerNorm:!:nosrc"),
        "intermediate": ("up:0:nosrc",),
        "output": ("down:0", "LayerNorm:!:nosrc"),
    }]
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("embeddings",)
    lm_head = None
    awq_folds = (AWQFoldDeclaration("attn.self.v", "attn.output.out"),)


class NystromformerTaskQModel(NystromformerQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

    module_tree = ["nystromformer", *NystromformerQModel.module_tree]
    calibration_device_modules = ("nystromformer.embeddings",)


class NystromformerMaskedQModel(NystromformerTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

    loader = replace(
        NystromformerQModel.loader,
        model_class="gptqmodel.models.ports.nystromformer.modeling.NystromformerForMaskedLM",
    )
    lm_head = "cls.predictions.decoder"


class NystromformerSequenceQModel(NystromformerTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

    loader = replace(
        NystromformerQModel.loader,
        model_class="gptqmodel.models.ports.nystromformer.modeling.NystromformerForSequenceClassification",
    )


class NystromformerTokenQModel(NystromformerTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

    loader = replace(
        NystromformerQModel.loader,
        model_class="gptqmodel.models.ports.nystromformer.modeling.NystromformerForTokenClassification",
    )


class NystromformerQuestionAnsweringQModel(NystromformerTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

    loader = replace(
        NystromformerQModel.loader,
        model_class="gptqmodel.models.ports.nystromformer.modeling.NystromformerForQuestionAnswering",
    )


class NystromformerMultipleChoiceQModel(NystromformerTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

    loader = replace(
        NystromformerQModel.loader,
        model_class="gptqmodel.models.ports.nystromformer.modeling.NystromformerForMultipleChoice",
    )


def nystromformer_definition(architectures):
    if architectures == ["NystromformerForMultipleChoice"]:
        return NystromformerMultipleChoiceQModel
    if architectures == ["NystromformerForQuestionAnswering"]:
        return NystromformerQuestionAnsweringQModel
    if architectures == ["NystromformerForTokenClassification"]:
        return NystromformerTokenQModel
    if architectures == ["NystromformerForSequenceClassification"]:
        return NystromformerSequenceQModel
    if architectures == ["NystromformerForMaskedLM"]:
        return NystromformerMaskedQModel
    if not architectures or architectures == ["NystromformerModel"]:
        return NystromformerQModel
    raise ValueError(f"Unsupported Nystromformer architecture {architectures}")
