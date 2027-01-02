# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.longformer.checkpoint import checkpoint_key


class LongformerQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.longformer.modeling.LongformerConfig",
        model_class="gptqmodel.models.ports.longformer.modeling.LongformerModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("embeddings",)
    lm_head = None
    # Global tokens have independent projections that may be inactive during calibration.
    # The output consumes both value paths and cannot absorb a local-only inverse scale.
    module_tree = ["encoder", "layer", "#", {
        "self_attn": ("q:0:in=x", "k:0:in=x", "v:0:in=x", "q_global:!", "k_global:!", "v_global:!", "out:1:nosrc"),
        "attn_norm:!": (),
        "intermediate": ("up:0:nosrc",),
        "output": ("down:0", "LayerNorm:!:nosrc"),
    }]

    def awq_fold_declarations(self, layer):
        return []


class LongformerMaskedQModel(LongformerQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER
    loader = replace(
        LongformerQModel.loader, model_class="gptqmodel.models.ports.longformer.modeling.LongformerForMaskedLM",
    )
    module_tree = ["longformer", *LongformerQModel.module_tree]
    calibration_device_modules = ("longformer.embeddings", "lm_head")
    lm_head = "lm_head.decoder"


class LongformerSequenceQModel(LongformerQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER
    loader = replace(
        LongformerQModel.loader,
        model_class="gptqmodel.models.ports.longformer.modeling.LongformerForSequenceClassification",
    )
    module_tree = ["longformer", *LongformerQModel.module_tree]
    calibration_device_modules = ("longformer.embeddings", "classifier")
    lm_head = "classifier.out_proj"


class LongformerTokenQModel(LongformerSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER
    loader = replace(
        LongformerQModel.loader,
        model_class="gptqmodel.models.ports.longformer.modeling.LongformerForTokenClassification",
    )
    lm_head = "classifier"


class LongformerQuestionAnsweringQModel(LongformerQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER
    loader = replace(
        LongformerQModel.loader,
        model_class="gptqmodel.models.ports.longformer.modeling.LongformerForQuestionAnswering",
    )
    module_tree = ["longformer", *LongformerQModel.module_tree]
    calibration_device_modules = ("longformer.embeddings", "qa_outputs")
    lm_head = "qa_outputs"


class LongformerMultipleChoiceQModel(LongformerTokenQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER
    loader = replace(
        LongformerQModel.loader, model_class="gptqmodel.models.ports.longformer.modeling.LongformerForMultipleChoice",
    )
    calibration_device_modules = (*LongformerTokenQModel.calibration_device_modules, "longformer.pooler")


def longformer_definition(architectures):
    if architectures == ["LongformerForMultipleChoice"]:
        return LongformerMultipleChoiceQModel
    if architectures == ["LongformerForQuestionAnswering"]:
        return LongformerQuestionAnsweringQModel
    if architectures == ["LongformerForTokenClassification"]:
        return LongformerTokenQModel
    if architectures == ["LongformerForSequenceClassification"]:
        return LongformerSequenceQModel
    if architectures == ["LongformerForMaskedLM"]:
        return LongformerMaskedQModel
    if not architectures or architectures == ["LongformerModel"]:
        return LongformerQModel
    raise ValueError(f"Unsupported Longformer architecture: {architectures}")
