# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.modernbert.checkpoint import checkpoint_key
from .modernbert_decoder import ModernBertDecoderQModel


class ModernBertQModel(ModernBertDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.modernbert.modeling.ModernBertConfig",
        model_class="gptqmodel.models.ports.modernbert.modeling.ModernBertModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("embeddings", "rotary_emb")
    lm_head = "final_norm"
    pre_lm_head_norm_module = None
    module_tree = ["layers", "#", {
        **ModernBertDecoderQModel.module_tree[-1],
        "self_attn": ("fused_qkv:0", "out:1"),
    }]

    @classmethod
    def checkpoint_key_for_save(cls, name):
        return name


class ModernBertMaskedQModel(ModernBertQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(ModernBertQModel.loader, model_class="gptqmodel.models.ports.modernbert.modeling.ModernBertForMaskedLM")
    module_tree = ["model", *ModernBertQModel.module_tree]
    calibration_device_modules = ("model.embeddings", "model.rotary_emb", "head")
    lm_head = "decoder"
    pre_lm_head_norm_module = "head.norm"


class ModernBertSequenceQModel(ModernBertMaskedQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        ModernBertQModel.loader, model_class="gptqmodel.models.ports.modernbert.modeling.ModernBertForSequenceClassification",
    )
    lm_head = "classifier"


class ModernBertTokenQModel(ModernBertSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        ModernBertQModel.loader, model_class="gptqmodel.models.ports.modernbert.modeling.ModernBertForTokenClassification",
    )


class ModernBertQuestionAnsweringQModel(ModernBertSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        ModernBertQModel.loader, model_class="gptqmodel.models.ports.modernbert.modeling.ModernBertForQuestionAnswering",
    )


class ModernBertMultipleChoiceQModel(ModernBertSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        ModernBertQModel.loader, model_class="gptqmodel.models.ports.modernbert.modeling.ModernBertForMultipleChoice",
    )


def modernbert_definition(architectures):
    if architectures == ["ModernBertForMultipleChoice"]:
        return ModernBertMultipleChoiceQModel
    if architectures == ["ModernBertForQuestionAnswering"]:
        return ModernBertQuestionAnsweringQModel
    if architectures == ["ModernBertForTokenClassification"]:
        return ModernBertTokenQModel
    if architectures == ["ModernBertForSequenceClassification"]:
        return ModernBertSequenceQModel
    if architectures == ["ModernBertForMaskedLM"]:
        return ModernBertMaskedQModel
    if not architectures or architectures == ["ModernBertModel"]:
        return ModernBertQModel
    raise ValueError(f"Unsupported ModernBERT architecture: {architectures}")
