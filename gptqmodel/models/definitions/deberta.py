# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.deberta_v2.checkpoint import checkpoint_key
from .bert_decoders import BertDecoderQModel


class DebertaQModel(BertDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.deberta.modeling.DebertaConfig",
        model_class="gptqmodel.models.ports.deberta.modeling.DebertaModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    lazy_checkpoint_aliases = ()
    module_tree = ["encoder", "layer", "#", {
        "attn.self": ("in_proj:0:in=x",),
        "attn.output": ("out:0", "LayerNorm:!:nosrc"),
        "intermediate": ("up:0:nosrc",),
        "output": ("down:0", "LayerNorm:!:nosrc"),
    }]
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("embeddings", "encoder.rel_embeddings", "encoder.LayerNorm")
    lm_head = None
    awq_folds = ()


class DebertaTaskQModel(DebertaQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

    module_tree = ["deberta", *DebertaQModel.module_tree]
    calibration_device_modules = tuple("deberta." + name for name in DebertaQModel.calibration_device_modules)


class DebertaMaskedQModel(DebertaTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

    loader = replace(
        DebertaQModel.loader,
        model_class="gptqmodel.models.ports.deberta.modeling.DebertaForMaskedLM",
    )


class DebertaSequenceQModel(DebertaTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

    loader = replace(
        DebertaQModel.loader,
        model_class="gptqmodel.models.ports.deberta.modeling.DebertaForSequenceClassification",
    )


class DebertaTokenQModel(DebertaTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

    loader = replace(
        DebertaQModel.loader,
        model_class="gptqmodel.models.ports.deberta.modeling.DebertaForTokenClassification",
    )


class DebertaQuestionAnsweringQModel(DebertaTaskQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

    loader = replace(
        DebertaQModel.loader,
        model_class="gptqmodel.models.ports.deberta.modeling.DebertaForQuestionAnswering",
    )


def deberta_definition(architectures):
    if architectures == ["DebertaForQuestionAnswering"]:
        return DebertaQuestionAnsweringQModel
    if architectures == ["DebertaForTokenClassification"]:
        return DebertaTokenQModel
    if architectures == ["DebertaForSequenceClassification"]:
        return DebertaSequenceQModel
    if architectures == ["DebertaForMaskedLM"]:
        return DebertaMaskedQModel
    if not architectures or architectures == ["DebertaModel"]:
        return DebertaQModel
    raise ValueError(f"Unsupported DeBERTa architecture {architectures}")
