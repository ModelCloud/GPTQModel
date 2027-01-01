# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.chinese_clip.checkpoint import checkpoint_key
from .visual_bert import VisualBertQModel


class LayoutLMQModel(VisualBertQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.layoutlm.configuration.LayoutLMConfig",
        model_class="gptqmodel.models.ports.layoutlm.modeling.LayoutLMModel",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    require_load_tokenizer = True
    calibration_device_modules = ("layoutlm.embeddings",)
    lm_head = "layoutlm.pooler"
    module_tree = ["layoutlm", *VisualBertQModel.module_tree[1:]]


class LayoutLMQuestionAnsweringQModel(LayoutLMQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        LayoutLMQModel.loader,
        model_class="gptqmodel.models.ports.layoutlm.modeling.LayoutLMForQuestionAnswering",
    )
    lm_head = "qa_outputs"


class LayoutLMTokenQModel(LayoutLMQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        LayoutLMQModel.loader,
        model_class="gptqmodel.models.ports.layoutlm.modeling.LayoutLMForTokenClassification",
    )
    lm_head = "classifier"


class LayoutLMSequenceQModel(LayoutLMQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        LayoutLMQModel.loader,
        model_class="gptqmodel.models.ports.layoutlm.modeling.LayoutLMForSequenceClassification",
    )
    lm_head = "classifier"
