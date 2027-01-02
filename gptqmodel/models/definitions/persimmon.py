# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class PersimmonQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.persimmon.PersimmonConfig",
        model_class="gptqmodel.models.ports.persimmon.PersimmonForCausalLM",
    )
    pre_lm_head_norm_module = "model.final_layernorm"
    module_tree = ["model", "layers", "#", {
        "input_layernorm": ("input_layernorm:!:norm",),
        "self_attn": ("fused_qkv:0", "q_norm:!", "k_norm:!", "out:1"),
        "post_attn_layernorm": ("post_attn_layernorm:!:norm",),
        "mlp": ("up:0", "down:1"),
    }]

    def awq_fold_declarations(self, layer):
        # Squared ReLU has degree two, so linear scale transfer is invalid.
        return []


class PersimmonClassificationQModel(PersimmonQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        PersimmonQModel.loader,
        model_class="gptqmodel.models.ports.persimmon.PersimmonForSequenceClassification",
    )
    lm_head = "score"


class PersimmonTokenClassificationQModel(PersimmonClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        PersimmonQModel.loader,
        model_class="gptqmodel.models.ports.persimmon.PersimmonForTokenClassification",
    )
