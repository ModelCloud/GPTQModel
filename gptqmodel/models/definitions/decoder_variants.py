# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from .deepseek_v3 import DeepSeekV3QModel
from .kolibri1_1 import Kolibri1_1QModel
from .llama import LlamaQModel


def _loader(prefix):
    package = "gptqmodel.models.ports.decoder_variants"
    return LocalModelLoader(
        config_class=f"{package}.configuration.{prefix}Config",
        model_class=f"{package}.modeling.{prefix}ForCausalLM",
    )


class _PlainAWQ:
    awq_groups_from_tree_order = False

    def awq_fold_declarations(self, layer):
        # Quantize every eligible projection independently of residual multipliers,
        # partial RoPE, norm offsets and routing. No cross-module weight folds.
        return []


class ArceeQModel(_PlainAWQ, BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = _loader("Arcee")
    pre_lm_head_norm_module = "model.norm"
    module_tree = [
        "model",
        "layers",
        "#",
        {
            **LlamaQModel.module_tree[-1],
            "mlp": ("up:0:up", "down:1:down"),
        },
    ]


class NemotronQModel(ArceeQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = _loader("Nemotron")


class MinistralQModel(_PlainAWQ, LlamaQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = _loader("Ministral")


class HyperCLOVAXQModel(_PlainAWQ, LlamaQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = _loader("HyperCLOVAX")
    layer_modules_strict = False
    module_tree = [
        "model",
        "layers",
        "#",
        {
            **LlamaQModel.module_tree[-1],
            "post_norm1": ("post_norm1:!:postnorm",),
            "post_norm2": ("post_norm2:!:postnorm",),
        },
    ]


class VaultGemmaQModel(_PlainAWQ, BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.FLEX | caps.CONDITIONAL_FLASH

    loader = _loader("VaultGemma")
    pre_lm_head_norm_module = "model.norm"
    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!:norm",),
            "self_attn": LlamaQModel.module_tree[-1]["self_attn"],
            "pre_feedforward_layernorm": ("pre_feedforward_layernorm:!:norm",),
            "mlp": LlamaQModel.module_tree[-1]["mlp"],
        },
    ]


class YoutuQModel(_PlainAWQ, BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = _loader("Youtu")
    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"
    layer_modules_strict = False
    module_tree = [
        "model",
        "layers",
        "#",
        {
            **LlamaQModel.module_tree[-1],
            "self_attn": DeepSeekV3QModel.module_tree[-1]["self_attn"],
        },
    ]


class AXK1QModel(_PlainAWQ, DeepSeekV3QModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = _loader("AXK1")
    defuser_generic_experts = True
    module_tree = [
        "model",
        "layers",
        "#",
        {
            **DeepSeekV3QModel.module_tree[-1],
            "mlp:moe": {
                **DeepSeekV3QModel.module_tree[-1]["mlp:moe"],
                "post_mlp_layernorm": ("post_mlp_layernorm:!:postnorm",),
            },
        },
    ]
    CHECKPOINT_MAP = (
        SimpleNamespace(
            source_patterns=[r"^model\.layers\.(\d+)\.mlp\.post_mlp_layernorm\.weight$"],
            target_patterns=[r"^model.layers.\1.post_mlp_layernorm.weight"],
            operations=[],
        ),
    )


class Kolibri1QModel(Kolibri1_1QModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = _loader("Kolibri1")
