# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks
from .base_qwen3_vl import BaseQwen3VLGPTQ


class Qwen3_VLQModel(BaseQwen3VLGPTQ):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    awq_groups_from_tree_order = True

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForImageTextToText",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )

    fusable = FusableConfig("qwen3_vl").merge(LlamaFusableConfig())


class Qwen3_VL_MoeQModel(BaseQwen3VLGPTQ):
    """Qwen3-VL MoE decoder with defused per-expert linear projections."""
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH


    awq_groups_from_tree_order = True

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForImageTextToText",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )

    fusable = FusableConfig("qwen3_vl_moe").merge(LlamaFusableConfig(), profiles=("qkv",))

    layer_modules_strict = False
    dynamic_expert_index = "num_experts"
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"

    # The upstream Qwen3-VL-MoE checkpoint stores each expert as fused
    # gate_up_proj/down tensors. Defuser exposes those as numbered
    # gate/up/down modules before GPT-QModel walks the tree.
    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                "q:0",
                "k:0",
                "v:0",
                "out:1",
                "q_norm:!",
                "k_norm:!",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                "router": ("router:!",),
                "experts": {
                    "#": ("gate:0:in=x", "up:0:in=x", "down:1"),
                },
            },
        },
    ]


__all__ = ["Qwen3_VLQModel", "Qwen3_VL_MoeQModel"]
