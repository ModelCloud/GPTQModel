# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class Qwen2MoeQModel(BaseQModel):
    """Qwen2 MoE definition aligned to the upstream HF forward execution order."""
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL, caps.TRAIT.ROPE})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )
    fusable = FusableConfig("qwen2_moe").merge(LlamaFusableConfig(), profiles=("qkv",))


    shared_input_verified_model_types = frozenset({"qwen2_moe"})

    # The tree describes both MLP layouts, but each decoder layer owns one.
    layer_modules_strict = False

    # allow dynamic expert index for layer_modules so we don't need to write out 64 layers here
    # config.num_experts contains the actual expert count used for index
    dynamic_expert_index = "num_experts"

    pre_lm_head_norm_module = "model.norm"

    # MoE lifecycle hooks for gate/up/down pattern
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    # The module tree is the forward-order ground truth for subset replay and
    # early-stop. Qwen2 executes the shared expert path before routed experts
    # in upstream HF modeling code, and Defuser should preserve that same
    # execution order when it unfuses the experts.
    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0:in=x", "k:0:in=x", "v:0:in=x", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe:?": {
                "router": ("router:!",),
                "shared_expert_gate": ("shared_expert_gate:!",),
                "shared_expert:0": ("gate:0:in=x", "up:0:in=x", "down:1"),
                "experts:0": {
                    "#": ("gate:0:in=x", "up:0:in=x", "down:1"),
                },
                "": ("gate:0:in=x", "up:0:in=x", "down:1"),
            },
        }
    ]
