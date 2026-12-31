# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps
from gptqmodel.models.moe_lifecycle import GateUpDownMoELifecycleHooks

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


class AfMoeQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    awq_groups_from_tree_order = True

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    # allow dynamic expert index for layer_modules so we don't need to write out 64 layers here
    # config.num_experts contains the actual expert count used for index
    fusable = FusableConfig("afmoe").merge(LlamaFusableConfig(), profiles=("qkv",))

    dynamic_expert_index = "num_experts"

    layer_modules_strict = False

    pre_lm_head_norm_module = "model.norm"

    # MoE lifecycle hooks for gate/up/down pattern
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            # `out` reads `attn * sigmoid(gate(x))`; the gate makes
            # gate's output non-homogeneous, so it is not out's source.
            "self_attn": (
                "q:0", "k:0", "v:0", "out:1", "gate:0:nosrc",
                "q_norm:!", "k_norm:!",
            ),
            # Both post-attention and post-MLP norms consume a branch output
            # before the residual add, so neither feeds the next projection.
            "post_attn_layernorm": ("post_attn_layernorm:!:postnorm",),
            "pre_mlp_layernorm": ("pre_mlp_layernorm:!",),
            "mlp:moe:?": {
                # The router gate (`mlp.router.gate`) stays in the checkpoint
                # dtype; it is not a quantizable projection.
                "router": ("gate:!",),
                "shared_experts:0": ("gate:0", "up:0", "down:1"),
                "experts:0": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
            },
            # The first num_dense_layers use gate/up/down;
            # later layers route through mlp.experts. Missing on MoE layers,
            # which is fine because layer_modules_strict=False.
            "mlp": ("gate:0", "up:0", "down:1"),
            "post_mlp_layernorm": ("post_mlp_layernorm:!:postnorm",),
        }
    ]
