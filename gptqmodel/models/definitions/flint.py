# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class FlintQModel(BaseQModel):
    """RecursiveSI Flint hybrid-attention MoE model."""
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.FLEX | caps.FLASH


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )
    fusable = FusableConfig("flint").merge(LlamaFusableConfig(), profiles=("qkv",))


    require_trust_remote_code = False
    # The first two layers have no routed experts; skip those dynamic paths
    # while quantizing their dense MLP projections instead.
    layer_modules_strict = False
    dynamic_expert_index = "num_experts"
    pre_lm_head_norm_module = "model.norm"
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                "q_norm:!",
                "k_norm:!",
                "softmax_offset:!",
                "q:0:in=x",
                "k:0:in=x",
                "v:0:in=x",
                "out:1",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                # Flint's first two decoder layers use a dense SwiGLU MLP.
                "": ("gate:0:gate", "up:0:up", "down:1:down"),
                "router": ("router:!",),
                "experts": {
                    "#": ("gate:0:in=x", "up:0:in=x", "down:1"),
                },
                "shared_expert": (
                    "gate:0:in=x",
                    "up:0:in=x",
                    "down:1",
                ),
            },
        },
    ]


__all__ = ["FlintQModel"]
