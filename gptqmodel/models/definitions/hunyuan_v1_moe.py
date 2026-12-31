# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps
from gptqmodel.models.moe_lifecycle import GateUpDownMoELifecycleHooks

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


class HunYuanMoEV1QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    fusable = FusableConfig("hunyuan_v1_moe").merge(LlamaFusableConfig(), profiles=("qkv",))

    dynamic_expert_index = "num_experts"

    pre_lm_head_norm_module = "model.norm"

    # Hunyuan MoE uses GQA, so AWQ should not force out scaling shape to
    # match v.
    awq_scale_optimize_shape_dependent_modules = ["self_attn.out"]

    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                "q:0",
                "k:0",
                "v:0",
                "out:1",
                "query_layernorm:!",
                "key_layernorm:!",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe:?": {
                # Router weights are tiny and are not useful weight-only targets.
                "router": ("wg:!",),
                # The original forward runs shared_experts before routed experts.
                "shared_experts": ("gate:0", "up:0", "down:1"),
                "experts:0": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
            },
        },
    ]

    @staticmethod
    def checkpoint_key_for_load(name: str) -> str:
        return name.replace(".shared_mlp.", ".shared_experts.")

    @staticmethod
    def checkpoint_key_for_save(name: str) -> str:
        return name.replace(".shared_experts.", ".shared_mlp.")
