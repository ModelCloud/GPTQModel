# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class MixtralQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    fusable = FusableConfig("mixtral").merge(LlamaFusableConfig(), profiles=("qkv",))

    shared_input_verified_model_types = frozenset({"mixtral"})

    pre_lm_head_norm_module = "model.norm"

    dynamic_expert_index = "num_local_experts"

    @staticmethod
    def dense_export_key(name: str) -> str:
        return name.replace(".block_sparse_moe.", ".mlp.")

    @classmethod
    def dense_export_fusions(cls, config, source_keys):
        """Fuse Mixtral's per-expert projections into the 3-D expert banks."""
        from gptqmodel_torch.checkpoint_keys import dense_export_expert_bank_fusions

        num_experts = None
        if isinstance(config, dict):
            num_experts = config.get("num_local_experts")
            if num_experts is None:
                num_experts = config.get("num_experts")
        else:
            num_experts = getattr(config, "num_local_experts", None)
            if num_experts is None:
                num_experts = getattr(config, "num_experts", None)
        return dense_export_expert_bank_fusions(
            source_keys,
            num_experts=num_experts,
        )

    # MoE lifecycle hooks for gate/up/down pattern
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    # The first alias in each token is the runtime shell name. Later aliases are
    # checkpoint-side names that CheckpointSource may resolve directly from module_tree.
    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0:in=x", "k:0:in=x", "v:0:in=x", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp|block_sparse_moe:moe:?": {
                "router": ("router:!",),
                "experts": {
                    "#": ("gate|w1:0:in=x", "up|w3:0:in=x", "down|w2:1"),
                }
            }
        }
    ]
