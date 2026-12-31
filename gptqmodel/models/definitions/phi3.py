# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class Phi3QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    shared_input_verified_model_types = frozenset({"phi3"})

    pre_lm_head_norm_module = "model.norm"

    @classmethod
    def dense_export_fusions(cls, config, source_keys):
        """Fuse Phi-3's defused MLP gate/up projections for Transformers dense export."""
        del config
        from gptqmodel_torch.checkpoint_keys import dense_export_gate_up_fusions

        return dense_export_gate_up_fusions(
            source_keys,
            parent_filter=lambda parent: parent == "mlp" or parent.endswith(".mlp"),
        )

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("fused_qkv:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0:in=x", "up:0:in=x", "down:1"),
        }
    ]

class PhiMoEGPTQForCausalLM(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    fusable = FusableConfig("phimoe").merge(LlamaFusableConfig(), profiles=("qkv",))

    dynamic_expert_index = "num_local_experts"
    published_moe_router_name = "router"
    pre_lm_head_norm_module = "model.norm"

    # PhiMoE stores experts as fused 3-D tensors; Defuser expands them into
    # per-expert ``gate``/``up``/``down`` linears before the
    # module tree is resolved. Without these hooks ``ExpertsRoutingBypass``
    # fell back to native top-2 routing with only a per-forward warning.
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp|block_sparse_moe:moe:?": {
                "router": ("router:!",),  # PhimoeTopKRouter.forward() returns two values, skipping its quantization.
                "experts": {
                    "#": ("gate|w1:0", "up|w3:0", "down|w2:1"),
                },
            },
        }
    ]

__all__ = ["Phi3QModel", "PhiMoEGPTQForCausalLM"]
