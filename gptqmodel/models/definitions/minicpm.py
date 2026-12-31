# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import W1W3W2MoELifecycleHooks


class MiniCPMGPTQ(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.minicpm.configuration_minicpm.MiniCPMConfig",
        model_class="gptqmodel.models.ports.minicpm.modeling_minicpm.MiniCPMForCausalLM",
        config_architectures=("MiniCPMForCausalLM",),
    )
    dynamic_expert_index = "num_experts"
    moe_lifecycle_hooks = W1W3W2MoELifecycleHooks()
    pre_lm_head_norm_module = "model.norm"

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0", "up:0", "down:1"),
        }
    ]

    @classmethod
    def _resolve_effective_module_tree(cls, model, quantize_config, detector=None):
        tree = super()._resolve_effective_module_tree(model, quantize_config, detector=detector)
        blocks = tree[-1]
        if getattr(getattr(model, "config", None), "num_experts", 0) and "mlp:moe" not in blocks:
            blocks.pop("mlp", None)
            blocks["mlp:moe"] = {
                "router": ("router:!",),
                "experts": {"#": ("w1:0:gate", "w3:0:up", "w2:1:down")},
            }
        return tree
