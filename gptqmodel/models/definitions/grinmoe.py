# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import ExpertProjectionMoELifecycleHooks
from ._routed_experts import CANONICAL_TO_W1W3W2, W1W3W2_TO_CANONICAL, routed_expert_key


class GrinMoeQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.grinmoe.configuration_grinmoe.GRINMoEConfig",
        model_class="gptqmodel.models.ports.grinmoe.modeling_grinmoe.GRINMoEForCausalLM",
    )

    dynamic_expert_index = "num_local_experts"

    pre_lm_head_norm_module = "model.norm"

    moe_lifecycle_hooks = ExpertProjectionMoELifecycleHooks(
        gate_proj_name="gate",
        up_proj_name="up",
        down_proj_name="down",
    )

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "block_sparse_moe:moe": {
                # Top-k router keeps its checkpoint dtype.
                "router": ("router:!",),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                }
            }
        }
    ]

    @classmethod
    def checkpoint_key_for_load(cls, name: str) -> str:
        """Map the released router/expert spellings onto the canonical runtime."""
        name = name.replace(".block_sparse_moe.gate.", ".block_sparse_moe.router.")
        return routed_expert_key(name, W1W3W2_TO_CANONICAL)

    @classmethod
    def checkpoint_key_for_save(cls, name: str) -> str:
        """Publish the released ``gate`` router and ``w1/w3/w2`` expert leaves."""
        name = name.replace(".block_sparse_moe.router.", ".block_sparse_moe.gate.")
        return routed_expert_key(name, CANONICAL_TO_W1W3W2)
