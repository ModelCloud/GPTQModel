# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import ExpertProjectionMoELifecycleHooks
from ._routed_experts import CANONICAL_TO_W1W3W2, W1W3W2_TO_CANONICAL, routed_expert_key


def grinmoe_key_for_load(name: str) -> str:
    name = routed_expert_key(name, W1W3W2_TO_CANONICAL)
    name = name.replace(".block_sparse_moe.gate.", ".mlp.router.")
    return name.replace(".block_sparse_moe.", ".mlp.")


def grinmoe_key_for_save(name: str) -> str:
    name = name.replace(".mlp.router.", ".block_sparse_moe.gate.")
    name = name.replace(".mlp.", ".block_sparse_moe.")
    return routed_expert_key(name, CANONICAL_TO_W1W3W2)


GRINMOE_CHECKPOINT_ALIASES = ((r"\.mlp\.", ".block_sparse_moe."),)


class GrinMoeQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.grinmoe.configuration_grinmoe.GRINMoEConfig",
        model_class="gptqmodel.models.ports.grinmoe.modeling_grinmoe.GRINMoEForCausalLM",
        checkpoint_key_for_load=grinmoe_key_for_load,
    )
    checkpoint_key_for_load = staticmethod(grinmoe_key_for_load)
    checkpoint_key_for_save = staticmethod(grinmoe_key_for_save)
    lazy_checkpoint_aliases = GRINMOE_CHECKPOINT_ALIASES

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
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                # Top-k router keeps its checkpoint dtype.
                "router": ("router:!",),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                }
            }
        }
    ]
