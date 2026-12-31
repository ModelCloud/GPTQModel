# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


def granite_moe_key_for_load(name: str) -> str:
    return name.replace(".block_sparse_moe.", ".mlp.").replace(".shared_mlp.", ".shared_experts.")


def granite_moe_key_for_save(name: str) -> str:
    return name.replace(".mlp.", ".block_sparse_moe.").replace(".shared_experts.", ".shared_mlp.")


GRANITE_MOE_CHECKPOINT_ALIASES = (
    (r"\.mlp\.", ".block_sparse_moe."),
    (r"\.shared_experts\.", ".shared_mlp."),
)


class GraniteMoeQModel(BaseQModel):
    """Quantization definition for the Transformers Granite MoE decoder.

    Defuser expands Granite's packed expert projections into numbered expert
    containers exposing ``gate``/``up``/``down`` leaves.
    """
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
        checkpoint_key_for_load=granite_moe_key_for_load,
    )
    checkpoint_key_for_load = staticmethod(granite_moe_key_for_load)
    checkpoint_key_for_save = staticmethod(granite_moe_key_for_save)
    lazy_checkpoint_aliases = GRANITE_MOE_CHECKPOINT_ALIASES
    fusable = FusableConfig("granitemoe").merge(LlamaFusableConfig(), profiles=("qkv",))


    layer_modules_strict = False
    dynamic_expert_index = "num_local_experts"
    published_moe_router_name = "router"

    pre_lm_head_norm_module = "model.norm"

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe:?": {
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
            },
        },
    ]


__all__ = ["GraniteMoeQModel"]
