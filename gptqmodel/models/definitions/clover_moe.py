# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


def checkpoint_key_for_load(name: str) -> str:
    """Translate released keys into the canonical runtime module tree."""

    if ".linear_attn." in name:
        return name
    return canonicalize_checkpoint_key(name)


class CloverMoeQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.clover_moe.configuration_clover_moe.CloverMoeConfig",
        model_class="gptqmodel.models.ports.clover_moe.modeling_clover_moe.CloverMoeModelLM",
        tokenizer_class="gptqmodel.models.ports.clover_moe.tokenization_clover_moe.CloverTokenizer",
        checkpoint_key_for_load=checkpoint_key_for_load,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key_for_load)

    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"
    layer_modules_strict = False
    defuser_generic_experts = True
    dynamic_expert_index = "num_experts"
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()
    fusable = None

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                "q_norm:!",
                "q:0:in=x",
                "k_norm:!",
                "k:0:in=x",
                "v:0:in=x",
                "out:1",
            ),
            "linear_attn:!": (
                "A_log:!",
                "dt_bias:!",
                "conv_right_weight:!",
                "bd_softmax_logit_scale:!",
                "bd_softmax_history_bias:!",
                "bd_softmax_history_c:!",
                "norm:!",
                "conv1d:!",
                "in_proj_qkv:0:in=x",
                "in_proj_z:0:in=x",
                "in_proj_a:!:0",
                "in_proj_b:!:0",
                "out_proj:1",
            ),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "mlp:moe:?": {
                "router": ("router:!",),
                "shared_expert_gate": ("shared_expert_gate:!",),
                "shared_expert:0": (
                    "gate:0:in=x",
                    "up:0:in=x",
                    "down:1",
                ),
                "experts:0": {
                    "#": ("gate:0:in=x", "up:0:in=x", "down:1"),
                },
            },
        },
    ]

    def awq_fold_declarations(self, layer):
        del layer
        return []

    def _declared_layer_types(self):
        # Clover passes its own 2D valid-token mask and shared rotary tuple to
        # every layer, so replay reuses the captured first-layer kwargs.
        return None


__all__ = ["CloverMoeQModel"]
