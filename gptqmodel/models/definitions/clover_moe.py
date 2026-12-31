# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


_LINEAR_ATTN_LEAVES = {
    "in_proj_qkv": "fused_qkv",
    "in_proj_z": "gate",
    "in_proj_a": "decay",
    "in_proj_b": "update_rate",
    "out_proj": "out",
    "norm": "o_norm",
    "conv1d": "conv",
    "A_log": "log_decay",
    "dt_bias": "decay_bias",
}


def checkpoint_key_for_load(name: str) -> str:
    """Translate released keys into the canonical runtime module tree."""

    prefix, separator, suffix = name.partition(".linear_attn.")
    if separator:
        leaf, dot, remainder = suffix.partition(".")
        leaf = _LINEAR_ATTN_LEAVES.get(leaf, leaf)
        return f"{prefix}.self_attn.{leaf}{dot}{remainder}"
    return canonicalize_checkpoint_key(name)


class CloverMoeQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.clover_moe.configuration_clover_moe.CloverMoeConfig",
        model_class="gptqmodel.models.ports.clover_moe.modeling_clover_moe.CloverMoeModelLM",
        tokenizer_class="gptqmodel.models.ports.clover_moe.tokenization_clover_moe.CloverTokenizer",
        checkpoint_key_for_load=checkpoint_key_for_load,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key_for_load)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load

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
            "self_attn:!": (
                "q_norm:!",
                "q:0:in=x",
                "k_norm:!",
                "k:0:in=x",
                "v:0:in=x",
                "log_decay:!",
                "decay_bias:!",
                "conv_right_weight:!",
                "bd_softmax_logit_scale:!",
                "bd_softmax_history_bias:!",
                "bd_softmax_history_c:!",
                "o_norm:!",
                "conv:!",
                "fused_qkv:0:in=x",
                "gate:0:in=x",
                "decay:!:0",
                "update_rate:!:0",
                "out:1",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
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
