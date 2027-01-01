# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from ..looped_capture import LoopedLayerCaptureMixin


class Chunk:
    def __init__(self, dim: int = 0):
        self.dim = dim


class HrmTextQModel(LoopedLayerCaptureMixin, BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX

    awq_groups_from_tree_order = True

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    # z_L_init is a Parameter on model itself, so child-module traversal misses it.
    fusable = FusableConfig("hrm_text").merge(LlamaFusableConfig())

    modules_with_direct_meta_tensors = ["model"]

    # The H stack runs last, so its final norm owns the hidden state that
    # `lm_head` consumes.
    pre_lm_head_norm_module = "model.H_module.final_norm"

    _child_module_tree = {
        "input_layernorm": ("input_layernorm:!",),
        # out reads `attn * sigmoid(gate(x))`; the gate makes gate's
        # output non-homogeneous.
        "self_attn": ("q:0", "k:0", "v:0", "gate:0:nosrc", "out:1"),
        "post_attn_layernorm": ("post_attn_layernorm:!",),
        "mlp": ("gate:0", "up:0", "down:1"),
    }

    module_tree = [
        [
            "model",
            "L_module",
            "layers",
            "#",
            _child_module_tree,
        ],
        [
            "model",
            "H_module",
            "layers",
            "#",
            _child_module_tree,
        ],
    ]



class HrmTextCausalQModel(HrmTextQModel):
    """Pure causal masks can use FlashAttention without the PrefixLM overlay."""

    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH
