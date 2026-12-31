# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class GigaChat35QModel(BaseQModel):
    """GPT-QModel definition for GigaChat 3.5 hybrid MLA/GDN MoE."""
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.gigachat35.GigaChat35Config",
        model_class="gptqmodel.models.ports.gigachat35.GigaChat35ForCausalLM",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )
    fusable = None

    layer_modules_strict = False
    dynamic_expert_index = "n_routed_experts"
    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()
    fp8_modules_from_checkpoint = True

    @property
    def out_of_model_tensors(self):
        config = self.model.config
        count = config.num_nextn_predict_layers
        if not count:
            return None
        start = config.layers_hidden
        return {
            "prefixes": [
                f"model.layers.{index}" for index in range(start, start + count)
            ]
        }

    def awq_fold_declarations(self, layer):
        # Gated norms are input-dependent, MLA crosses normalization and output
        # gating boundaries, and GDN has convolution/recurrent state boundaries.
        # Keep the policy explicitly plain; all supported linears still quantize.
        return []

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": (
                "input_layernorm:!",
                "gate_up_projection:!",
                "gate_down_projection:!",
            ),
            "post_attn_layernorm": (
                "post_attn_layernorm:!",
                "gate_up_projection:!",
                "gate_down_projection:!",
            ),
            "post_self_attn_layernorm": (
                "post_self_attn_layernorm:!",
                "gate_up_projection:!",
                "gate_down_projection:!",
            ),
            "post_feedforward_layernorm": (
                "post_feedforward_layernorm:!",
                "gate_up_projection:!",
                "gate_down_projection:!",
            ),
            "self_attn": (
                "q_a_layernorm:!",
                "q_a_layernorm.gate_up_projection:!",
                "q_a_layernorm.gate_down_projection:!",
                "kv_a_layernorm:!",
                "kv_a_layernorm.gate_up_projection:!",
                "kv_a_layernorm.gate_down_projection:!",
                "q:0",
                "q_a_proj:0",
                "q_b_proj:1",
                "kv_a_proj_with_mqa:0",
                "kv_b_proj:1",
                "gate:0",
                "in_proj_qkvz:0",
                "in_proj_ba:!",
                "conv1d:!",
                "A_log:!",
                "dt_bias:!",
                "norm:!",
                "out:2",
            ),
            "mlp:moe": {
                "": ("gate:0", "up:0", "down:1"),
                "router": ("router:!", "e_score_correction_bias:!"),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
                "shared_experts": ("gate:0", "up:0", "down:1"),
                "shared_expert_sigmoid:!": (),
            },
        },
    ]


__all__ = ["GigaChat35QModel"]
