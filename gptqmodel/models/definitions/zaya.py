# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from .qwen3_moe import Qwen3MoeQModel


class ZayaQModel(Qwen3MoeQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.zaya.ZayaConfig",
        model_class="gptqmodel.models.ports.zaya.ZayaForCausalLM",
    )
    fusable = None
    defuser_generic_experts = True
    dynamic_expert_index = "num_experts"
    # Convolution, the evolving router and temperature scaling separate the
    # projection outputs from their consumers. Pack weights with neutral AWQ scales.
    module_tree = [
        "model", "layers", "#", {
            "input_layernorm": ("input_layernorm:!:nosrc",),
            "self_attn": ("fused_qkv.q:0:nosrc", "fused_qkv.k:0:nosrc",
                          "fused_qkv.v_proj_current:0:nosrc", "fused_qkv.v_proj_delayed:0:nosrc",
                          "fused_qkv.conv_qk_depthwise:!", "fused_qkv.conv_qk_grouped:!", "qk_norm:!",
                          "out:1:nosrc"),
            "post_attn_residual_scale": ("post_attn_residual_scale:!",),
            "post_attn_layernorm": ("post_attn_layernorm:!:nosrc",),
            "mlp:moe": {
                "router:!": ("down:!", "router_mlp.norm:!", "router_mlp.fc1:!", "router_mlp.fc2:!",
                             "router_mlp.out_proj:!"),
                "experts": {"#": ("gate:0:nosrc", "up:0:nosrc", "down:1:nosrc")},
            },
            "post_mlp_residual_scale": ("post_mlp_residual_scale:!",),
        },
    ]

    def awq_fold_declarations(self, layer):
        return ()

    def _build_layer_type_attn_mask(self, text_config, layer_type, hidden_states, raw_attention_mask, position_ids):
        # The CCA convolution has the same padding mask in every layer. Rebuild
        # only the attention mask for the global or sliding branch being replayed.
        attention_type = "sliding_attention" if layer_type == "hybrid_sliding" else "full_attention"
        return super()._build_layer_type_attn_mask(text_config, attention_type, hidden_states,
                                                        raw_attention_mask, position_ids)

    def update_layer_replay_kwargs_from_output(self, layer, layer_output, layer_input_kwargs, target_device):
        layer_input_kwargs["router_states"] = layer_output[1].to(target_device)
        return layer_input_kwargs
