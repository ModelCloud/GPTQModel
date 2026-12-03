# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..local import LocalModelLoader
from .qwen3_moe import Qwen3MoeQModel


class ZayaQModel(Qwen3MoeQModel):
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
            "self_attn": ("qkv_proj.q_proj:0:nosrc", "qkv_proj.k_proj:0:nosrc",
                          "qkv_proj.v_proj_current:0:nosrc", "qkv_proj.v_proj_delayed:0:nosrc",
                          "qkv_proj.conv_qk_depthwise:!", "qkv_proj.conv_qk_grouped:!", "qk_norm:!",
                          "o_proj:1:nosrc"),
            "post_attention_residual_scale": ("post_attention_residual_scale:!",),
            "post_attention_layernorm": ("post_attention_layernorm:!:nosrc",),
            "mlp:moe": {
                "gate:!": ("down_proj:!", "router_mlp.norm:!", "router_mlp.fc1:!", "router_mlp.fc2:!",
                           "router_mlp.out_proj:!"),
                "experts": {"#": ("gate_proj:0:nosrc", "up_proj:0:nosrc", "down_proj:1:nosrc")},
            },
            "post_mlp_residual_scale": ("post_mlp_residual_scale:!",),
        },
    ]

    def awq_fold_declarations(self, layer):
        return ()

    def update_layer_replay_kwargs_from_output(self, layer, layer_output, layer_input_kwargs, target_device):
        layer_input_kwargs["router_states"] = layer_output[1].to(target_device)
        return layer_input_kwargs
