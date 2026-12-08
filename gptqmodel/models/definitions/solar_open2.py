# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class SolarOpen2QModel(BaseQModel):
    """GPTQ definition for Solar Open 2's hybrid-attention MoE decoder."""

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.solar_open2.configuration_solar_open2.SolarOpen2Config",
        model_class="gptqmodel.models.ports.solar_open2.modeling_solar_open2.SolarOpen2ForCausalLM",
    )
    fusable = None

    layer_modules_strict = False
    dynamic_expert_index = "n_routed_experts"

    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"

    # Full-attention GQA projections do not all have matching output shapes.
    awq_scale_optimize_shape_dependent_modules = ["self_attn.o_proj"]

    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            # Solar Open 2 stores both full attention and Kimi-Delta linear
            # attention under `self_attn`. Missing paths are skipped per layer.
            #
            # Keep the small/accuracy-sensitive KDA decay, beta, output-gate,
            # and depthwise-convolution parameters dense. The large Q/K/V/O
            # projections are shared by both attention variants, while g_proj
            # is the full-attention output gate in the released checkpoint.
            # o_proj reads the sigmoid-gated (full attention) or gated-norm
            # (KDA) output, never v_proj's, so v_proj is no fold source.
            "self_attn": (
                "q_proj:0",
                "q_norm:!",
                "k_proj:0",
                "k_norm:!",
                "v_proj:0:nosrc",
                "g_proj:0",
                "o_norm:!",
                "o_proj:1",
                "A_log:!",
                "dt_bias:!",
                "b_proj:!",
                "f_proj:!",
                "f_a_proj:!",
                "f_b_proj:!",
                "g_a_proj:!",
                "g_b_proj:!",
                "q_conv1d:!",
                "k_conv1d:!",
                "v_conv1d:!",
            ),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "mlp:moe": {
                # Dense fallback for configurations with leading dense layers.
                "": ("gate_proj:0", "up_proj:0", "down_proj:1"),
                "gate": ("gate:!", "e_score_correction_bias:!"),
                # Match SolarOpen2MoE.forward(): routed experts run before the
                # shared expert contribution is added.
                "experts": {
                    "#": ("gate_proj:0", "up_proj:0", "down_proj:1"),
                },
                "shared_experts:0": ("gate_proj:0", "up_proj:0", "down_proj:1"),
            },
        },
    ]
