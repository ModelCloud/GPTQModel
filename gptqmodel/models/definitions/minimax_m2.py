# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class MiniMaxM2GPTQ(BaseQModel):
    """
    Native Transformers 5 MiniMax-M2:
      - Per-layer RMSNorm before/after attention
      - Standard attention with q/k normalization parameters
      - Sparse MoE block (MiniMaxM2SparseMoeBlock) with up to 256 experts
    """
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    fusable = None

    pre_lm_head_norm_module = "model.norm"

    layer_modules_strict = False

    dynamic_expert_index = "num_local_experts"

    # MoE lifecycle hooks for gate/up/down pattern
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                "q:0",
                "q_norm:0:!",
                "k:0",
                "k_norm:0:!",
                "v:0",
                "out:1",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {  # MoE module
                "router": ("router:!",),
                "e_score_correction_bias": ("e_score_correction_bias:!",),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
            },
        },
    ]



class MiniMaxQModel(BaseQModel):
    """GPTQ config for the original MiniMax-Text-01 family (HF: ``MiniMax*``).

    Unlike MiniMax-M2, this architecture interleaves full-attention layers
    (``q``/``k``/``v``/``out``) with linear-attention
    ("lightning") layers that expose a fused ``qkv`` plus ``out`` and
    ``output_gate``. Both variants keep their routed experts under
    ``mlp.experts`` with per-expert ``gate``/``up``/``down``
    leaves after Defuser expansion.
    """
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH


    # Lightning attention's 3-D decay buffers look like fused expert weights to Defuser.
    defuser_module_filter = [r"(?:^|\.)mlp\.experts$"]

    awq_groups_from_tree_order = True

    fusable = None

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.minimax_m2.configuration_minimax.MiniMaxText01Config",
        model_class="gptqmodel.models.ports.minimax_m2.modeling_minimax.MiniMaxText01ForCausalLM",
    )


    pre_lm_head_norm_module = "model.norm"

    layer_modules_strict = False

    dynamic_expert_index = "num_local_experts"

    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    module_tree = [
        "model",
        "layers",
        "#",
        {
            # The original MiniMax layer feeds the *normalized* value into the
            # residual (`residual * alpha + attn * beta`), so neither norm's
            # output is a plain projection input. A folded scale would change
            # the residual term, so both norms are declared non-sources.
            "input_layernorm": ("input_layernorm:!:nosrc",),
            "self_attn": (
                # full-attention layers
                "q:0",
                "k:0",
                "v:0",
                "out:1",
                # linear-attention ("lightning") layers
                "fused_qkv:0",
                # `output_gate` reads the same normed input as qkv, so it
                # belongs in that group and receives the folded scale. Its own
                # output feeds `out` through a sigmoid, so it is a
                # non-source and `out` keeps its own group.
                "output_gate:0:nosrc",
                "norm:!:nosrc",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!:nosrc",),
            "shared_experts": ("gate:0", "up:0", "down:1"),
            "coefficient": ("coefficient:!",),
            "mlp:moe": {  # MoE module
                "router": ("router:!",),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
            },
        },
    ]

    @staticmethod
    def checkpoint_key_for_load(name: str) -> str:
        return name.replace(".shared_mlp.", ".shared_experts.")

    @staticmethod
    def checkpoint_key_for_save(name: str) -> str:
        return name.replace(".shared_experts.", ".shared_mlp.")
