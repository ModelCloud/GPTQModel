# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class AXK2QModel(BaseQModel):
    """A.X-K2 (SKT) sparse MoE/MLA model support.

    Architecture highlights:
    - DeepSeek-V3-style MLA attention with a fused q_gate_proj that emits both
      query states and the post-attention sigmoid gate.
    - Per-layer input_layernorm is an AXK2GatedRMSNorm; its small MLP gate is not
      quantized.
    - Dense MLP fallback on layer 0, sparse AXK2MoE on all other layers.
    - Shared expert and routed experts both use gate/up/down.
    """
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    require_trust_remote_code = False
    require_fast_init = False

    # allow dynamic expert index for layer_modules so we don't need to write out 256 layers
    dynamic_expert_index = "n_routed_experts"

    pre_lm_head_norm_module = "model.norm"

    # MoE lifecycle hooks for gate/up/down pattern
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    # Layer 0 is a dense MLP while the rest are MoE; don't fail if some expected
    # MoE modules are missing on a given layer.
    layer_modules_strict = False

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm:!": ("norm:!:nosrc",),
            "self_attn": (
                "q_a_layernorm:!:nosrc",
                "kv_a_layernorm:!:nosrc",
                "q_a_proj:0:q:nosrc",
                "kv_a_proj_with_mqa:0:k:v:nosrc",
                "q_gate_proj:1:q:in=q_a:nosrc",
                "kv_b_proj:1:k:v:in=kv_a:nosrc",
                "out:2:nosrc",
                # The DSA indexer linears are intentionally kept in their
                # checkpoint dtype (see `_keep_in_fp32_modules`), but they are
                # still called `nn.Linear` modules. Declare them so the plan
                # owns them explicitly instead of relying on implicit exclusion.
                "indexer.wq_b:!:nosrc",
                "indexer.wk:!:nosrc",
                "indexer.weights_proj:!:nosrc",
                "indexer.k_norm:!:nosrc",
            ),
            # `AXK2GatedRMSNorm.mlp` is a small low-rank gate that is
            # intentionally not quantized. Declare its leaves explicitly.
            "input_layernorm.mlp": ("fc1:!", "fc2:!"),
            "post_attn_layernorm:!": ("norm:!:nosrc",),
            "post_attn_layernorm.mlp": ("fc1:!", "fc2:!"),
            "mlp:moe": {
                "": ("gate:0:gate", "up:0:up", "down:1:down"),
                "router": ("router:!", "e_score_correction_bias:!"),
                "experts:routed": {
                    "#": ("gate:0:gate", "up:0:up", "down:1:down"),
                },
                "shared_experts:shared": ("gate:0:gate", "up:0:up", "down:1:down"),
            },
        },
    ]


__all__ = ["AXK2QModel"]
