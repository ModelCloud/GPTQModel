# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks
from .granitemoe import (
    GRANITE_MOE_CHECKPOINT_ALIASES,
    granite_moe_key_for_load,
    granite_moe_key_for_save,
)


class GraniteMoeSWAQModel(BaseQModel):
    """Quantization definition for the sparse Granite MoE SWA decoder.

    The upstream checkpoint stores every routed expert as packed
    ``gate_up_proj``/``down`` tensors. Defuser exposes those as numbered
    ``gate``/``up``/``down`` Linear modules before GPT-QModel
    walks the tree, and the shared expert MLP stays a plain SwiGLU block.
    """
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.FLEX | caps.CONDITIONAL_FLASH


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
        checkpoint_key_for_load=granite_moe_key_for_load,
    )
    checkpoint_key_for_load = staticmethod(granite_moe_key_for_load)
    checkpoint_key_for_save = staticmethod(granite_moe_key_for_save)
    lazy_checkpoint_aliases = GRANITE_MOE_CHECKPOINT_ALIASES
    published_moe_router_name = "router"

    # Per-layer sliding-window dispatch and post-attention sink scaling are not
    # modeled by the current fused qkv/gate_up executor.
    fusable = None

    layer_modules_strict = False
    dynamic_expert_index = "num_local_experts"
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    pre_lm_head_norm_module = "model.norm"

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            # Exclude the direct sink parameter, while quantizing the linears.
            "self_attn:!": ("q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe:?": {
                "router": ("router:!",),
                "experts": {
                    "#": ("gate:0:in=normalized", "up:0:in=normalized", "down:1"),
                },
            },
            "shared_experts": ("input_linear:0:in=normalized", "output_linear:1"),
        },
    ]

__all__ = ["GraniteMoeSWAQModel"]
