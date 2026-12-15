# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class GraniteMoeSWAQModel(BaseQModel):
    """Quantization definition for the sparse Granite MoE SWA decoder.

    The upstream checkpoint stores every routed expert as packed
    ``gate_up_proj``/``down`` tensors. Defuser exposes those as numbered
    ``gate``/``up``/``down`` Linear modules before GPT-QModel
    walks the tree, and the shared expert MLP stays a plain SwiGLU block.
    """

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )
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
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "block_sparse_moe:moe:?": {
                "router": ("router:!",),
                "experts": {
                    "#": ("gate:0:in=normalized", "up:0:in=normalized", "down:1"),
                },
            },
            "shared_experts": ("input_linear:0:in=normalized", "output_linear:1"),
        },
    ]

    @staticmethod
    def checkpoint_key_for_load(name: str) -> str:
        return name.replace(".shared_mlp.", ".shared_experts.")

    @staticmethod
    def checkpoint_key_for_save(name: str) -> str:
        return name.replace(".shared_experts.", ".shared_mlp.")


__all__ = ["GraniteMoeSWAQModel"]
