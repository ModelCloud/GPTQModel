# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from .llama import LlamaQModel


class GraniteSWAQModel(LlamaQModel):
    """Quantization definition for the dense Granite SWA decoder.

    The decoder layout matches Llama (GQA + SwiGLU + RMSNorm). Each attention
    module additionally owns a learnable per-head attention-sink parameter and
    dispatches a full or sliding-window mask per layer. The sink parameters stay
    in their source dtype; the attention projections and MLP leaves are
    quantized normally.
    """
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    # Per-layer sliding-window dispatch and post-attention sink scaling are not
    # modeled by the current fused qkv/gate_up executor.
    fusable = None

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!:norm",),
            # Exclude the direct sink parameter, while quantizing the linears.
            "self_attn:!": ("q:0:q:in=x", "k:0:k:in=x", "v:0:v:in=x", "out:1:o"),
            "post_attn_layernorm": ("post_attn_layernorm:!:norm",),
            "mlp": ("gate:0:gate:in=x", "up:0:up:in=x", "down:1:down"),
        },
    ]


__all__ = ["GraniteSWAQModel"]
