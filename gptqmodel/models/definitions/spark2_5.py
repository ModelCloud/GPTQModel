# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps
from gptqmodel_torch.attention_keys import FUSED_PROJECTION_ALIASES, rename_attn_projection

from ..base import BaseQModel
from ..local import LocalModelLoader


class Spark2_5QModel(BaseQModel):
    """GPTQ definition for Spark-X2.5's hybrid-attention decoder."""
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.spark2_5.configuration_spark.Spark2_5Config",
        model_class="gptqmodel.models.ports.spark2_5.modeling_spark.Spark2_5ForCausalLM",
    )
    require_trust_remote_code = False
    fusable = None  # The fusion executor has not been qualified for this architecture.

    # Verified by the tiny real-forward case for XHToken/Spark-X2.5-4B.
    shared_input_verified_model_types = frozenset({"spark2_5"})

    pre_lm_head_norm_module = "model.norm"
    lazy_checkpoint_aliases = tuple(
        (r"\.self_attn\.fused_qkv\.", f".self_attn.{legacy}.") for legacy in FUSED_PROJECTION_ALIASES
    )

    @staticmethod
    def checkpoint_key_for_load(name):
        return rename_attn_projection(name, FUSED_PROJECTION_ALIASES)

    # Spark has no rotary-embedding module: it computes RoPE tensors directly
    # in the package-owned model's forward method.
    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                "fused_qkv:0:in=x",
                # The 16-head output gate is small and precision-sensitive.
                "g_proj:0:!",
                "out:1",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": (
                "gate:0:in=x",
                "up:0:in=x",
                "down:1",
            ),
        },
    ]

__all__ = ["Spark2_5QModel"]
