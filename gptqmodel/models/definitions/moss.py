# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class MossQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        "gptqmodel.models.ports.moss.configuration_moss.MossConfig",
        "gptqmodel.models.ports.moss.modeling_moss.MossForCausalLM",
        tokenizer_class="gptqmodel.models.ports.moss.tokenization_moss.MossTokenizer",
    )
    fusable = None

    pre_lm_head_norm_module = "transformer.final_layernorm"

    @classmethod
    def checkpoint_key_for_save(cls, name: str) -> str:
        """Emit the published ``qkv_proj``/``out_proj``/``fc_in``/``fc_out`` leaves."""
        return (
            name.replace(".self_attn.fused_qkv.", ".self_attn.qkv_proj.")
            .replace(".self_attn.qkv.", ".self_attn.qkv_proj.")
            .replace(".self_attn.out.", ".self_attn.out_proj.")
            .replace(".mlp.up.", ".mlp.fc_in.")
            .replace(".mlp.down.", ".mlp.fc_out.")
        )

    module_tree = [
        "transformer",
        "h",
        "#",
        {
            # One LayerNorm feeds attention and the MLP in parallel. The shared
            # `:in=` tag folds it once into both readers.
            "input_layernorm": ("input_layernorm:!",),
            "self_attn:!": ("fused_qkv:0:in=x", "out:1:nosrc"),
            # GELU between up and down is not positively homogeneous.
            "mlp": ("up:0:in=x:nosrc", "down:1"),
        }
    ]
